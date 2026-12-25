from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import get_transforms, load_fairface_bundle, make_loader
from src.compression.ptq_baseline import collect_calibration_images, quantize_onnx_static_qdq
from src.compression.sensitivity import compute_macro_shrunk_cvar_taylor
from src.compression.structured_prune import count_params, prune_resnet50_depgraph
from src.evaluation.hardware_profiler import benchmark_onnx_cpu
from src.fairness.flip_audit import compute_flip_audit
from src.fairness.hybrid_v3_loss import FairHybridV3Loss
from src.fairness.metrics import bootstrap_se_and_ci, compute_group_metrics, paired_stratified_bootstrap
from src.models.resnet50_wrapper import build_resnet50_binary, export_fp32_onnx

RACE_NAMES = [
    "East Asian", "Indian", "Black", "White",
    "Middle Eastern", "Latino_Hispanic", "Southeast Asian",
]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_pt(model, loader, device):
    model.eval()
    logits_all, y_all, g_all = [], [], []
    for batch in loader:
        x, y, g = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x).view(-1)
        logits_all.append(out.float().cpu().numpy())
        y_all.append(y.numpy())
        g_all.append(g.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)


def train_variant(
    variant_id: str,
    student: torch.nn.Module,
    tr_loader,
    aud_loader,
    val_loader,
    train_group_counts: list[int],
    b0_aud_eodd: float,
    b0_aud_eopp: float,
    device: torch.device,
    epochs: int = 5,
    lr: float = 3e-4,
    seed: int = 42,
):
    set_seed(seed)
    student = student.to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    use_dro = variant_id in ("B5", "B6", "B7a")
    use_dual = variant_id in ("B6", "B7a")
    use_kd = variant_id == "B7a"

    crit = FairHybridV3Loss(
        train_group_counts=train_group_counts,
        alpha_kd=0.40 if use_kd else 0.0,
        use_dro=use_dro,
        use_adaptive_t=use_kd,
        eps_eodd=b0_aud_eodd + 0.01,
        eps_eopp=b0_aud_eopp + 0.01,
        dual_warmup_epochs=1,
    ).to(device)

    best_score, best_state = -1e9, None
    for ep in range(epochs):
        t0 = time.time()
        student.train()
        running_loss = 0.0
        for x, y, g, t_oof in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)
            t_oof = t_oof.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = student(x).view(-1)
                if variant_id in ("B1", "B2", "B3"):
                    loss = F.binary_cross_entropy_with_logits(s_logits, y)
                else:
                    loss, _ = crit(s_logits, t_oof, y, g)
            loss.backward()
            opt.step()
            running_loss += float(loss.detach()) * x.size(0)
        sched.step()

        if use_dual:
            a_l, a_y, a_g = predict_pt(student, aud_loader, device)
            am = compute_group_metrics(a_l, a_y, a_g, min_cell_support=50)
            bse = bootstrap_se_and_ci(a_l, a_y, a_g, n_boot=200, seed=seed + ep) if not crit.se_frozen else {"eodd_se": 0.0, "eopp1_se": 0.0}
            crit.dual_step(am["eodd"], am["eopp1"], bse["eodd_se"], bse["eopp1_se"], epoch=ep)

        v_l, v_y, v_g = predict_pt(student, val_loader, device)
        vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
        # Select checkpoint on val by balanced accuracy + WGA - EOdd penalty
        sel_score = vm["wga"] - 0.5 * vm["eodd"]
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        print(
            f"  [{variant_id} s={seed}] ep {ep+1}/{epochs} | val_acc={vm['acc']:.4f} "
            f"| wga={vm['wga']:.4f} | eodd={vm['eodd']:.4f} | lam_eo={float(crit.lambda_eodd):.3f} "
            f"| {time.time()-t0:.1f}s"
        )

    student.load_state_dict(best_state)
    return student.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--prune-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    tr_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    q_idx = np.array(manifest["indices"]["quant_cal"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    oof_logits = np.load(f"results/oof_logits_{args.scenario}.npy")

    train_group_counts = [
        int((meta_df.iloc[tr_idx]["race"].to_numpy() == grp).sum()) for grp in range(7)
    ]

    tr_loader = make_loader(
        hf_ds_dict, meta_df, tr_idx, batch_size=args.batch_size, is_train=True, oof_logits=oof_logits
    )
    aud_loader = make_loader(hf_ds_dict, meta_df, aud_idx, batch_size=128, is_train=False)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)

    # Load B0 teacher
    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True))
    teacher = teacher.to(device).eval()

    b0_val_l, b0_val_y, b0_val_g = predict_pt(teacher, val_loader, device)
    b0_aud_l, b0_aud_y, b0_aud_g = predict_pt(teacher, aud_loader, device)
    b0_vm = compute_group_metrics(b0_val_l, b0_val_y, b0_val_g, min_cell_support=100)
    b0_am = compute_group_metrics(b0_aud_l, b0_aud_y, b0_aud_g, min_cell_support=50)
    b0_hw = benchmark_onnx_cpu(f"artifacts/teacher_{args.scenario}_fp32.onnx", threads_list=(1, 4), warmup=20, runs=100)

    print(f"\nB0 Reference ({args.scenario}): params={count_params(teacher)} | val_acc={b0_vm['acc']:.4f} "
          f"| wga={b0_vm['wga']:.4f} | eodd={b0_vm['eodd']:.4f} | t4_p95={b0_hw['threads']['t4']['p95_ms']} ms")

    # Precompute both Avg Taylor and Macro-Shrunk CVaR Taylor once on audit_cal
    print("\nComputing audit-cal Taylor sensitivities (Avg & Macro-Shrunk CVaR-30%)...")
    avg_taylor, _, _ = compute_macro_shrunk_cvar_taylor(
        teacher, aud_loader, num_groups=7, device=device, min_cell_support=50, avg_only=True
    )
    cvar_taylor, _, _ = compute_macro_shrunk_cvar_taylor(
        teacher, aud_loader, num_groups=7, device=device, min_cell_support=50, shrinkage_tau=100.0, cvar_frac=0.30
    )

    calib_bal = collect_calibration_images(hf_ds_dict, meta_df, q_idx, get_transforms(False), per_group=16, balanced=True)
    calib_rnd = collect_calibration_images(hf_ds_dict, meta_df, q_idx, get_transforms(False), per_group=16, balanced=False)

    variants = ["B1", "B2", "B3", "B5", "B6", "B7a"]
    rows = [{
        "variant": "B0",
        "seed": 42,
        "params": count_params(teacher),
        "fp32_size_mb": b0_hw["size_mb"],
        "fp32_t1_p95_ms": b0_hw["threads"]["t1"]["p95_ms"],
        "fp32_t4_p95_ms": b0_hw["threads"]["t4"]["p95_ms"],
        "val_acc": round(b0_vm["acc"], 4),
        "val_wga": round(b0_vm["wga"], 4),
        "val_eopp1": round(b0_vm["eopp1"], 4),
        "val_eodd": round(b0_vm["eodd"], 4),
        "delta_wga_lcb": 0.0,
        "delta_eodd_ucb": 0.0,
        "int8_size_mb": None,
        "int8_t4_p95_ms": None,
        "flip_rate": 0.0,
    }]
    flip_reports = {}

    for vid in variants:
        for seed in args.seeds:
            print(f"\n=== Running {vid} (seed={seed}, prune={args.prune_ratio}) ===")
            if vid == "B1":
                pruned = prune_resnet50_depgraph(teacher, args.prune_ratio, device, method="l1")
            elif vid == "B2":
                pruned = prune_resnet50_depgraph(teacher, args.prune_ratio, device, taylor_scores=avg_taylor, method="avg_taylor")
            else:
                pruned = prune_resnet50_depgraph(teacher, args.prune_ratio, device, taylor_scores=cvar_taylor, method="cvar_taylor")

            trained = train_variant(
                vid, pruned, tr_loader, aud_loader, val_loader,
                train_group_counts, b0_am["eodd"], b0_am["eopp1"],
                device=device, epochs=args.epochs, seed=seed,
            )

            v_l, v_y, v_g = predict_pt(trained, val_loader, device)
            vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
            p_boot = paired_stratified_bootstrap(v_l, b0_val_l, v_y, v_g, n_boot=1000, alpha=0.05 / 6.0, seed=seed)

            fp32_onnx = Path(f"artifacts/{vid}_{args.scenario}_s{seed}_fp32.onnx")
            int8_onnx = Path(f"artifacts/{vid}_{args.scenario}_s{seed}_int8.onnx")
            torch.save(trained.cpu(), f"artifacts/{vid}_{args.scenario}_s{seed}.pt")
            export_fp32_onnx(trained, str(fp32_onnx))

            fp32_hw = benchmark_onnx_cpu(fp32_onnx, threads_list=(1, 4), warmup=20, runs=100)
            calib = calib_rnd if vid == "B1" else calib_bal
            quantize_onnx_static_qdq(fp32_onnx, int8_onnx, calib, exclude_fc_head=(vid != "B1"))
            int8_hw = benchmark_onnx_cpu(int8_onnx, threads_list=(1, 4), warmup=20, runs=100)

            # Quick INT8 Flip Audit on first 1,000 val rows for fast turnaround
            from src.evaluation.hardware_profiler import run_onnx_inference
            sub_val_loader = make_loader(hf_ds_dict, meta_df, val_idx[:1000], batch_size=64, is_train=False)
            q_l, q_y, q_g = run_onnx_inference(int8_onnx, sub_val_loader, threads=4)
            f_audit = compute_flip_audit(v_l[:1000], q_l, q_y, q_g, RACE_NAMES)
            flip_reports[f"{vid}_s{seed}"] = f_audit

            row = {
                "variant": vid,
                "seed": seed,
                "params": count_params(trained),
                "fp32_size_mb": fp32_hw["size_mb"],
                "fp32_t1_p95_ms": fp32_hw["threads"]["t1"]["p95_ms"],
                "fp32_t4_p95_ms": fp32_hw["threads"]["t4"]["p95_ms"],
                "val_acc": round(vm["acc"], 4),
                "val_wga": round(vm["wga"], 4),
                "val_eopp1": round(vm["eopp1"], 4),
                "val_eodd": round(vm["eodd"], 4),
                "delta_wga_lcb": round(p_boot["delta_wga_lcb"], 4),
                "delta_eodd_ucb": round(p_boot["delta_eodd_ucb"], 4),
                "int8_size_mb": int8_hw["size_mb"],
                "int8_t4_p95_ms": int8_hw["threads"]["t4"]["p95_ms"],
                "flip_rate": f_audit["overall_flip_rate"],
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(f"results/ablation_{args.scenario}.csv", index=False)
            Path(f"results/flip_audit_{args.scenario}.json").write_text(json.dumps(flip_reports, indent=2))
            print("Saved row:", row)

    print(f"\nDONE! Saved results/ablation_{args.scenario}.csv and results/flip_audit_{args.scenario}.json")


if __name__ == "__main__":
    main()
    