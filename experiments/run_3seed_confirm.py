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
from data.loaders import load_fairface_bundle, make_loader
from src.compression.sensitivity import compute_macro_shrunk_cvar_taylor
from src.compression.structured_prune import count_params, prune_resnet50_depgraph
from src.fairness.hybrid_v3_loss import FairHybridV3Loss
from src.fairness.metrics import (
    bootstrap_se_and_ci,
    compute_group_metrics,
    paired_stratified_bootstrap,
)
from src.models.resnet50_wrapper import build_resnet50_binary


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
    epochs: int = 4,
    lr: float = 3e-4,
    dual_lr_init: float = 1.5,
    seed: int = 42,
):
    set_seed(seed)
    student = student.to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    is_full = variant_id == "B7a"
    crit = FairHybridV3Loss(
        train_group_counts=train_group_counts,
        alpha_kd=0.40 if is_full else 0.0,
        use_dro=is_full,
        use_adaptive_t=is_full,
        eps_eodd=b0_aud_eodd + 0.01,
        eps_eopp=b0_aud_eopp + 0.01,
        dual_lr_init=dual_lr_init,
        dual_warmup_epochs=1,
    ).to(device)

    best_score, best_state = -1e9, None
    lam_history = []
    for ep in range(epochs):
        t0 = time.time()
        student.train()
        for x, y, g, t_oof in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)
            t_oof = t_oof.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s_logits = student(x).view(-1)
                if variant_id in ("B1", "B3"):
                    loss = F.binary_cross_entropy_with_logits(s_logits, y)
                else:
                    loss, _ = crit(s_logits, t_oof, y, g)
            loss.backward()
            opt.step()
        sched.step()

        if is_full:
            a_l, a_y, a_g = predict_pt(student, aud_loader, device)
            am = compute_group_metrics(a_l, a_y, a_g, min_cell_support=50)
            bse = (
                bootstrap_se_and_ci(a_l, a_y, a_g, n_boot=200, seed=seed + ep)
                if not crit.se_frozen
                else {"eodd_se": 0.0, "eopp1_se": 0.0}
            )
            crit.dual_step(am["eodd"], am["eopp1"], bse["eodd_se"], bse["eopp1_se"], epoch=ep)
            lam_history.append(round(float(crit.lambda_eodd), 4))

        v_l, v_y, v_g = predict_pt(student, val_loader, device)
        vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
        sel_score = vm["wga"] - 0.5 * vm["eodd"]
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        print(
            f"  [{variant_id} s={seed}] ep {ep+1}/{epochs} | val_acc={vm['acc']:.4f} "
            f"| wga={vm['wga']:.4f} | eodd={vm['eodd']:.4f} | lam_eo={float(crit.lambda_eodd):.4f} "
            f"| {time.time()-t0:.1f}s"
        )

    student.load_state_dict(best_state)
    return student.to(device), lam_history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--prune-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dual-lr-init", type=float, default=1.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--variants", type=str, nargs="+", default=["B1", "B3", "B7a"])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    tr_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    oof_logits = np.load(f"results/oof_logits_{args.scenario}.npy")
    train_group_counts = [
        int((meta_df.iloc[tr_idx]["race"].to_numpy() == grp).sum()) for grp in range(7)
    ]

    tr_loader = make_loader(
        hf_ds_dict, meta_df, tr_idx, batch_size=args.batch_size, is_train=True, oof_logits=oof_logits
    )
    aud_loader = make_loader(hf_ds_dict, meta_df, aud_idx, batch_size=128, is_train=False)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)
    test_loader = make_loader(hf_ds_dict, meta_df, test_idx, batch_size=128, is_train=False)

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    b0_val_l, b0_val_y, b0_val_g = predict_pt(teacher, val_loader, device)
    b0_aud_l, b0_aud_y, b0_aud_g = predict_pt(teacher, aud_loader, device)
    b0_test_l, b0_test_y, b0_test_g = predict_pt(teacher, test_loader, device)

    b0_vm = compute_group_metrics(b0_val_l, b0_val_y, b0_val_g, min_cell_support=100)
    b0_am = compute_group_metrics(b0_aud_l, b0_aud_y, b0_aud_g, min_cell_support=50)
    b0_tm = compute_group_metrics(b0_test_l, b0_test_y, b0_test_g, min_cell_support=100)
    print(
        f"B0 Ref | val: acc={b0_vm['acc']:.4f} wga={b0_vm['wga']:.4f} eodd={b0_vm['eodd']:.4f} "
        f"| test: acc={b0_tm['acc']:.4f} wga={b0_tm['wga']:.4f} eodd={b0_tm['eodd']:.4f}"
    )

    print("\nComputing Macro-Shrunk CVaR-30% Taylor on audit_cal...")
    cvar_taylor, _, _ = compute_macro_shrunk_cvar_taylor(
        teacher, aud_loader, num_groups=7, device=device,
        min_cell_support=50, shrinkage_tau=100.0, cvar_frac=0.30,
    )

    out_csv = Path(f"results/confirm_3seed_{args.scenario}.csv")
    rows = []
    if out_csv.exists():
        rows = pd.read_csv(out_csv).to_dict(orient="records")
    done_keys = {(r["variant"], int(r["seed"])) for r in rows}

    for vid in args.variants:
        for seed in args.seeds:
            if (vid, int(seed)) in done_keys:
                print(f"Skipping already completed ({vid}, seed={seed})")
                continue

            print(f"\n=== {vid} | seed={seed} | prune={args.prune_ratio} | dual_lr={args.dual_lr_init} ===")
            if vid == "B1":
                pruned = prune_resnet50_depgraph(teacher, args.prune_ratio, device, method="l1")
            else:
                pruned = prune_resnet50_depgraph(
                    teacher, args.prune_ratio, device, taylor_scores=cvar_taylor, method="cvar_taylor"
                )

            trained, lam_hist = train_variant(
                vid, pruned, tr_loader, aud_loader, val_loader,
                train_group_counts, b0_am["eodd"], b0_am["eopp1"],
                device=device, epochs=args.epochs, dual_lr_init=args.dual_lr_init, seed=seed,
            )

            v_l, v_y, v_g = predict_pt(trained, val_loader, device)
            t_l, t_y, t_g = predict_pt(trained, test_loader, device)
            vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
            tm = compute_group_metrics(t_l, t_y, t_g, min_cell_support=100)
            p_val = paired_stratified_bootstrap(v_l, b0_val_l, v_y, v_g, n_boot=1000, alpha=0.05 / 12.0, seed=seed)
            p_test = paired_stratified_bootstrap(t_l, b0_test_l, t_y, t_g, n_boot=1000, alpha=0.05 / 12.0, seed=seed)

            torch.save(trained.cpu(), f"artifacts/{vid}_{args.scenario}_s{seed}_confirm.pt")

            row = {
                "variant": vid,
                "seed": int(seed),
                "params": count_params(trained),
                "val_acc": round(vm["acc"], 4),
                "val_wga": round(vm["wga"], 4),
                "val_eopp1": round(vm["eopp1"], 4),
                "val_eodd": round(vm["eodd"], 4),
                "val_dwga_lcb": round(p_val["delta_wga_lcb"], 4),
                "val_deodd_ucb": round(p_val["delta_eodd_ucb"], 4),
                "test_acc": round(tm["acc"], 4),
                "test_wga": round(tm["wga"], 4),
                "test_eopp1": round(tm["eopp1"], 4),
                "test_eodd": round(tm["eodd"], 4),
                "test_dwga_lcb": round(p_test["delta_wga_lcb"], 4),
                "test_deodd_ucb": round(p_test["delta_eodd_ucb"], 4),
                "lam_final": lam_hist[-1] if lam_hist else 0.0,
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print("Saved:", row)

    # Aggregate 3-seed mean ± std summary
    df = pd.DataFrame(rows)
    cols = ["val_acc", "val_wga", "val_eodd", "test_acc", "test_wga", "test_eodd"]
    summary_rows = []
    for vid, grp in df.groupby("variant"):
        s = {"variant": vid, "n_seeds": int(len(grp))}
        for c in cols:
            s[f"{c}_mean"] = round(float(grp[c].mean()), 4)
            s[f"{c}_std"] = round(float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0, 4)
        summary_rows.append(s)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = Path(f"results/confirm_3seed_summary_{args.scenario}.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("\n=== 3-Seed Mean ± Std Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved {out_csv} and {summary_csv}")


if __name__ == "__main__":
    main()