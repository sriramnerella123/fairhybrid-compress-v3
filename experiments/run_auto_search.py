from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import load_fairface_bundle, make_loader
from src.compression.sensitivity import compute_macro_shrunk_cvar_taylor
from src.compression.structured_prune import count_params, prune_resnet50_depgraph
from src.fairness.hybrid_v3_loss import FairHybridV3Loss
from src.fairness.metrics import bootstrap_se_and_ci, compute_group_metrics
from src.models.resnet50_wrapper import build_resnet50_binary


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fake_quantize_conv_weight(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(w / scale).clamp(-127, 127) * scale


@torch.no_grad()
def predict_pt(model: nn.Module, loader, device: torch.device):
    model.eval()
    logits_all, y_all, g_all = [], [], []
    for batch in loader:
        x, y, g = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(x).view(-1)
        logits_all.append(out.float().cpu().numpy())
        y_all.append(y.numpy())
        g_all.append(g.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)


def stratified_subset(tr_idx: np.ndarray, races: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Returns positions into tr_idx preserving all 7 demographic groups."""
    if frac >= 1.0:
        return np.arange(len(tr_idx), dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = []
    for grp in np.unique(races):
        pos = np.where(races == grp)[0]
        k = max(32, int(round(len(pos) * frac)))
        k = min(k, len(pos))
        chosen.append(rng.choice(pos, size=k, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def apply_precision(
    base_model: nn.Module,
    precision: str,
    protected_layers: set[str],
    device: torch.device,
) -> tuple[nn.Module, float]:
    """Applies FP32, Mixed-INT8 (Top-20% FP32), or Uniform INT8 and returns (model, est_size_mb)."""
    model = copy.deepcopy(base_model).to(device).eval()
    if precision == "FP32":
        size_mb = sum(p.numel() * 4 for p in model.parameters()) / (1024.0 * 1024.0)
        return model, round(size_mb, 2)

    prot = protected_layers if precision == "Mixed-INT8 (Top-20% FP32)" else set()
    q_bytes, f_bytes = 0, 0
    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                if name in prot:
                    f_bytes += m.weight.numel() * 4
                else:
                    m.weight.data.copy_(fake_quantize_conv_weight(m.weight.data))
                    q_bytes += m.weight.numel() + m.out_channels * 4
                if m.bias is not None:
                    f_bytes += m.bias.numel() * 4
            elif isinstance(m, (nn.BatchNorm2d, nn.Linear)):
                for p in m.parameters(recurse=False):
                    f_bytes += p.numel() * 4
    return model, round((q_bytes + f_bytes) / (1024.0 * 1024.0), 2)


def mark_pareto_front(df: pd.DataFrame) -> list[bool]:
    """Pareto optimal over (maximize val_acc, minimize val_eodd, minimize est_size_mb)."""
    acc = df["val_acc"].to_numpy()
    eodd = df["val_eodd"].to_numpy()
    size = df["est_size_mb"].to_numpy()
    is_pareto = []
    for i in range(len(df)):
        dominated = False
        for j in range(len(df)):
            if i == j:
                continue
            if (
                acc[j] >= acc[i]
                and eodd[j] <= eodd[i]
                and size[j] <= size[i]
                and (acc[j] > acc[i] or eodd[j] < eodd[i] or size[j] < size[i])
            ):
                dominated = True
                break
        is_pareto.append(not dominated)
    return is_pareto


def load_protected_layers(scenario: str) -> set[str]:
    lay_path = Path(f"results/uncertainty_layers_{scenario}.csv")
    if lay_path.exists():
        ldf = pd.read_csv(lay_path)
        return set(ldf.loc[ldf["status"] == "Protected (FP32)", "layer"].tolist())
    return {"conv1", "layer1.0.downsample.0", "layer2.0.downsample.0", "layer3.0.downsample.0"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--proxy-frac", type=float, default=0.25)
    parser.add_argument("--proxy-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    tr_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    oof_logits = np.load(f"results/oof_logits_{args.scenario}.npy")

    tr_races = meta_df.iloc[tr_idx]["race"].to_numpy()
    sub_pos = stratified_subset(tr_idx, tr_races, args.proxy_frac, args.seed)
    sub_tr_idx = tr_idx[sub_pos]
    sub_oof = oof_logits[sub_pos] if len(oof_logits) == len(tr_idx) else oof_logits
    sub_group_counts = [
        int((meta_df.iloc[sub_tr_idx]["race"].to_numpy() == grp).sum()) for grp in range(7)
    ]

    tr_loader = make_loader(
        hf_ds_dict, meta_df, sub_tr_idx, batch_size=args.batch_size, is_train=True, oof_logits=sub_oof
    )
    aud_loader = make_loader(hf_ds_dict, meta_df, aud_idx, batch_size=128, is_train=False)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    b0_aud_l, b0_aud_y, b0_aud_g = predict_pt(teacher, aud_loader, device)
    b0_am = compute_group_metrics(b0_aud_l, b0_aud_y, b0_aud_g, min_cell_support=50)

    print("Computing shared CVaR-30% Taylor sensitivity once on audit_cal...")
    cvar_taylor, _, _ = compute_macro_shrunk_cvar_taylor(
        teacher, aud_loader, num_groups=7, device=device,
        min_cell_support=50, shrinkage_tau=100.0, cvar_frac=0.30,
    )
    protected_layers = load_protected_layers(args.scenario)

    # Structured search space across pruning ratio, KD alpha, and dual fairness LR
    arch_candidates = [
        {"prune_ratio": 0.20, "alpha_kd": 0.25, "dual_lr": 1.0, "use_dro": True},
        {"prune_ratio": 0.20, "alpha_kd": 0.50, "dual_lr": 2.0, "use_dro": True},
        {"prune_ratio": 0.35, "alpha_kd": 0.00, "dual_lr": 0.5, "use_dro": False},
        {"prune_ratio": 0.35, "alpha_kd": 0.40, "dual_lr": 1.5, "use_dro": True},
        {"prune_ratio": 0.35, "alpha_kd": 0.60, "dual_lr": 2.5, "use_dro": True},
        {"prune_ratio": 0.50, "alpha_kd": 0.40, "dual_lr": 2.0, "use_dro": True},
    ]
    precisions = ["FP32", "Mixed-INT8 (Top-20% FP32)", "Uniform INT8"]

    rows = []
    trial_id = 0
    for c_idx, cfg_c in enumerate(arch_candidates, start=1):
        t0 = time.time()
        set_seed(args.seed + c_idx)
        pr = cfg_c["prune_ratio"]
        akd = cfg_c["alpha_kd"]
        dlr = cfg_c["dual_lr"]
        use_dro = cfg_c["use_dro"]

        print(
            f"\n[Arch {c_idx}/{len(arch_candidates)}] prune={pr:.2f} | alpha_kd={akd:.2f} "
            f"| dual_lr={dlr:.1f} | dro={use_dro}"
        )
        student = prune_resnet50_depgraph(
            teacher, pr, device, taylor_scores=cvar_taylor, method="cvar_taylor"
        ).to(device)
        params = count_params(student)

        crit = FairHybridV3Loss(
            train_group_counts=sub_group_counts,
            alpha_kd=akd,
            use_dro=use_dro,
            use_adaptive_t=(akd > 0.0),
            eps_eodd=b0_am["eodd"] + 0.01,
            eps_eopp=b0_am["eopp1"] + 0.01,
            dual_lr_init=dlr,
            dual_warmup_epochs=0,
        ).to(device)
        opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)

        mid_step = max(1, len(tr_loader) // 2)
        for ep in range(args.proxy_epochs):
            student.train()
            for step, (x, y, g, t_oof) in enumerate(tr_loader, start=1):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                g = g.to(device, non_blocking=True)
                t_oof = t_oof.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
                ):
                    loss, _ = crit(student(x).view(-1), t_oof, y, g)
                loss.backward()
                opt.step()

                # Mid-epoch dual update so dual_lr actively shapes fairness even in 1-epoch proxy search
                if step == mid_step:
                    a_l, a_y, a_g = predict_pt(student, aud_loader, device)
                    am = compute_group_metrics(a_l, a_y, a_g, min_cell_support=50)
                    bse = bootstrap_se_and_ci(a_l, a_y, a_g, n_boot=100, seed=args.seed + c_idx)
                    crit.dual_step(am["eodd"], am["eopp1"], bse["eodd_se"], bse["eopp1_se"], epoch=ep)
                    student.train()

        # Evaluate all 3 quantization precisions for this pruned/distilled candidate
        fp32_logits = None
        for prec in precisions:
            trial_id += 1
            q_model, size_mb = apply_precision(student, prec, protected_layers, device)
            v_l, v_y, v_g = predict_pt(q_model, val_loader, device)
            if prec == "FP32":
                fp32_logits = v_l
            flip_rate = float(((v_l >= 0.0) != (fp32_logits >= 0.0)).mean())
            vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)

            # Composite search objective: accuracy + WGA - fairness gap - size penalty
            score = vm["acc"] + 0.5 * vm["wga"] - 0.8 * vm["eodd"] - 0.0015 * size_mb
            row = {
                "trial_id": trial_id,
                "prune_ratio": pr,
                "precision": prec,
                "alpha_kd": akd,
                "dual_lr": dlr,
                "use_dro": use_dro,
                "params": params,
                "est_size_mb": size_mb,
                "val_acc": round(vm["acc"], 4),
                "val_wga": round(vm["wga"], 4),
                "val_eodd": round(vm["eodd"], 4),
                "flip_rate": round(flip_rate, 4),
                "search_score": round(float(score), 4),
            }
            rows.append(row)
            print(
                f"   Trial {trial_id:02d} ({prec:26s}) | size={size_mb:5.2f}MB "
                f"| acc={vm['acc']:.4f} | wga={vm['wga']:.4f} | eodd={vm['eodd']:.4f} "
                f"| flip={flip_rate:.4f} | score={score:.4f}"
            )
        print(f"   Arch {c_idx} done in {time.time() - t0:.1f}s")

    df = pd.DataFrame(rows)
    df["pareto_optimal"] = mark_pareto_front(df)
    df = df.sort_values("search_score", ascending=False).reset_index(drop=True)

    out_csv = Path(f"results/auto_search_{args.scenario}.csv")
    out_json = Path(f"results/auto_search_best_{args.scenario}.json")
    df.to_csv(out_csv, index=False)

    best_row = df.iloc[0].to_dict()
    out_json.write_text(json.dumps(best_row, indent=2))

    print(f"\nAutomated Search finished in {time.time() - t_start:.1f}s!")
    print(f"Saved {out_csv} ({len(df)} trials, {int(df['pareto_optimal'].sum())} Pareto-optimal) and {out_json}")
    print("\n=== Top 5 Configurations Found ===")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()