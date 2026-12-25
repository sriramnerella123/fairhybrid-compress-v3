from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import load_fairface_bundle, make_loader
from src.models.resnet50_wrapper import build_resnet50_binary

RACE_LABELS = [
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
]
GENDER_LABELS = ["Male", "Female"]


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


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


def compute_per_group_channel_taylor(
    teacher: nn.Module,
    aud_loader,
    device: torch.device,
    num_groups: int = 7,
    max_batches: int = 12,
) -> dict[str, np.ndarray]:
    """
    Computes per-group first-order Taylor channel importance |w * grad| for every Conv2d layer.
    Returns dict: layer_name -> array of shape (num_groups, out_channels).
    """
    teacher.eval()
    conv_layers = [(name, m) for name, m in teacher.named_modules() if isinstance(m, nn.Conv2d)]
    accum = {name: np.zeros((num_groups, m.out_channels), dtype=np.float64) for name, m in conv_layers}
    counts = np.zeros(num_groups, dtype=np.float64)

    for b_idx, batch in enumerate(aud_loader):
        if b_idx >= max_batches:
            break
        x, y, g = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True), batch[2]
        g_np = g.numpy()

        for gid in range(num_groups):
            mask = g_np == gid
            n_g = int(mask.sum())
            if n_g == 0:
                continue
            idx = torch.as_tensor(np.where(mask)[0], device=device)
            teacher.zero_grad(set_to_none=True)
            out = teacher(x[idx]).view(-1)
            loss = F.binary_cross_entropy_with_logits(out, y[idx].float(), reduction="sum")
            loss.backward()

            for name, m in conv_layers:
                if m.weight.grad is not None:
                    score = (m.weight.detach() * m.weight.grad.detach()).abs().sum(dim=(1, 2, 3))
                    accum[name][gid] += score.float().cpu().numpy()
            counts[gid] += n_g

    teacher.zero_grad(set_to_none=True)
    for name in accum:
        for gid in range(num_groups):
            if counts[gid] > 0:
                accum[name][gid] /= counts[gid]
    return accum


def stage_from_layer(name: str) -> str:
    if name == "conv1":
        return "Stem (conv1)"
    return name.split(".")[0]


def build_channel_explanations(
    teacher: nn.Module,
    pruned: nn.Module,
    group_taylor: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds layer-level pruning summary and per-channel removal/protection explanations."""
    t_convs = {n: m for n, m in teacher.named_modules() if isinstance(m, nn.Conv2d)}
    p_convs = {n: m for n, m in pruned.named_modules() if isinstance(m, nn.Conv2d)}

    layer_rows = []
    channel_rows = []

    for name, tm in t_convs.items():
        if name not in p_convs:
            continue
        pm = p_convs[name]
        orig_ch = int(tm.out_channels)
        kept_ch = int(pm.out_channels)
        removed_ch = max(0, orig_ch - kept_ch)
        orig_params = int(tm.weight.numel())
        kept_params = int(pm.weight.numel())

        gt = group_taylor[name]  # (7, orig_ch)
        global_score = gt.mean(axis=0)
        # CVaR-30% across 7 groups = mean of top-2 most sensitive groups per channel
        top2_idx = np.argsort(gt, axis=0)[-2:]
        cvar_score = np.take_along_axis(gt, top2_idx, axis=0).mean(axis=0)
        worst_gid = np.argmax(gt, axis=0)
        worst_score = gt[worst_gid, np.arange(orig_ch)]
        l2_norm = tm.weight.detach().float().cpu().flatten(1).norm(p=2, dim=1).numpy()

        # Channels ranked lowest by CVaR-Taylor are removed; compare with global-only ranking
        removed_set = set(np.argsort(cvar_score)[:removed_ch].tolist()) if removed_ch > 0 else set()
        global_would_remove = set(np.argsort(global_score)[:removed_ch].tolist()) if removed_ch > 0 else set()

        fairness_protected_cnt = 0
        for ch_idx in range(orig_ch):
            is_removed = ch_idx in removed_set
            would_be_removed_globally = ch_idx in global_would_remove
            wg_name = RACE_LABELS[int(worst_gid[ch_idx])]

            if is_removed:
                status = "Removed"
                reason = (
                    "Low global & low worst-group Taylor importance (redundant across all 7 groups)"
                    if would_be_removed_globally
                    else "Low CVaR-30% Taylor score relative to kept channels"
                )
            elif would_be_removed_globally:
                status = "Protected (Fairness)"
                fairness_protected_cnt += 1
                reason = f"Low global importance, but protected for {wg_name} (high minority sensitivity)"
            else:
                status = "Kept (Core)"
                reason = f"High cross-group importance (peak sensitivity: {wg_name})"

            # Record detailed channel rows for pruned layers so the dashboard stays crisp and fast
            if removed_ch > 0:
                channel_rows.append(
                    {
                        "layer": name,
                        "stage": stage_from_layer(name),
                        "channel_id": ch_idx,
                        "status": status,
                        "cvar_taylor": round(float(cvar_score[ch_idx]), 6),
                        "global_taylor": round(float(global_score[ch_idx]), 6),
                        "worst_group_taylor": round(float(worst_score[ch_idx]), 6),
                        "most_sensitive_group": wg_name,
                        "l2_norm": round(float(l2_norm[ch_idx]), 4),
                        "reason": reason,
                    }
                )

        layer_rows.append(
            {
                "layer": name,
                "stage": stage_from_layer(name),
                "orig_channels": orig_ch,
                "kept_channels": kept_ch,
                "removed_channels": removed_ch,
                "prune_pct": round(100.0 * removed_ch / orig_ch, 1),
                "fairness_protected_channels": fairness_protected_cnt,
                "orig_params": orig_params,
                "kept_params": kept_params,
                "param_reduction_pct": round(100.0 * (orig_params - kept_params) / max(1, orig_params), 1),
            }
        )

    return pd.DataFrame(layer_rows), pd.DataFrame(channel_rows)


def build_prediction_impact(
    b0_logits: np.ndarray,
    b1_logits: np.ndarray,
    b7a_logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    test_idx: np.ndarray,
    meta_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantifies how channel removal changed predictions per group and extracts sample-level cases."""
    p0, p1, p7 = sigmoid_np(b0_logits), sigmoid_np(b1_logits), sigmoid_np(b7a_logits)
    pred0 = (b0_logits >= 0.0).astype(np.int64)
    pred1 = (b1_logits >= 0.0).astype(np.int64)
    pred7 = (b7a_logits >= 0.0).astype(np.int64)
    yi = y.astype(np.int64)

    impact_rows = []
    for model_label, probs, preds in [
        ("B1 (Conventional Pruned)", p1, pred1),
        ("B7a (FairHybrid Pruned)", p7, pred7),
    ]:
        for gid in range(7):
            mask = g == gid
            if not mask.any():
                continue
            flips = preds[mask] != pred0[mask]
            reg = (pred0[mask] == yi[mask]) & (preds[mask] != yi[mask])
            corr = (pred0[mask] != yi[mask]) & (preds[mask] == yi[mask])
            b0_acc = float((pred0[mask] == yi[mask]).mean())
            pr_acc = float((preds[mask] == yi[mask]).mean())
            impact_rows.append(
                {
                    "model": model_label,
                    "group": RACE_LABELS[gid],
                    "n": int(mask.sum()),
                    "b0_acc": round(b0_acc, 4),
                    "pruned_acc": round(pr_acc, 4),
                    "acc_delta": round(pr_acc - b0_acc, 4),
                    "flip_rate_vs_b0": round(float(flips.mean()), 4),
                    "regressions": int(reg.sum()),
                    "corrections": int(corr.sum()),
                    "net_correct_change": int(corr.sum() - reg.sum()),
                    "mean_prob_shift": round(float(np.abs(probs[mask] - p0[mask]).mean()), 4),
                }
            )

    # Extract concrete sample-level cases for the explainability inspector
    genders_raw = meta_df.iloc[test_idx]["gender"].to_numpy()
    case_rows = []
    for i in range(len(yi)):
        b0_ok = pred0[i] == yi[i]
        b1_ok = pred1[i] == yi[i]
        b7_ok = pred7[i] == yi[i]

        if b0_ok and (not b1_ok) and b7_ok:
            cat = "B1 Regression Prevented by B7a"
            expl = "Conventional pruning broke this prediction; CVaR-Taylor protected its minority channels."
        elif b0_ok and b1_ok and (not b7_ok):
            cat = "B7a Regression vs B0"
            expl = "Channel removal shifted decision boundary across 0.5 threshold."
        elif (not b0_ok) and b7_ok:
            cat = "B7a Correction over B0"
            expl = "FairHybrid pruning + GroupDRO distillation corrected Teacher B0 error."
        else:
            continue

        g_val = genders_raw[i]
        gender_str = GENDER_LABELS[int(g_val)] if str(g_val).isdigit() else str(g_val)
        case_rows.append(
            {
                "sample_id": int(test_idx[i]),
                "category": cat,
                "race": RACE_LABELS[int(g[i])],
                "gender": gender_str,
                "true_label": int(yi[i]),
                "b0_prob": round(float(p0[i]), 3),
                "b1_prob": round(float(p1[i]), 3),
                "b7a_prob": round(float(p7[i]), 3),
                "b1_shift": round(float(p1[i] - p0[i]), 3),
                "b7a_shift": round(float(p7[i] - p0[i]), 3),
                "explanation": expl,
            }
        )

    cases_df = pd.DataFrame(case_rows)
    if len(cases_df) > 0:
        cases_df["abs_diff"] = (cases_df["b1_shift"] - cases_df["b7a_shift"]).abs()
        cases_df = (
            cases_df.sort_values("abs_diff", ascending=False)
            .groupby("category", group_keys=False)
            .head(25)
            .drop(columns=["abs_diff"])
            .reset_index(drop=True)
        )

    return pd.DataFrame(impact_rows), cases_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib-batches", type=int, default=12)
    args = parser.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    aud_loader = make_loader(hf_ds_dict, meta_df, aud_idx, batch_size=128, is_train=False)
    test_loader = make_loader(hf_ds_dict, meta_df, test_idx, batch_size=128, is_train=False)

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    b1 = torch.load(f"artifacts/B1_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False).to(device).eval()
    b7a = torch.load(f"artifacts/B7a_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False).to(device).eval()

    print("1. Computing per-group channel Taylor scores on audit_cal (explaining WHY channels were removed/protected)...")
    group_taylor = compute_per_group_channel_taylor(
        teacher, aud_loader, device, num_groups=7, max_batches=args.calib_batches
    )
    layer_df, channel_df = build_channel_explanations(teacher, b7a, group_taylor)

    print("2. Auditing prediction impact of channel removal (B0 -> B1 vs B0 -> B7a) on untouched test set...")
    b0_l, y_test, g_test = predict_pt(teacher, test_loader, device)
    b1_l, _, _ = predict_pt(b1, test_loader, device)
    b7a_l, _, _ = predict_pt(b7a, test_loader, device)
    impact_df, cases_df = build_prediction_impact(b0_l, b1_l, b7a_l, y_test, g_test, test_idx, meta_df)

    out_layers = Path(f"results/explain_layers_{args.scenario}.csv")
    out_channels = Path(f"results/explain_channels_{args.scenario}.csv")
    out_impact = Path(f"results/explain_prediction_impact_{args.scenario}.csv")
    out_cases = Path(f"results/explain_sample_cases_{args.scenario}.csv")

    layer_df.to_csv(out_layers, index=False)
    channel_df.to_csv(out_channels, index=False)
    impact_df.to_csv(out_impact, index=False)
    cases_df.to_csv(out_cases, index=False)

    total_orig = int(layer_df["orig_channels"].sum())
    total_rem = int(layer_df["removed_channels"].sum())
    total_prot = int(layer_df["fairness_protected_channels"].sum())
    saved_cnt = int((cases_df["category"] == "B1 Regression Prevented by B7a").sum()) if len(cases_df) else 0

    print(f"\nDone in {time.time() - t0:.1f}s!")
    print(f"Channels: {total_rem}/{total_orig} removed ({100.0*total_rem/total_orig:.1f}%) | {total_prot} channels explicitly protected for minority fairness")
    print(f"Saved: {out_layers}, {out_channels}, {out_impact}, {out_cases}")
    print("\n=== Per-Group Prediction Impact (B0 -> B1 vs B0 -> B7a) ===")
    print(impact_df.to_string(index=False))


if __name__ == "__main__":
    main()