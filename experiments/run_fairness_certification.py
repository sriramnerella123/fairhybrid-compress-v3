from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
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


@torch.no_grad()
def predict_pt(model: torch.nn.Module, loader, device: torch.device):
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
    return np.concatenate(logits_all), np.concatenate(y_all).astype(np.int64), np.concatenate(g_all).astype(np.int64)


def compute_metrics_from_preds(preds: np.ndarray, y: np.ndarray, g: np.ndarray, num_groups: int = 7) -> dict[str, float]:
    acc = float((preds == y).mean())
    g_acc, g_tpr, g_fpr = [], [], []
    for gid in range(num_groups):
        m = g == gid
        if not m.any():
            continue
        g_acc.append(float((preds[m] == y[m]).mean()))
        pos = m & (y == 1)
        neg = m & (y == 0)
        if pos.any():
            g_tpr.append(float((preds[pos] == 1).mean()))
        if neg.any():
            g_fpr.append(float((preds[neg] == 0).mean() if False else (preds[neg] == 1).mean()))
    tpr_gap = max(g_tpr) - min(g_tpr) if g_tpr else 0.0
    fpr_gap = max(g_fpr) - min(g_fpr) if g_fpr else 0.0
    return {
        "acc": acc,
        "wga": min(g_acc) if g_acc else acc,
        "eodd": max(tpr_gap, fpr_gap),
        "eopp1": tpr_gap,
        "fpr_gap": fpr_gap,
    }


def mcnemar_pvalue(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray) -> tuple[int, int, float]:
    """Continuity-corrected McNemar test between model A and model B on binary correctness."""
    ok_a = p_a == y
    ok_b = p_b == y
    b = int((ok_a & (~ok_b)).sum())  # A right, B wrong
    c = int(((~ok_a) & ok_b).sum())  # A wrong, B right
    if b + c == 0:
        return b, c, 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c) if abs(b - c) > 0 else 0.0
    # Exact 1-df chi-squared survival function: P(Chi2_1 >= x) = erfc(sqrt(x / 2))
    pval = float(math.erfc(math.sqrt(max(0.0, chi2) / 2.0)))
    return b, c, pval


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def stratified_bootstrap_eval(
    preds_dict: dict[str, np.ndarray],
    y: np.ndarray,
    g: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
    num_groups: int = 7,
):
    """
    Runs paired stratified bootstrap (resampling within each demographic group) across all models
    simultaneously so paired differences use identical resamples.
    """
    rng = np.random.default_rng(seed)
    group_indices = [np.where(g == gid)[0] for gid in range(num_groups)]
    model_names = list(preds_dict.keys())

    boot_metrics = {
        m: {k: np.empty(n_boot, dtype=np.float64) for k in ("acc", "wga", "eodd", "eopp1")}
        for m in model_names
    }
    boot_sub_acc = {m: np.empty((n_boot, num_groups), dtype=np.float64) for m in model_names}
    boot_sub_tpr = {m: np.empty((n_boot, num_groups), dtype=np.float64) for m in model_names}
    boot_sub_fpr = {m: np.empty((n_boot, num_groups), dtype=np.float64) for m in model_names}

    for b in range(n_boot):
        # Sample indices per group
        sampled_groups = [rng.choice(idx, size=len(idx), replace=True) for idx in group_indices]
        for m_name in model_names:
            p_arr = preds_dict[m_name]
            total_correct = 0
            total_n = 0
            tprs = []
            fprs = []
            accs = []
            for gid, s_idx in enumerate(sampled_groups):
                pb = p_arr[s_idx]
                yb = y[s_idx]
                corr = pb == yb
                g_acc = float(corr.mean())
                accs.append(g_acc)
                boot_sub_acc[m_name][b, gid] = g_acc
                total_correct += int(corr.sum())
                total_n += len(s_idx)

                pos = yb == 1
                neg = yb == 0
                tpr = float((pb[pos] == 1).mean()) if pos.any() else np.nan
                fpr = float((pb[neg] == 1).mean()) if neg.any() else np.nan
                boot_sub_tpr[m_name][b, gid] = tpr
                boot_sub_fpr[m_name][b, gid] = fpr
                if not np.isnan(tpr):
                    tprs.append(tpr)
                if not np.isnan(fpr):
                    fprs.append(fpr)

            tpr_gap = max(tprs) - min(tprs)
            fpr_gap = max(fprs) - min(fprs)
            boot_metrics[m_name]["acc"][b] = total_correct / total_n
            boot_metrics[m_name]["wga"][b] = min(accs)
            boot_metrics[m_name]["eodd"][b] = max(tpr_gap, fpr_gap)
            boot_metrics[m_name]["eopp1"][b] = tpr_gap

    return boot_metrics, boot_sub_acc, boot_sub_tpr, boot_sub_fpr


def ci95(arr: np.ndarray) -> tuple[float, float, float]:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi), float(arr.std(ddof=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--eodd-cap", type=float, default=0.165)
    parser.add_argument("--acc-tol", type=float, default=0.010)
    args = parser.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    test_loader = make_loader(hf_ds_dict, meta_df, test_idx, batch_size=128, is_train=False)

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    b1 = torch.load(f"artifacts/B1_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False).to(device).eval()
    b7a = torch.load(f"artifacts/B7a_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False).to(device).eval()

    print("1. Collecting untouched test predictions (n = 19,540)...")
    l0, y_test, g_test = predict_pt(teacher, test_loader, device)
    l1, _, _ = predict_pt(b1, test_loader, device)
    l7, _, _ = predict_pt(b7a, test_loader, device)

    preds_dict = {
        "B0 (Teacher FP32)": (l0 >= 0.0).astype(np.int64),
        "B1 (Conventional Pruned)": (l1 >= 0.0).astype(np.int64),
        "B7a (FairHybrid Pruned)": (l7 >= 0.0).astype(np.int64),
    }

    print(f"2. Running {args.n_boot}-resample stratified paired bootstrap...")
    boot_m, boot_sacc, boot_stpr, boot_sfpr = stratified_bootstrap_eval(
        preds_dict, y_test, g_test, n_boot=args.n_boot, seed=args.seed
    )

    # --- Table 1: Model-Level Summary with 95% CIs & Certification ---
    b0_point = compute_metrics_from_preds(preds_dict["B0 (Teacher FP32)"], y_test, g_test)
    summary_rows = []
    for m_name, p_arr in preds_dict.items():
        pt = compute_metrics_from_preds(p_arr, y_test, g_test)
        acc_lo, acc_hi, acc_se = ci95(boot_m[m_name]["acc"])
        wga_lo, wga_hi, wga_se = ci95(boot_m[m_name]["wga"])
        eo_lo, eo_hi, eo_se = ci95(boot_m[m_name]["eodd"])
        eop_lo, eop_hi, _ = ci95(boot_m[m_name]["eopp1"])

        eodd_pass = eo_hi <= args.eodd_cap
        acc_noninf = acc_lo >= (b0_point["acc"] - args.acc_tol)
        status = "CERTIFIED" if (eodd_pass and acc_noninf) else "FAIL"

        summary_rows.append(
            {
                "model": m_name,
                "acc": round(pt["acc"], 4),
                "acc_ci_lo": round(acc_lo, 4),
                "acc_ci_hi": round(acc_hi, 4),
                "acc_se": round(acc_se, 4),
                "wga": round(pt["wga"], 4),
                "wga_ci_lo": round(wga_lo, 4),
                "wga_ci_hi": round(wga_hi, 4),
                "wga_se": round(wga_se, 4),
                "eodd": round(pt["eodd"], 4),
                "eodd_ci_lo": round(eo_lo, 4),
                "eodd_ci_hi": round(eo_hi, 4),
                "eodd_se": round(eo_se, 4),
                "eopp1": round(pt["eopp1"], 4),
                "eopp1_ci_lo": round(eop_lo, 4),
                "eopp1_ci_hi": round(eop_hi, 4),
                "cert_status": status,
            }
        )

    # --- Table 2: Paired Hypothesis Tests (B7a vs B1, B7a vs B0) ---
    paired_rows = []
    comparisons = [
        ("B7a vs. B1 (Conventional)", "B7a (FairHybrid Pruned)", "B1 (Conventional Pruned)"),
        ("B7a vs. B0 (Teacher)", "B7a (FairHybrid Pruned)", "B0 (Teacher FP32)"),
    ]
    for label, m_a, m_b in comparisons:
        pt_a = compute_metrics_from_preds(preds_dict[m_a], y_test, g_test)
        pt_b = compute_metrics_from_preds(preds_dict[m_b], y_test, g_test)
        _, _, mc_p = mcnemar_pvalue(preds_dict[m_a], preds_dict[m_b], y_test)

        for metric, better_dir in [("eodd", "lower"), ("wga", "higher"), ("acc", "higher"), ("eopp1", "lower")]:
            diff_boot = boot_m[m_a][metric] - boot_m[m_b][metric]
            diff_pt = pt_a[metric] - pt_b[metric]
            d_lo, d_hi, d_se = ci95(diff_boot)
            # Two-sided bootstrap p-value against H0: delta = 0
            p_two = float(2.0 * min((diff_boot <= 0.0).mean(), (diff_boot >= 0.0).mean()))
            p_two = min(1.0, max(p_two, 1.0 / args.n_boot))
            # One-sided p-value in direction of improvement
            p_one = float((diff_boot >= 0.0).mean()) if better_dir == "lower" else float((diff_boot <= 0.0).mean())
            p_one = max(p_one, 1.0 / args.n_boot)

            sig = "YES (p < 0.05)" if p_two < 0.05 else ("BORDERLINE (p_1s < 0.05)" if p_one < 0.05 else "NO (n.s.)")
            paired_rows.append(
                {
                    "comparison": label,
                    "metric": metric.upper(),
                    "delta_point": round(diff_pt, 4),
                    "delta_ci_lo": round(d_lo, 4),
                    "delta_ci_hi": round(d_hi, 4),
                    "delta_se": round(d_se, 4),
                    "p_value_two_sided": round(p_two, 4),
                    "p_value_one_sided": round(p_one, 4),
                    "significant_alpha_005": sig,
                    "overall_mcnemar_p": round(mc_p, 4) if metric == "acc" else np.nan,
                }
            )

    # --- Table 3: Per-Subgroup 95% CIs + Holm-Adjusted McNemar (B7a vs B1) ---
    raw_mc_pvals = []
    sub_mc_info = {}
    for gid in range(7):
        mask = g_test == gid
        b_cnt, c_cnt, p_mc = mcnemar_pvalue(
            preds_dict["B7a (FairHybrid Pruned)"][mask],
            preds_dict["B1 (Conventional Pruned)"][mask],
            y_test[mask],
        )
        raw_mc_pvals.append(p_mc)
        sub_mc_info[gid] = (b_cnt, c_cnt, p_mc)
    adj_mc_pvals = holm_bonferroni(raw_mc_pvals)

    sub_rows = []
    for m_name, p_arr in preds_dict.items():
        for gid in range(7):
            mask = g_test == gid
            yb = y_test[mask]
            pb = p_arr[mask]
            acc_pt = float((pb == yb).mean())
            tpr_pt = float((pb[yb == 1] == 1).mean())
            fpr_pt = float((pb[yb == 0] == 1).mean())
            a_lo, a_hi, _ = ci95(boot_sacc[m_name][:, gid])
            t_lo, t_hi, _ = ci95(boot_stpr[m_name][:, gid])
            f_lo, f_hi, _ = ci95(boot_sfpr[m_name][:, gid])

            b_cnt, c_cnt, p_raw = sub_mc_info[gid]
            sub_rows.append(
                {
                    "model": m_name,
                    "group": RACE_LABELS[gid],
                    "n": int(mask.sum()),
                    "acc": round(acc_pt, 4),
                    "acc_ci_lo": round(a_lo, 4),
                    "acc_ci_hi": round(a_hi, 4),
                    "tpr": round(tpr_pt, 4),
                    "tpr_ci_lo": round(t_lo, 4),
                    "tpr_ci_hi": round(t_hi, 4),
                    "fpr": round(fpr_pt, 4),
                    "fpr_ci_lo": round(f_lo, 4),
                    "fpr_ci_hi": round(f_hi, 4),
                    "b7a_wins_vs_b1": b_cnt if "B7a" in m_name else np.nan,
                    "b1_wins_vs_b7a": c_cnt if "B7a" in m_name else np.nan,
                    "mcnemar_p_raw": round(p_raw, 4) if "B7a" in m_name else np.nan,
                    "mcnemar_p_holm": round(adj_mc_pvals[gid], 4) if "B7a" in m_name else np.nan,
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    pair_df = pd.DataFrame(paired_rows)
    sub_df = pd.DataFrame(sub_rows)

    out_sum = Path(f"results/fairness_cert_summary_{args.scenario}.csv")
    out_pair = Path(f"results/fairness_cert_paired_{args.scenario}.csv")
    out_sub = Path(f"results/fairness_cert_subgroups_{args.scenario}.csv")
    sum_df.to_csv(out_sum, index=False)
    pair_df.to_csv(out_pair, index=False)
    sub_df.to_csv(out_sub, index=False)

    print(f"\nDone in {time.time() - t0:.1f}s! Saved {out_sum}, {out_pair}, {out_sub}")
    print("\n=== Model-Level 95% Bootstrap CIs & Certification ===")
    print(sum_df[["model", "acc", "wga", "eodd", "eodd_ci_lo", "eodd_ci_hi", "cert_status"]].to_string(index=False))
    print("\n=== Paired Bootstrap Significance Tests (n_boot=1000) ===")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()
