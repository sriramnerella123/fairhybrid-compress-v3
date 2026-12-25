from __future__ import annotations

import numpy as np


def compute_group_metrics(
    logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    num_groups: int = 7,
    min_cell_support: int = 100,
    threshold: float = 0.0,
) -> dict:
    preds = (logits >= threshold).astype(int)
    y_i = y.astype(int)
    g_i = g.astype(int)

    per_group = {}
    verified_accs, verified_tprs, verified_fprs = [], [], []
    all_accs, all_tprs, all_fprs = [], [], []

    for grp in range(num_groups):
        m = g_i == grp
        m0 = m & (y_i == 0)
        m1 = m & (y_i == 1)
        n0, n1 = int(m0.sum()), int(m1.sum())
        n_tot = int(m.sum())
        if n_tot == 0:
            continue

        acc = float((preds[m] == y_i[m]).mean())
        tpr = float((preds[m1] == 1).mean()) if n1 > 0 else float("nan")
        fpr = float((preds[m0] == 1).mean()) if n0 > 0 else float("nan")
        verified = min(n0, n1) >= min_cell_support

        per_group[grp] = {
            "n": n_tot,
            "n0": n0,
            "n1": n1,
            "acc": acc,
            "tpr": tpr,
            "fpr": fpr,
            "status": "VERIFIED" if verified else "UNVERIFIED (low cell support)",
        }
        all_accs.append(acc)
        if not np.isnan(tpr):
            all_tprs.append(tpr)
        if not np.isnan(fpr):
            all_fprs.append(fpr)
        if verified:
            verified_accs.append(acc)
            verified_tprs.append(tpr)
            verified_fprs.append(fpr)

    accs = verified_accs if verified_accs else all_accs
    tprs = verified_tprs if len(verified_tprs) >= 2 else all_tprs
    fprs = verified_fprs if len(verified_fprs) >= 2 else all_fprs

    tpr_gap = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0

    return {
        "acc": float((preds == y_i).mean()),
        "wga": float(min(accs)) if accs else 0.0,
        "eopp1": tpr_gap,
        "fpr_gap": fpr_gap,
        "eodd": float(max(tpr_gap, fpr_gap)),
        "per_group": per_group,
    }


def _fast_metrics_from_preds(preds: np.ndarray, y: np.ndarray, g: np.ndarray, num_groups: int = 7):
    acc = float((preds == y).mean())
    accs, tprs, fprs = [], [], []
    for grp in range(num_groups):
        m = g == grp
        if not m.any():
            continue
        accs.append((preds[m] == y[m]).mean())
        m1 = m & (y == 1)
        m0 = m & (y == 0)
        if m1.any():
            tprs.append((preds[m1] == 1).mean())
        if m0.any():
            fprs.append((preds[m0] == 1).mean())
    tpr_gap = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0
    fpr_gap = float(max(fprs) - min(fprs)) if len(fprs) >= 2 else 0.0
    return acc, float(min(accs)), tpr_gap, float(max(tpr_gap, fpr_gap))


def bootstrap_se_and_ci(
    logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
    num_groups: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    preds = (logits >= 0.0).astype(int)
    y_i = y.astype(int)
    g_i = g.astype(int)
    cell_indices = [
        np.where((g_i == grp) & (y_i == cls))[0]
        for grp in range(num_groups)
        for cls in (0, 1)
    ]
    cell_indices = [c for c in cell_indices if len(c) > 0]

    eodds, eopps = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(c, size=len(c), replace=True) for c in cell_indices])
        _, _, eopp, eodd = _fast_metrics_from_preds(preds[idx], y_i[idx], g_i[idx], num_groups)
        eodds[b] = eodd
        eopps[b] = eopp

    return {
        "eodd_se": float(eodds.std(ddof=1)),
        "eopp1_se": float(eopps.std(ddof=1)),
        "eodd_ci95": [float(np.percentile(eodds, 2.5)), float(np.percentile(eodds, 97.5))],
        "eopp1_ci95": [float(np.percentile(eopps, 2.5)), float(np.percentile(eopps, 97.5))],
    }


def paired_stratified_bootstrap(
    cand_logits: np.ndarray,
    b0_logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    n_boot: int = 5000,
    alpha: float = 0.05 / 16.0,
    seed: int = 42,
    num_groups: int = 7,
) -> dict:
    """Paired bootstrap comparing candidate - B0 on identical (g, y)-stratified rows."""
    rng = np.random.default_rng(seed)
    c_p = (cand_logits >= 0.0).astype(int)
    b_p = (b0_logits >= 0.0).astype(int)
    y_i = y.astype(int)
    g_i = g.astype(int)

    cells = [
        np.where((g_i == grp) & (y_i == cls))[0]
        for grp in range(num_groups)
        for cls in (0, 1)
    ]
    cells = [c for c in cells if len(c) > 0]

    d_acc = np.empty(n_boot)
    d_wga = np.empty(n_boot)
    d_eopp = np.empty(n_boot)
    d_eodd = np.empty(n_boot)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(c, size=len(c), replace=True) for c in cells])
        ca, cw, ct, ce = _fast_metrics_from_preds(c_p[idx], y_i[idx], g_i[idx], num_groups)
        ba, bw, bt, be = _fast_metrics_from_preds(b_p[idx], y_i[idx], g_i[idx], num_groups)
        d_acc[b] = ca - ba
        d_wga[b] = cw - bw
        d_eopp[b] = ct - bt
        d_eodd[b] = ce - be

    lo_q = 100.0 * alpha
    hi_q = 100.0 * (1.0 - alpha)
    return {
        "delta_acc_mean": float(d_acc.mean()),
        "delta_acc_lcb": float(np.percentile(d_acc, lo_q)),
        "delta_wga_mean": float(d_wga.mean()),
        "delta_wga_lcb": float(np.percentile(d_wga, lo_q)),
        "delta_eopp1_mean": float(d_eopp.mean()),
        "delta_eopp1_ucb": float(np.percentile(d_eopp, hi_q)),
        "delta_eodd_mean": float(d_eodd.mean()),
        "delta_eodd_ucb": float(np.percentile(d_eodd, hi_q)),
        "alpha_one_sided": float(alpha),
        "n_boot": int(n_boot),
    }