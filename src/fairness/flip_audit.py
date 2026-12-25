from __future__ import annotations

import numpy as np


def compute_flip_audit(
    fp32_logits: np.ndarray,
    quant_logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    race_names: list[str],
    threshold: float = 0.0,
) -> dict:
    p_fp = (fp32_logits >= threshold).astype(int)
    p_q = (quant_logits >= threshold).astype(int)
    flipped = p_fp != p_q
    f_1to0 = (p_fp == 1) & (p_q == 0)
    f_0to1 = (p_fp == 0) & (p_q == 1)

    rows = []
    for grp_id, name in enumerate(race_names):
        m = g.astype(int) == grp_id
        n = int(m.sum())
        if n == 0:
            continue
        rows.append({
            "group": name,
            "n": n,
            "total_flips": int(flipped[m].sum()),
            "flip_rate": round(float(flipped[m].mean()), 5),
            "flips_1_to_0": int(f_1to0[m].sum()),
            "flips_0_to_1": int(f_0to1[m].sum()),
            "fp32_acc": round(float((p_fp[m] == y[m]).mean()), 4),
            "quant_acc": round(float((p_q[m] == y[m]).mean()), 4),
        })

    return {
        "overall_total_flips": int(flipped.sum()),
        "overall_flip_rate": round(float(flipped.mean()), 5),
        "overall_1_to_0": int(f_1to0.sum()),
        "overall_0_to_1": int(f_0to1.sum()),
        "by_group": rows,
    }