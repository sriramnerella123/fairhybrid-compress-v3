from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    csv_path = Path("results/ablation_e2.csv")
    df = pd.read_csv(csv_path)
    out_dir = Path("results/plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pareto: FP32 t=4 p95 Latency vs Val Accuracy (color = EOdd)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=180)
    sc = ax.scatter(
        df["fp32_t4_p95_ms"],
        df["val_acc"] * 100.0,
        c=df["val_eodd"] * 100.0,
        cmap="RdYlGn_r",
        s=140,
        edgecolors="#1e293b",
        linewidths=1.0,
        zorder=3,
    )
    for _, row in df.iterrows():
        ax.annotate(
            row["variant"],
            (row["fp32_t4_p95_ms"], row["val_acc"] * 100.0),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            fontweight="bold",
        )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("EOdd Gap (pp, lower is fairer)")
    ax.set_xlabel("ONNX Runtime CPU Batch-1 p95 Latency (ms, threads=4)")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("FairHybrid-Compress v3: Latency vs. Accuracy (Colored by EOdd)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "pareto_latency_acc.png")
    plt.close(fig)

    # 2. Ablation bars: WGA vs EOdd
    x = np.arange(len(df))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=180)
    ax.bar(x - w / 2, df["val_wga"] * 100.0, width=w, label="Worst-Group Acc (%)", color="#2563eb")
    ax.bar(x + w / 2, df["val_eodd"] * 100.0, width=w, label="EOdd Gap (pp)", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(df["variant"], fontweight="bold")
    ax.set_ylabel("Percentage / Percentage Points")
    ax.set_title("FairFace E2 (5x Long-Tail): Worst-Group Accuracy & EOdd Across Ablations")
    ax.legend()
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "ablation_fairness_bars.png")
    plt.close(fig)

    # 3. Flip Audit Rate Comparison (compressed variants)
    sub = df[df["variant"] != "B0"].copy()
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=180)
    colors = ["#dc2626" if v == "B1" else ("#16a34a" if v == "B7a" else "#64748b") for v in sub["variant"]]
    bars = ax.bar(sub["variant"], sub["flip_rate"] * 100.0, color=colors)
    for bar, val in zip(bars, sub["flip_rate"] * 100.0):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.12, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("FP32 -> INT8 Prediction Flip Rate (%)")
    ax.set_title("Boundary Stability: FP32 to Static QDQ INT8 Prediction Flips (1,000 Val Rows)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "flip_audit_comparison.png")
    plt.close(fig)

    print(f"Saved 3 high-DPI charts to {out_dir}")


if __name__ == "__main__":
    main()