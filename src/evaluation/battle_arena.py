from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.hardware.multi_hw_optimizer import evaluate_on_target


def _scale_score(series: pd.Series, higher_is_better: bool, floor: float = 25.0) -> np.ndarray:
    """
    Maps raw metrics onto [floor, 100] so radar polygons stay visually legible while
    preserving exact relative ranking (floor=0.0 gives strict min-max 0-100).
    """
    arr = series.to_numpy(dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    if hi <= lo:
        return np.full(len(arr), 100.0)
    norm = (arr - lo) / (hi - lo) if higher_is_better else (hi - arr) / (hi - lo)
    return floor + (100.0 - floor) * norm


def compute_arena_scores(
    hw_key: str = "Intel CPU",
    gpu_batch_mode: str = "batch1",
    weights: dict[str, float] | None = None,
    radar_floor: float = 25.0,
    include_intersectional: bool = True,
    results_dir: Path = Path("results"),
) -> pd.DataFrame:
    """
    Builds the Compression Battle Arena score table across 7 normalized 0-100 evaluation axes:
      Accuracy, Fairness (EOdd), Worst-Group (WGA), Compactness (Size), Speed (Latency),
      Energy Efficiency (mJ/img), and Stability (low flip rate vs FP32).
    """
    df = evaluate_on_target(hw_key, gpu_batch_mode=gpu_batch_mode, results_dir=results_dir)
    if not include_intersectional:
        df = df[df["config_id"] != "B7a_14G"].reset_index(drop=True)

    df["score_accuracy"] = np.round(_scale_score(df["test_acc"], True, radar_floor), 1)
    df["score_fairness"] = np.round(_scale_score(df["test_eodd"], False, radar_floor), 1)
    df["score_wga"] = np.round(_scale_score(df["test_wga"], True, radar_floor), 1)
    df["score_size"] = np.round(_scale_score(df["size_mb"], False, radar_floor), 1)
    df["score_speed"] = np.round(_scale_score(df["latency_ms"], False, radar_floor), 1)
    df["score_energy"] = np.round(_scale_score(df["energy_mj_per_img"], False, radar_floor), 1)
    df["score_stability"] = np.round(_scale_score(df["flip_rate_pct"], False, radar_floor), 1)

    w = weights or {
        "accuracy": 0.18,
        "fairness": 0.20,
        "wga": 0.12,
        "size": 0.15,
        "speed": 0.15,
        "energy": 0.10,
        "stability": 0.10,
    }
    w_sum = max(1e-9, sum(w.values()))
    df["overall_score"] = np.round(
        (
            w["accuracy"] * df["score_accuracy"]
            + w["fairness"] * df["score_fairness"]
            + w["wga"] * df["score_wga"]
            + w["size"] * df["score_size"]
            + w["speed"] * df["score_speed"]
            + w["energy"] * df["score_energy"]
            + w["stability"] * df["score_stability"]
        )
        / w_sum,
        1,
    )

    df = df.sort_values("overall_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def save_selected_champion(row: pd.Series, hw_key: str, out_path: Path = Path("results/arena_selected_champion.json")) -> dict[str, Any]:
    payload = {
        "hardware": hw_key,
        "rank": int(row["rank"]),
        "config_id": str(row["config_id"]),
        "method": str(row["method"]),
        "precision": str(row["precision"]),
        "overall_score": float(row["overall_score"]),
        "test_acc": float(row["test_acc"]),
        "test_wga": float(row["test_wga"]),
        "test_eodd": float(row["test_eodd"]),
        "size_mb": float(row["size_mb"]),
        "latency_ms": float(row["latency_ms"]),
        "energy_mj_per_img": float(row["energy_mj_per_img"]),
        "flip_rate_pct": float(row["flip_rate_pct"]),
        "data_source": str(row["data_source"]),
        "artifact_path": str(row["artifact_path"]),
        "cli_command": str(row["cli_command"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", type=str, default="Intel CPU")
    parser.add_argument("--gpu-batch", choices=["batch1", "batch32"], default="batch1")
    args = parser.parse_args()

    arena_df = compute_arena_scores(hw_key=args.hardware, gpu_batch_mode=args.gpu_batch)
    out_csv = Path("results/battle_arena_scores_e2.csv")
    arena_df.to_csv(out_csv, index=False)
    champ = save_selected_champion(arena_df.iloc[0], args.hardware)

    print(f"Saved {out_csv} and results/arena_selected_champion.json\n")
    print(f"=== Compression Battle Arena Rankings ({args.hardware}) ===")
    print(
        arena_df[
            [
                "rank",
                "short_name",
                "test_acc",
                "test_eodd",
                "size_mb",
                "latency_ms",
                "energy_mj_per_img",
                "flip_rate_pct",
                "overall_score",
            ]
        ].to_string(index=False)
    )
    print(f"\nArena Champion: {champ['method']} (Score: {champ['overall_score']}/100)")


if __name__ == "__main__":
    main()