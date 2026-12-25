from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import load_fairface_bundle, make_loader
from src.fairness.metrics import compute_group_metrics
from src.models.resnet50_wrapper import build_resnet50_binary


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def compute_psi(ref_probs: np.ndarray, cur_probs: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    r_hist, _ = np.histogram(ref_probs, bins=edges)
    c_hist, _ = np.histogram(cur_probs, bins=edges)
    r_pct = np.clip(r_hist / max(1, len(ref_probs)), 1e-4, 1.0)
    c_pct = np.clip(c_hist / max(1, len(cur_probs)), 1e-4, 1.0)
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def apply_stream_corruption(x: torch.Tensor, shift_type: str) -> torch.Tensor:
    """Applies realistic visual domain shifts in normalized ImageNet tensor space."""
    if shift_type in ("iid", "minority_surge"):
        return x
    if shift_type == "low_light":
        return x * 0.65 - 0.35
    if shift_type == "sensor_noise":
        return x + 0.35 * torch.randn_like(x)
    if shift_type == "combined_shift":
        return x * 0.70 - 0.30 + 0.25 * torch.randn_like(x)
    if shift_type == "severe_shift":
        return x * 0.55 - 0.45 + 0.45 * torch.randn_like(x)
    return x


def sample_window_indices(
    test_idx: np.ndarray,
    test_races: np.ndarray,
    window_size: int,
    minority_boost: bool,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    weights = np.ones(len(test_idx), dtype=np.float64)
    if minority_boost:
        # Upweight Black (2), Middle Eastern (4), Southeast Asian (6)
        weights[np.isin(test_races, [2, 4, 6])] = 2.8
    weights /= weights.sum()
    chosen_pos = rng.choice(len(test_idx), size=min(window_size, len(test_idx)), replace=False, p=weights)
    return test_idx[chosen_pos]


@torch.no_grad()
def eval_stream_window(
    models: dict[str, torch.nn.Module],
    loader,
    shift_type: str,
    device: torch.device,
    seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    torch.manual_seed(seed)
    out_map = {m: ([], [], []) for m in models}
    for batch in loader:
        x = apply_stream_corruption(batch[0].to(device, non_blocking=True), shift_type)
        y_np = batch[1].numpy()
        g_np = batch[2].numpy()
        for m_name, model in models.items():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x).view(-1).float().cpu().numpy()
            out_map[m_name][0].append(logits)
            out_map[m_name][1].append(y_np)
            out_map[m_name][2].append(g_np)
    return {
        m: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]))
        for m, v in out_map.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window-size", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.time()
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    test_races = meta_df.iloc[test_idx]["race"].to_numpy()

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    b1 = torch.load(f"artifacts/B1_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False)
    b7a = torch.load(f"artifacts/B7a_{args.scenario}_s{args.seed}_confirm.pt", map_location="cpu", weights_only=False)

    models = {
        "B0 (Teacher FP32)": teacher.to(device).eval(),
        "B1 (Conventional Pruned)": b1.to(device).eval(),
        "B7a (FairHybrid Pruned)": b7a.to(device).eval(),
    }

    windows = [
        ("T1", "Baseline (IID Stream)", "iid", False),
        ("T2", "Demographic Shift (Minority Surge)", "minority_surge", True),
        ("T3", "Lighting Shift (Low-Light Camera)", "low_light", False),
        ("T4", "Quality Shift (Sensor Noise)", "sensor_noise", False),
        ("T5", "Compound Shift (Minority + Low-Light)", "combined_shift", True),
        ("T6", "Severe Domain Shift (Dark + Heavy Noise)", "severe_shift", True),
    ]

    ref_probs: dict[str, np.ndarray] = {}
    ref_eodd: dict[str, float] = {}
    cusum: dict[str, float] = {m: 0.0 for m in models}
    rows = []

    for step, (w_id, w_label, shift_type, min_boost) in enumerate(windows, start=1):
        w_idx = sample_window_indices(test_idx, test_races, args.window_size, min_boost, seed=args.seed + step)
        w_loader = make_loader(hf_ds_dict, meta_df, w_idx, batch_size=128, is_train=False)
        res = eval_stream_window(models, w_loader, shift_type, device, seed=args.seed + step)

        for m_name, (logits, y, g) in res.items():
            probs = sigmoid_np(logits)
            m = compute_group_metrics(logits, y, g, min_cell_support=25)
            if step == 1:
                ref_probs[m_name] = probs
                ref_eodd[m_name] = m["eodd"]
            psi = compute_psi(ref_probs[m_name], probs)
            eodd_delta = m["eodd"] - ref_eodd[m_name]
            # One-sided CUSUM on EOdd deterioration with slack k = 0.015
            cusum[m_name] = max(0.0, cusum[m_name] + eodd_delta - 0.015)

            if cusum[m_name] >= 0.05 or m["eodd"] >= 0.22 or psi >= 0.25:
                alert = "ALERT: DRIFT DETECTED"
            elif cusum[m_name] >= 0.025 or m["eodd"] >= 0.185 or psi >= 0.10:
                alert = "WATCH"
            else:
                alert = "HEALTHY"

            rows.append(
                {
                    "step": step,
                    "window": w_id,
                    "scenario_label": w_label,
                    "model": m_name,
                    "acc": round(m["acc"], 4),
                    "wga": round(m["wga"], 4),
                    "eodd": round(m["eodd"], 4),
                    "eodd_delta_vs_t1": round(eodd_delta, 4),
                    "cusum_eodd": round(cusum[m_name], 4),
                    "prob_psi": round(psi, 4),
                    "alert_status": alert,
                }
            )
        print(f"  Window {w_id} ({w_label}) evaluated.")

    df = pd.DataFrame(rows)
    out_path = Path(f"results/continual_monitor_{args.scenario}.csv")
    df.to_csv(out_path, index=False)
    print(f"\nDone in {time.time() - t0:.1f}s! Saved {out_path}")
    print(df[["window", "model", "acc", "wga", "eodd", "cusum_eodd", "prob_psi", "alert_status"]].to_string(index=False))


if __name__ == "__main__":
    main()