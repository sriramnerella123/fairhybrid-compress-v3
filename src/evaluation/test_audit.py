from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.loaders import load_fairface_bundle, make_loader
from src.fairness.metrics import bootstrap_se_and_ci, compute_group_metrics, paired_stratified_bootstrap
from src.models.resnet50_wrapper import build_resnet50_binary

RACE_NAMES = [
    "East Asian", "Indian", "Black", "White",
    "Middle Eastern", "Latino_Hispanic", "Southeast Asian",
]


@torch.no_grad()
def predict_pt(model, loader, device):
    model.eval()
    ls, ys, gs = [], [], []
    for x, y, g in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(x).view(-1)
        ls.append(out.float().cpu().numpy())
        ys.append(y.numpy())
        gs.append(g.numpy())
    return np.concatenate(ls), np.concatenate(ys), np.concatenate(gs)


def main():
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )
    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    test_loader = make_loader(hf_ds_dict, meta_df, test_idx, batch_size=128, is_train=False)

    print(f"Running ONE-SHOT UNTOUCHED TEST AUDIT on n={len(test_idx)} rows...")

    # Load B0 teacher
    b0 = build_resnet50_binary(pretrained=False)
    b0.load_state_dict(torch.load("artifacts/teacher_e2.pt", map_location="cpu", weights_only=True))
    b0 = b0.to(device)
    b0_l, y_t, g_t = predict_pt(b0, test_loader, device)
    b0_m = compute_group_metrics(b0_l, y_t, g_t, min_cell_support=100)
    b0_ci = bootstrap_se_and_ci(b0_l, y_t, g_t, n_boot=500, seed=42)

    report = {
        "B0": {"metrics": b0_m, "ci": b0_ci, "paired_vs_b0": None}
    }
    rows = [{
        "variant": "B0",
        "test_acc": round(b0_m["acc"], 4),
        "test_wga": round(b0_m["wga"], 4),
        "test_eopp1": round(b0_m["eopp1"], 4),
        "test_eodd": round(b0_m["eodd"], 4),
        "eodd_ci95_lo": round(b0_ci["eodd_ci95"][0], 4),
        "eodd_ci95_hi": round(b0_ci["eodd_ci95"][1], 4),
        "delta_wga_lcb": 0.0,
        "delta_eodd_ucb": 0.0,
    }]

    for vid in ("B1", "B3", "B7a"):
        ckpt = Path(f"artifacts/{vid}_e2_s42.pt")
        if not ckpt.exists():
            continue
        m = torch.load(ckpt, map_location="cpu", weights_only=False).to(device)
        cl, _, _ = predict_pt(m, test_loader, device)
        cm = compute_group_metrics(cl, y_t, g_t, min_cell_support=100)
        cci = bootstrap_se_and_ci(cl, y_t, g_t, n_boot=500, seed=42)
        paired = paired_stratified_bootstrap(cl, b0_l, y_t, g_t, n_boot=1000, alpha=0.05 / 6.0, seed=42)
        report[vid] = {"metrics": cm, "ci": cci, "paired_vs_b0": paired}
        rows.append({
            "variant": vid,
            "test_acc": round(cm["acc"], 4),
            "test_wga": round(cm["wga"], 4),
            "test_eopp1": round(cm["eopp1"], 4),
            "test_eodd": round(cm["eodd"], 4),
            "eodd_ci95_lo": round(cci["eodd_ci95"][0], 4),
            "eodd_ci95_hi": round(cci["eodd_ci95"][1], 4),
            "delta_wga_lcb": round(paired["delta_wga_lcb"], 4),
            "delta_eodd_ucb": round(paired["delta_eodd_ucb"], 4),
        })
        print(f"  [{vid}] test_acc={cm['acc']:.4f} | wga={cm['wga']:.4f} | eodd={cm['eodd']:.4f}")

    Path("results/test_final_report.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(rows).to_csv("results/test_summary.csv", index=False)
    print("\nSaved results/test_final_report.json and results/test_summary.csv")


if __name__ == "__main__":
    main()