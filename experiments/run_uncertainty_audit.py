from __future__ import annotations

import argparse
import copy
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
from src.fairness.metrics import compute_group_metrics

RACE_LABELS = [
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
]


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


def binary_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def binary_kl(p_ref: np.ndarray, p_new: np.ndarray) -> np.ndarray:
    pr = np.clip(p_ref, 1e-7, 1.0 - 1e-7)
    pn = np.clip(p_new, 1e-7, 1.0 - 1e-7)
    return pr * np.log(pr / pn) + (1.0 - pr) * np.log((1.0 - pr) / (1.0 - pn))


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(np.int64)
    correct = (pred == y.astype(np.int64)).astype(np.float64)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def fake_quantize_conv_weight(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake quantization."""
    scale = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(w / scale).clamp(-127, 127) * scale


@torch.no_grad()
def predict_pt(model: nn.Module, loader, device: torch.device, max_batches: int | None = None):
    model.eval()
    logits_all, y_all, g_all = [], [], []
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y, g = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(x).view(-1)
        logits_all.append(out.float().cpu().numpy())
        y_all.append(y.numpy())
        g_all.append(g.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)


def profile_layer_uncertainty_sensitivity(
    model: nn.Module,
    aud_loader,
    device: torch.device,
    calib_batches: int = 6,
) -> pd.DataFrame:
    """Quantizes one Conv2d layer at a time on audit_cal to measure exact KL & entropy shift."""
    base_logits, _, _ = predict_pt(model, aud_loader, device, max_batches=calib_batches)
    base_p = sigmoid_np(base_logits)
    base_h = binary_entropy(base_p).mean()
    base_pred = (base_logits >= 0.0).astype(np.int64)

    rows = []
    conv_layers = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    for name, m in conv_layers:
        orig_w = m.weight.data.clone()
        m.weight.data.copy_(fake_quantize_conv_weight(orig_w))

        q_logits, _, _ = predict_pt(model, aud_loader, device, max_batches=calib_batches)
        m.weight.data.copy_(orig_w)

        q_p = sigmoid_np(q_logits)
        q_h = binary_entropy(q_p).mean()
        mean_kl = float(binary_kl(base_p, q_p).mean())
        flip_rate = float(((q_logits >= 0.0).astype(np.int64) != base_pred).mean())
        delta_h = float(q_h - base_h)

        rows.append(
            {
                "layer": name,
                "params": int(orig_w.numel()),
                "mean_kl": round(mean_kl, 6),
                "delta_entropy": round(delta_h, 6),
                "layer_flip_rate": round(flip_rate, 4),
                "sensitivity_score": round(mean_kl + abs(delta_h), 6),
            }
        )

    df = pd.DataFrame(rows).sort_values("sensitivity_score", ascending=False).reset_index(drop=True)
    return df


def build_quantized_model(
    base_model: nn.Module,
    protected_layers: set[str],
    device: torch.device,
) -> tuple[nn.Module, float]:
    """Quantizes all non-protected Conv2d layers to INT8 and returns (model, est_size_mb)."""
    model = copy.deepcopy(base_model).to(device).eval()
    quant_bytes = 0
    fp32_bytes = 0

    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d):
                if name in protected_layers:
                    fp32_bytes += m.weight.numel() * 4
                else:
                    m.weight.data.copy_(fake_quantize_conv_weight(m.weight.data))
                    quant_bytes += m.weight.numel() * 1 + m.out_channels * 4
                if m.bias is not None:
                    fp32_bytes += m.bias.numel() * 4
            elif isinstance(m, (nn.BatchNorm2d, nn.Linear)):
                for p in m.parameters(recurse=False):
                    fp32_bytes += p.numel() * 4

    est_size_mb = (quant_bytes + fp32_bytes) / (1024.0 * 1024.0)
    return model, round(est_size_mb, 2)


def summarize_variant(
    name: str,
    logits: np.ndarray,
    ref_logits: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    est_size_mb: float,
    defer_frac: float = 0.10,
) -> tuple[dict, list[dict]]:
    probs = sigmoid_np(logits)
    ref_probs = sigmoid_np(ref_logits)
    ent = binary_entropy(probs)
    kl = binary_kl(ref_probs, probs)
    preds = (logits >= 0.0).astype(np.int64)
    ref_preds = (ref_logits >= 0.0).astype(np.int64)
    flips = (preds != ref_preds).astype(np.float64)

    m_all = compute_group_metrics(logits, y, g, min_cell_support=100)
    ece = compute_ece(probs, y)
    high_unc_rate = float((ent >= 0.50).mean())  # p in [0.20, 0.80]

    # Selective abstention: defer top defer_frac highest-entropy predictions
    thresh = float(np.quantile(ent, 1.0 - defer_frac))
    keep = ent <= thresh
    m_sel = compute_group_metrics(logits[keep], y[keep], g[keep], min_cell_support=50)

    summary = {
        "variant": name,
        "est_size_mb": est_size_mb,
        "test_acc": round(m_all["acc"], 4),
        "test_wga": round(m_all["wga"], 4),
        "test_eodd": round(m_all["eodd"], 4),
        "flip_rate_vs_fp32": round(float(flips.mean()), 4),
        "mean_entropy": round(float(ent.mean()), 4),
        "mean_kl_vs_fp32": round(float(kl.mean()), 5),
        "ece": round(ece, 4),
        "high_unc_rate": round(high_unc_rate, 4),
        "acc_after_10pct_defer": round(m_sel["acc"], 4),
        "eodd_after_10pct_defer": round(m_sel["eodd"], 4),
    }

    group_rows = []
    for gid in range(7):
        mask = g == gid
        if not mask.any():
            continue
        group_rows.append(
            {
                "variant": name,
                "group": RACE_LABELS[gid],
                "n": int(mask.sum()),
                "mean_entropy": round(float(ent[mask].mean()), 4),
                "high_unc_rate": round(float((ent[mask] >= 0.50).mean()), 4),
                "flip_rate": round(float(flips[mask].mean()), 4),
                "acc": round(float((preds[mask] == y[mask]).mean()), 4),
            }
        )
    return summary, group_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protect-frac", type=float, default=0.20)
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

    ckpt_path = Path(f"artifacts/B7a_{args.scenario}_s{args.seed}_confirm.pt")
    b7a_fp32 = torch.load(ckpt_path, map_location="cpu", weights_only=False).to(device).eval()

    print(f"1. Profiling layer-wise quantization uncertainty sensitivity on audit_cal ({ckpt_path.name})...")
    layer_df = profile_layer_uncertainty_sensitivity(b7a_fp32, aud_loader, device, calib_batches=6)

    n_protect = max(1, int(round(len(layer_df) * args.protect_frac)))
    protected_layers = set(layer_df.head(n_protect)["layer"].tolist())
    layer_df["status"] = layer_df["layer"].apply(
        lambda x: "Protected (FP32)" if x in protected_layers else "Quantized (INT8)"
    )

    print(f"   Protecting top {n_protect}/{len(layer_df)} most uncertainty-sensitive layers in FP32:")
    print(layer_df.head(n_protect)[["layer", "mean_kl", "layer_flip_rate", "status"]].to_string(index=False))

    print("\n2. Evaluating B7a FP32 vs Naive Uniform INT8 vs Uncertainty-Protected Mixed-INT8 on untouched test...")
    fp32_logits, y_test, g_test = predict_pt(b7a_fp32, test_loader, device)
    fp32_size_mb = round(sum(p.numel() * 4 for p in b7a_fp32.parameters()) / (1024.0 * 1024.0), 2)

    naive_int8, naive_size_mb = build_quantized_model(b7a_fp32, set(), device)
    naive_logits, _, _ = predict_pt(naive_int8, test_loader, device)

    prot_int8, prot_size_mb = build_quantized_model(b7a_fp32, protected_layers, device)
    prot_logits, _, _ = predict_pt(prot_int8, test_loader, device)

    sum_rows, grp_rows = [], []
    for label, logits, sz in [
        ("B7a FP32 (Reference)", fp32_logits, fp32_size_mb),
        ("B7a Naive Uniform INT8", naive_logits, naive_size_mb),
        (f"B7a Uncertainty-Protected INT8 (Top {int(args.protect_frac*100)}% FP32)", prot_logits, prot_size_mb),
    ]:
        s, gr = summarize_variant(label, logits, fp32_logits, y_test, g_test, sz)
        sum_rows.append(s)
        grp_rows.extend(gr)

    sum_df = pd.DataFrame(sum_rows)
    grp_df = pd.DataFrame(grp_rows)

    out_sum = Path(f"results/uncertainty_summary_{args.scenario}.csv")
    out_layers = Path(f"results/uncertainty_layers_{args.scenario}.csv")
    out_grp = Path(f"results/uncertainty_by_group_{args.scenario}.csv")
    sum_df.to_csv(out_sum, index=False)
    layer_df.to_csv(out_layers, index=False)
    grp_df.to_csv(out_grp, index=False)

    print(f"\nDone in {time.time() - t0:.1f}s! Saved {out_sum}, {out_layers}, {out_grp}")
    print(sum_df.to_string(index=False))


if __name__ == "__main__":
    main()