from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TargetHardwareSpec:
    key: str
    display_name: str
    device_label: str
    isa_summary: str
    has_native_int8: bool
    default_power_w: float
    int8_power_scale: float
    fp32_latency_factor_vs_intel_ort: float  # anchored to Intel ONNX FP32 batch-1 latency
    int8_speedup_over_pruned_fp32: float      # < 1.0 means INT8 software emulation is slower
    mixed_int8_fp32_frac: float               # fraction of layers kept in FP32 (Top 20% = 0.20)
    default_size_budget_mb: float
    default_latency_budget_ms: float
    measurement_tag: str
    why_hardware_behaves_this_way: str


HARDWARE_TARGETS: dict[str, TargetHardwareSpec] = {
    "Intel CPU": TargetHardwareSpec(
        key="Intel CPU",
        display_name="Intel CPU (Core i7-13700HX — AVX2, no VNNI)",
        device_label="13th Gen Intel Core i7-13700HX (4T, ONNX Runtime)",
        isa_summary="AVX2 (no AVX-512 VNNI)",
        has_native_int8=False,
        default_power_w=22.0,
        int8_power_scale=0.84,
        fp32_latency_factor_vs_intel_ort=1.00,
        int8_speedup_over_pruned_fp32=0.73,  # ~1.37x slower via INT8 software emulation on AVX2
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=40.0,
        default_latency_budget_ms=10.5,
        measurement_tag="Measured (Host CPU)",
        why_hardware_behaves_this_way=(
            "Your host i7-13700HX lacks AVX-512 VNNI instructions, so Static QDQ INT8 runs via "
            "slower software emulation: INT8 shrinks storage to ~9.5 MB, while physically pruned "
            "FP32 ONNX (B7a) is significantly faster for batch-1 latency (8.87 ms)."
        ),
    ),
    "AMD CPU": TargetHardwareSpec(
        key="AMD CPU",
        display_name="AMD CPU (Ryzen 7 7840U / Zen 4 — AVX-512 VNNI)",
        device_label="AMD Ryzen 7 7840U / Zen 4 (4T)",
        isa_summary="AVX-512 VNNI",
        has_native_int8=True,
        default_power_w=20.0,
        int8_power_scale=0.80,
        fp32_latency_factor_vs_intel_ort=0.92,
        int8_speedup_over_pruned_fp32=1.65,
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=20.0,
        default_latency_budget_ms=8.0,
        measurement_tag="Roofline-Projected",
        why_hardware_behaves_this_way=(
            "Zen 4 supports native AVX-512 VNNI INT8 dot-product instructions, reversing the Intel "
            "non-VNNI trade-off: INT8 models become both ~4x smaller AND ~1.65x faster than pruned FP32."
        ),
    ),
    "NVIDIA GPU": TargetHardwareSpec(
        key="NVIDIA GPU",
        display_name="NVIDIA GPU (GeForce RTX 5050 — CUDA Tensor Cores)",
        device_label="NVIDIA GeForce RTX 5050 Laptop GPU (8 GB VRAM)",
        isa_summary="CUDA / BF16 & FP16 Tensor Cores",
        has_native_int8=True,
        default_power_w=79.1,
        int8_power_scale=0.88,
        fp32_latency_factor_vs_intel_ort=0.67,  # overridden directly by Measured GPU rows
        int8_speedup_over_pruned_fp32=1.15,
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=40.0,
        default_latency_budget_ms=8.0,
        measurement_tag="Measured (Host GPU)",
        why_hardware_behaves_this_way=(
            "In eager PyTorch at batch=1, the RTX 5050 is kernel-launch bound (~5.9 ms FP32, ~7.6 ms BF16 AMP). "
            "At batch=32, Tensor Cores dominate: B7a BF16 AMP reaches 1,487.7 FPS at 52.73 mJ/img "
            "(59.2% less energy per image than Teacher B0)."
        ),
    ),
    "ARM processor": TargetHardwareSpec(
        key="ARM processor",
        display_name="ARM Processor (Cortex-A76 / Raspberry Pi 5 — NEON DotProd)",
        device_label="ARM Cortex-A76 / Raspberry Pi 5 (4T)",
        isa_summary="ARM NEON DotProd (asimddp)",
        has_native_int8=True,
        default_power_w=8.5,
        int8_power_scale=0.82,
        fp32_latency_factor_vs_intel_ort=3.10,
        int8_speedup_over_pruned_fp32=1.85,
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=15.0,
        default_latency_budget_ms=20.0,
        measurement_tag="Roofline-Projected",
        why_hardware_behaves_this_way=(
            "ARM NEON DotProd executes 4x INT8 multiply-accumulates per vector lane. Combining 35% "
            "structured pruning with INT8 cuts latency nearly 4x versus the unpruned FP32 teacher "
            "while keeping power within a Raspberry Pi thermal budget."
        ),
    ),
    "Mobile device": TargetHardwareSpec(
        key="Mobile device",
        display_name="Mobile Device (ARMv9 / Snapdragon-class Smartphone)",
        device_label="Mobile SoC (4T Perf Cores, NEON DotProd / INT8)",
        isa_summary="ARMv9 NEON DotProd / I8MM",
        has_native_int8=True,
        default_power_w=5.0,
        int8_power_scale=0.84,
        fp32_latency_factor_vs_intel_ort=2.23,
        int8_speedup_over_pruned_fp32=2.10,
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=12.0,
        default_latency_budget_ms=14.0,
        measurement_tag="Roofline-Projected",
        why_hardware_behaves_this_way=(
            "Mobile deployments face tight APK/memory caps (<12 MB) and strict 5 W thermal limits. "
            "Uncertainty-Protected Mixed-INT8 (11.06 MB) and Static QDQ INT8 (9.51 MB) fit inside "
            "mobile budgets while leveraging ARMv9 INT8 instructions for real-time speed."
        ),
    ),
    "Edge AI device": TargetHardwareSpec(
        key="Edge AI device",
        display_name="Edge AI Device (INT8 NPU / Jetson-class Accelerator)",
        device_label="Edge AI Accelerator (INT8 NPU / Tensor, 10W envelope)",
        isa_summary="INT8 Systolic / Tensor NPU",
        has_native_int8=True,
        default_power_w=10.0,
        int8_power_scale=0.82,
        fp32_latency_factor_vs_intel_ort=1.44,
        int8_speedup_over_pruned_fp32=3.20,
        mixed_int8_fp32_frac=0.20,
        default_size_budget_mb=12.0,
        default_latency_budget_ms=7.0,
        measurement_tag="Roofline-Projected",
        why_hardware_behaves_this_way=(
            "Dedicated Edge AI NPUs accelerate INT8 matrix/conv ops dramatically (~3.2x faster than "
            "pruned FP32), whereas keeping residual layers in FP32 forces ALU fallbacks. Pruning + "
            "INT8 hits the lowest latency and lowest mJ/image on this hardware class."
        ),
    ),
}

PRIORITY_WEIGHTS: dict[str, dict[str, float]] = {
    "Balanced": {"accuracy": 0.22, "fairness": 0.22, "latency": 0.22, "size": 0.17, "energy": 0.17},
    "Lowest Latency": {"accuracy": 0.15, "fairness": 0.15, "latency": 0.45, "size": 0.10, "energy": 0.15},
    "Strictest Fairness": {"accuracy": 0.25, "fairness": 0.45, "latency": 0.10, "size": 0.10, "energy": 0.10},
    "Smallest Size": {"accuracy": 0.15, "fairness": 0.15, "latency": 0.10, "size": 0.45, "energy": 0.15},
    "Lowest Energy (Green AI)": {"accuracy": 0.15, "fairness": 0.15, "latency": 0.15, "size": 0.15, "energy": 0.40},
}


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def load_verified_candidates(results_dir: Path = Path("results")) -> list[dict[str, Any]]:
    """
    Loads verified FairFace E2 model variants from saved project CSVs, falling back strictly
    to previously measured project metrics if an optional CSV is absent.
    """
    ablation = _safe_read_csv(results_dir / "ablation_e2.csv")
    xdev = _safe_read_csv(results_dir / "cross_device_bench_e2.csv")
    unc = _safe_read_csv(results_dir / "uncertainty_summary_e2.csv")
    inter = _safe_read_csv(results_dir / "intersectional_summary_e2.csv")
    energy = _safe_read_csv(results_dir / "energy_audit_e2.csv")
    cert = _safe_read_csv(results_dir / "fairness_cert_summary_e2.csv")

    # Anchor Intel ONNX FP32 p95 latencies from CSVs
    b0_ort_ms, b1_ort_ms, b7a_ort_ms = 18.36, 9.05, 8.87
    b7a_int8_ort_ms: float | None = None
    if ablation is not None and "variant" in ablation.columns and "fp32_t4_p95_ms" in ablation.columns:
        if "B0" in ablation["variant"].values:
            b0_ort_ms = float(ablation.loc[ablation["variant"] == "B0", "fp32_t4_p95_ms"].values[0])
        if "B1" in ablation["variant"].values:
            b1_ort_ms = float(ablation.loc[ablation["variant"] == "B1", "fp32_t4_p95_ms"].values[0])
        if "B7a" in ablation["variant"].values:
            b7a_ort_ms = float(ablation.loc[ablation["variant"] == "B7a", "fp32_t4_p95_ms"].values[0])
        if "int8_t4_p95_ms" in ablation.columns and "B7a" in ablation["variant"].values:
            raw_i8 = ablation.loc[ablation["variant"] == "B7a", "int8_t4_p95_ms"].values[0]
            if pd.notna(raw_i8) and float(raw_i8) > 0:
                b7a_int8_ort_ms = float(raw_i8)

    if xdev is not None and "vendor" in xdev.columns:
        i8_rows = xdev[(xdev["vendor"] == "Intel") & (xdev["variant"].str.contains("INT8 ONNX", na=False))]
        if len(i8_rows) > 0:
            b7a_int8_ort_ms = float(i8_rows["p95_ms"].values[0])

    # Helper to pull certification status & 95% CIs
    def _cert_lookup(prefix: str, default_acc: float, default_wga: float, default_eodd: float) -> tuple[float, float, float, str]:
        if cert is not None and "model" in cert.columns:
            hit = cert[cert["model"].str.contains(prefix, na=False)]
            if len(hit) > 0:
                r = hit.iloc[0]
                return float(r["acc"]), float(r["wga"]), float(r["eodd"]), f"[{r['eodd_ci_lo']:.4f}, {r['eodd_ci_hi']:.4f}]"
        return default_acc, default_wga, default_eodd, "—"

    b0_acc, b0_wga, b0_eodd, b0_ci = _cert_lookup("B0", 0.8162, 0.7974, 0.1452)
    b1_acc, b1_wga, b1_eodd, b1_ci = _cert_lookup("B1", 0.8118, 0.7853, 0.1658)
    b7a_acc, b7a_wga, b7a_eodd, b7a_ci = _cert_lookup("B7a", 0.8126, 0.7904, 0.1410)

    # Uncertainty-audit metrics
    i8_acc, i8_wga, i8_eodd, i8_flip, i8_kl = 0.8124, 0.7899, 0.1449, 0.0193, 0.00304
    mix_acc, mix_wga, mix_eodd, mix_flip, mix_kl, mix_size = 0.8113, 0.7880, 0.1429, 0.0051, 0.00024, 11.06
    if unc is not None and "variant" in unc.columns:
        u_naive = unc[unc["variant"].str.contains("Naive Uniform INT8", na=False)]
        if len(u_naive) > 0:
            r = u_naive.iloc[0]
            i8_acc, i8_wga, i8_eodd = float(r["test_acc"]), float(r["test_wga"]), float(r["test_eodd"])
            i8_flip, i8_kl = float(r["flip_rate_vs_fp32"]), float(r["mean_kl_vs_fp32"])
        u_prot = unc[unc["variant"].str.contains("Uncertainty-Protected", na=False)]
        if len(u_prot) > 0:
            r = u_prot.iloc[0]
            mix_acc, mix_wga, mix_eodd = float(r["test_acc"]), float(r["test_wga"]), float(r["test_eodd"])
            mix_flip, mix_kl = float(r["flip_rate_vs_fp32"]), float(r["mean_kl_vs_fp32"])
            mix_size = float(r["est_size_mb"])

    # Intersectional B7a-14G metrics
    int_acc, int_wga_race, int_eodd_race, int_wga_14, int_eodd_14 = 0.8136, 0.7859, 0.1715, 0.7984, 0.3060
    if inter is not None and "model" in inter.columns:
        ih = inter[inter["model"].str.contains("Intersectional", na=False)]
        if len(ih) > 0:
            r = ih.iloc[0]
            int_acc = float(r["test_acc"])
            int_wga_race = float(r["race_wga"])
            int_eodd_race = float(r["race_eodd"])
            int_wga_14 = float(r["intersectional_wga"])
            int_eodd_14 = float(r["intersectional_eodd"])

    # Read RTX 5050 measured GPU latency/power if present
    gpu_b0_b1_ms, gpu_b7a_fp32_b1_ms, gpu_b7a_bf16_b1_ms, gpu_b7a_b32_img_ms = 5.91, 5.95, 7.64, 0.78
    gpu_b0_mj, gpu_b1_mj, gpu_b7a_fp32_mj, gpu_b7a_bf16_mj = 129.28, 75.26, 73.00, 52.73
    if xdev is not None and "vendor" in xdev.columns:
        nv = xdev[xdev["vendor"] == "NVIDIA"]
        for pat, target in [
            ("B0", "b0"),
            ("B7a (Pruned FP32)", "b7a_fp32"),
            ("BF16 AMP", "b7a_bf16"),
            ("Batch=32", "b7a_b32"),
        ]:
            hit = nv[nv["variant"].str.contains(pat, regex=False, na=False)]
            if len(hit) > 0:
                if target == "b0":
                    gpu_b0_b1_ms = float(hit["p95_ms"].values[0])
                elif target == "b7a_fp32":
                    gpu_b7a_fp32_b1_ms = float(hit["p95_ms"].values[0])
                elif target == "b7a_bf16":
                    gpu_b7a_bf16_b1_ms = float(hit["p95_ms"].values[0])
                elif target == "b7a_b32":
                    gpu_b7a_b32_img_ms = round(float(hit["p95_ms"].values[0]) / 32.0, 2)

    if energy is not None and "device" in energy.columns:
        ge = energy[energy["device"].str.contains("RTX 5050", na=False)]
        for pat, target in [
            ("B0 (Teacher FP32)", "b0"),
            ("B1 (Conventional", "b1"),
            ("B7a (FairHybrid Pruned)", "b7a_fp32"),
            ("BF16 AMP", "b7a_bf16"),
        ]:
            hit = ge[ge["variant"].str.contains(pat, regex=False, na=False)]
            if len(hit) > 0:
                val = float(hit["energy_mj_per_img"].values[0])
                if target == "b0":
                    gpu_b0_mj = val
                elif target == "b1":
                    gpu_b1_mj = val
                elif target == "b7a_fp32":
                    gpu_b7a_fp32_mj = val
                elif target == "b7a_bf16":
                    gpu_b7a_bf16_mj = val

    return [
        {
            "config_id": "B0",
            "method": "Original (B0 Teacher FP32)",
            "short_name": "Original (B0)",
            "technique": "Uncompressed Baseline",
            "prune_ratio": 0.00,
            "precision_kind": "fp32_unpruned",
            "precision_label": "FP32",
            "params": 23_510_081,
            "size_mb": 89.68,
            "test_acc": round(b0_acc, 4),
            "test_wga": round(b0_wga, 4),
            "test_eodd": round(b0_eodd, 4),
            "eodd_ci95": b0_ci,
            "wga_14g": 0.7956,
            "eodd_14g": 0.2687,
            "flip_rate_vs_fp32": 0.0000,
            "kl_drift": 0.00000,
            "intel_ort_ms": b0_ort_ms,
            "intel_ort_measured": True,
            "gpu_b1_ms": gpu_b0_b1_ms,
            "gpu_b32_img_ms": round(1000.0 / 628.0, 2),
            "gpu_b32_mj": gpu_b0_mj,
            "artifact_path": "artifacts/teacher_e2.pt",
            "cli_command": "python experiments/eval_teacher.py --scenario e2",
        },
        {
            "config_id": "B1",
            "method": "Pruning Only (B1 Conventional FP32)",
            "short_name": "Pruning (B1)",
            "technique": "35% Magnitude Pruning",
            "prune_ratio": 0.35,
            "precision_kind": "fp32_pruned",
            "precision_label": "FP32",
            "params": 9_607_449,
            "size_mb": 36.65,
            "test_acc": round(b1_acc, 4),
            "test_wga": round(b1_wga, 4),
            "test_eodd": round(b1_eodd, 4),
            "eodd_ci95": b1_ci,
            "wga_14g": 0.7920,
            "eodd_14g": 0.2757,
            "flip_rate_vs_fp32": 0.0000,
            "kl_drift": 0.00000,
            "intel_ort_ms": b1_ort_ms,
            "intel_ort_measured": True,
            "gpu_b1_ms": gpu_b7a_fp32_b1_ms,
            "gpu_b32_img_ms": round(1000.0 / 1054.0, 2),
            "gpu_b32_mj": gpu_b1_mj,
            "artifact_path": "artifacts/B1_e2_s42_confirm.pt",
            "cli_command": "python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B1",
        },
        {
            "config_id": "B7a_FP32",
            "method": "Pruning + Fair KD (B7a FP32 ONNX)",
            "short_name": "Pruning + KD (B7a)",
            "technique": "35% CVaR-Taylor + GroupDRO KD",
            "prune_ratio": 0.35,
            "precision_kind": "fp32_pruned",
            "precision_label": "FP32 ONNX",
            "params": 9_607_449,
            "size_mb": 36.61,
            "test_acc": round(b7a_acc, 4),
            "test_wga": round(b7a_wga, 4),
            "test_eodd": round(b7a_eodd, 4),
            "eodd_ci95": b7a_ci,
            "wga_14g": 0.7870,
            "eodd_14g": 0.2614,
            "flip_rate_vs_fp32": 0.0000,
            "kl_drift": 0.00000,
            "intel_ort_ms": b7a_ort_ms,
            "intel_ort_measured": True,
            "gpu_b1_ms": gpu_b7a_fp32_b1_ms,
            "gpu_b32_img_ms": round(1000.0 / 1037.0, 2),
            "gpu_b32_mj": gpu_b7a_fp32_mj,
            "artifact_path": "artifacts/B7a_e2_s42_fp32.onnx",
            "cli_command": "python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a",
        },
        {
            "config_id": "B7a_BF16",
            "method": "Pruning + Fair KD + BF16 (B7a Tensor Core)",
            "short_name": "B7a + BF16 AMP",
            "technique": "35% CVaR-Taylor + GroupDRO KD + BF16",
            "prune_ratio": 0.35,
            "precision_kind": "bf16_pruned",
            "precision_label": "BF16 / FP16",
            "params": 9_607_449,
            "size_mb": 18.32,
            "test_acc": round(b7a_acc, 4),
            "test_wga": round(b7a_wga, 4),
            "test_eodd": round(b7a_eodd, 4),
            "eodd_ci95": b7a_ci,
            "wga_14g": 0.7870,
            "eodd_14g": 0.2614,
            "flip_rate_vs_fp32": 0.0020,
            "kl_drift": 0.00010,
            "intel_ort_ms": round(b7a_ort_ms * 1.15, 2),  # x86 AVX2 lacks fast BF16 fallback
            "intel_ort_measured": False,
            "gpu_b1_ms": gpu_b7a_bf16_b1_ms,
            "gpu_b32_img_ms": gpu_b7a_b32_img_ms,
            "gpu_b32_mj": gpu_b7a_bf16_mj,
            "artifact_path": "artifacts/B7a_e2_s42_confirm.pt",
            "cli_command": "python experiments/run_cross_device_bench.py --scenario e2 --seed 42",
        },
        {
            "config_id": "B7a_INT8",
            "method": "Pruning + Fair KD + INT8 (B7a QDQ INT8)",
            "short_name": "B7a Uniform INT8",
            "technique": "35% CVaR-Taylor + KD + Static QDQ INT8",
            "prune_ratio": 0.35,
            "precision_kind": "int8_pruned",
            "precision_label": "Static QDQ INT8",
            "params": 9_607_449,
            "size_mb": 9.51,
            "test_acc": round(i8_acc, 4),
            "test_wga": round(i8_wga, 4),
            "test_eodd": round(i8_eodd, 4),
            "eodd_ci95": "—",
            "wga_14g": 0.7860,
            "eodd_14g": 0.2630,
            "flip_rate_vs_fp32": round(i8_flip, 4),
            "kl_drift": round(i8_kl, 5),
            "intel_ort_ms": b7a_int8_ort_ms if b7a_int8_ort_ms is not None else round(b7a_ort_ms / 0.73, 2),
            "intel_ort_measured": b7a_int8_ort_ms is not None,
            "gpu_b1_ms": round(gpu_b7a_fp32_b1_ms * 0.96, 2),
            "gpu_b32_img_ms": round(gpu_b7a_b32_img_ms * 0.88, 2),
            "gpu_b32_mj": round(gpu_b7a_bf16_mj * 0.90, 2),
            "artifact_path": "artifacts/B7a_e2_s42_int8.onnx",
            "cli_command": "python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a --quantize int8",
        },
        {
            "config_id": "B7a_HYBRID",
            "method": "Hybrid Protected (B7a Mixed-INT8, Top-20% FP32)",
            "short_name": "Hybrid (B7a Mixed-INT8)",
            "technique": "35% CVaR-Taylor + KD + Uncertainty-Protected INT8",
            "prune_ratio": 0.35,
            "precision_kind": "mixed_int8_pruned",
            "precision_label": "Mixed-INT8 (Top-20% FP32)",
            "params": 9_607_449,
            "size_mb": round(mix_size, 2),
            "test_acc": round(mix_acc, 4),
            "test_wga": round(mix_wga, 4),
            "test_eodd": round(mix_eodd, 4),
            "eodd_ci95": "—",
            "wga_14g": 0.7865,
            "eodd_14g": 0.2620,
            "flip_rate_vs_fp32": round(mix_flip, 4),
            "kl_drift": round(mix_kl, 5),
            "intel_ort_ms": round(b7a_ort_ms * 1.10, 2),
            "intel_ort_measured": False,
            "gpu_b1_ms": round(gpu_b7a_bf16_b1_ms * 0.92, 2),
            "gpu_b32_img_ms": round(gpu_b7a_b32_img_ms * 0.97, 2),
            "gpu_b32_mj": round(gpu_b7a_bf16_mj * 0.96, 2),
            "artifact_path": "artifacts/B7a_e2_s42_fp32.onnx",
            "cli_command": "python experiments/run_uncertainty_audit.py --scenario e2 --seed 42 --protect-frac 0.20",
        },
        {
            "config_id": "B7a_14G",
            "method": "Intersectional Hybrid (B7a-14G Race × Gender)",
            "short_name": "B7a-14G Intersectional",
            "technique": "35% 14-Group CVaR-Taylor + GroupDRO KD",
            "prune_ratio": 0.35,
            "precision_kind": "fp32_pruned",
            "precision_label": "FP32",
            "params": 9_607_449,
            "size_mb": 36.65,
            "test_acc": round(int_acc, 4),
            "test_wga": round(int_wga_race, 4),
            "test_eodd": round(int_eodd_race, 4),
            "eodd_ci95": "—",
            "wga_14g": round(int_wga_14, 4),
            "eodd_14g": round(int_eodd_14, 4),
            "flip_rate_vs_fp32": 0.0000,
            "kl_drift": 0.00000,
            "intel_ort_ms": round(b7a_ort_ms * 1.00, 2),
            "intel_ort_measured": False,
            "gpu_b1_ms": gpu_b7a_fp32_b1_ms,
            "gpu_b32_img_ms": round(1000.0 / 1037.0, 2),
            "gpu_b32_mj": gpu_b7a_fp32_mj,
            "artifact_path": "artifacts/B7a_intersectional_e2_s42.pt",
            "cli_command": "python experiments/run_intersectional_e2.py --scenario e2 --prune-ratio 0.35 --epochs 4 --seed 42",
        },
    ]


def evaluate_on_target(
    hw_key: str,
    gpu_batch_mode: str = "batch1",  # "batch1" or "batch32"
    results_dir: Path = Path("results"),
) -> pd.DataFrame:
    """Computes latency, throughput, energy, and provenance for every candidate on a target device."""
    spec = HARDWARE_TARGETS[hw_key]
    candidates = load_verified_candidates(results_dir)
    b0_ref_ort = candidates[0]["intel_ort_ms"]

    # Reference pruned FP32 latency for this hardware target
    b7a_fp32_ort = next(c["intel_ort_ms"] for c in candidates if c["config_id"] == "B7a_FP32")
    pruned_fp32_hw_ms = b7a_fp32_ort * spec.fp32_latency_factor_vs_intel_ort

    rows = []
    for c in candidates:
        pk = c["precision_kind"]
        if hw_key == "NVIDIA GPU":
            if gpu_batch_mode == "batch32":
                lat_ms = c["gpu_b32_img_ms"]
                eng_mj = c["gpu_b32_mj"]
                src = "Measured (NVML B=32)" if pk in ("fp32_unpruned", "fp32_pruned", "bf16_pruned") and c["config_id"] != "B7a_14G" else "Roofline-Projected"
            else:
                lat_ms = c["gpu_b1_ms"]
                pwr = 33.3 if pk in ("fp32_pruned", "fp32_unpruned") else 31.0
                eng_mj = round(pwr * lat_ms, 1)
                src = "Measured (GPU B=1)" if c["config_id"] in ("B0", "B7a_FP32", "B7a_BF16") else "Roofline-Projected"
            power_w = round((eng_mj / max(0.05, lat_ms)), 1)
        elif hw_key == "Intel CPU":
            lat_ms = c["intel_ort_ms"]
            src = "Measured (Intel ONNX 4T)" if c["intel_ort_measured"] else "ISA-Modeled (AVX2)"
            pwr_base = 28.0 if pk == "fp32_unpruned" else spec.default_power_w
            power_w = pwr_base * (spec.int8_power_scale if "int8" in pk else 1.0)
            eng_mj = round(power_w * lat_ms, 1)
        else:
            # Non-host CPUs, Mobile, and Edge AI via transparent Roofline ISA scaling
            base_fp32 = c["intel_ort_ms"] * spec.fp32_latency_factor_vs_intel_ort
            if pk in ("fp32_unpruned", "fp32_pruned"):
                lat_ms = base_fp32
            elif pk == "bf16_pruned":
                lat_ms = base_fp32 / (1.35 if spec.has_native_int8 else 0.90)
            elif pk == "int8_pruned":
                lat_ms = pruned_fp32_hw_ms / spec.int8_speedup_over_pruned_fp32
            else:  # mixed_int8_pruned (top 20% FP32 + 80% INT8)
                i8_ms = pruned_fp32_hw_ms / spec.int8_speedup_over_pruned_fp32
                f = spec.mixed_int8_fp32_frac
                lat_ms = (1.0 - f) * i8_ms + f * pruned_fp32_hw_ms
            pwr_base = spec.default_power_w * (1.18 if pk == "fp32_unpruned" else 1.0)
            power_w = pwr_base * (spec.int8_power_scale if "int8" in pk else (0.92 if pk == "bf16_pruned" else 1.0))
            eng_mj = round(power_w * lat_ms, 1)
            src = "Roofline-Projected"

        lat_ms = round(float(lat_ms), 2)
        fps = round(1000.0 / max(0.05, lat_ms), 1)
        rows.append(
            {
                "hardware": hw_key,
                "config_id": c["config_id"],
                "method": c["method"],
                "short_name": c["short_name"],
                "technique": c["technique"],
                "precision": c["precision_label"],
                "params": c["params"],
                "size_mb": c["size_mb"],
                "test_acc": c["test_acc"],
                "test_wga": c["test_wga"],
                "test_eodd": c["test_eodd"],
                "eodd_ci95": c["eodd_ci95"],
                "wga_14g": c["wga_14g"],
                "eodd_14g": c["eodd_14g"],
                "flip_rate_pct": round(c["flip_rate_vs_fp32"] * 100.0, 2),
                "kl_drift": c["kl_drift"],
                "latency_ms": lat_ms,
                "throughput_fps": fps,
                "est_power_w": round(power_w, 1),
                "energy_mj_per_img": round(eng_mj, 1),
                "data_source": src,
                "artifact_path": c["artifact_path"],
                "cli_command": c["cli_command"],
            }
        )

    df = pd.DataFrame(rows)
    b0_lat = float(df.loc[df["config_id"] == "B0", "latency_ms"].values[0])
    df["speedup_vs_b0"] = np.round(b0_lat / np.clip(df["latency_ms"], 0.05, None), 2)
    return df


def _norm_01(series: pd.Series, higher_is_better: bool) -> np.ndarray:
    arr = series.to_numpy(dtype=np.float64)
    lo, hi = arr.min(), arr.max()
    span = hi - lo if hi > lo else 1.0
    return (arr - lo) / span if higher_is_better else (hi - arr) / span


def optimize_for_hardware(
    hw_key: str,
    priority: str = "Balanced",
    max_size_mb: float | None = None,
    max_latency_ms: float | None = None,
    max_eodd: float | None = None,
    gpu_batch_mode: str = "batch1",
    results_dir: Path = Path("results"),
) -> tuple[pd.DataFrame, pd.Series, bool]:
    """
    Searches all candidates for the selected hardware under constraints.
    Returns (ranked_df, winner_row, all_constraints_satisfied).
    """
    df = evaluate_on_target(hw_key, gpu_batch_mode=gpu_batch_mode, results_dir=results_dir)
    w = PRIORITY_WEIGHTS[priority]

    score = (
        w["accuracy"] * _norm_01(df["test_acc"], True)
        + w["fairness"] * _norm_01(df["test_eodd"], False)
        + w["latency"] * _norm_01(df["latency_ms"], False)
        + w["size"] * _norm_01(df["size_mb"], False)
        + w["energy"] * _norm_01(df["energy_mj_per_img"], False)
    )
    df["hw_score_100"] = np.round(score * 100.0, 1)

    mask = pd.Series(True, index=df.index)
    if max_size_mb is not None and max_size_mb > 0:
        mask &= df["size_mb"] <= max_size_mb
    if max_latency_ms is not None and max_latency_ms > 0:
        mask &= df["latency_ms"] <= max_latency_ms
    if max_eodd is not None and max_eodd > 0:
        mask &= df["test_eodd"] <= max_eodd

    df["meets_constraints"] = mask
    df = df.sort_values(["meets_constraints", "hw_score_100"], ascending=[False, False]).reset_index(drop=True)
    feasible = bool(mask.any())
    return df, df.iloc[0], feasible


def build_all_hardware_summary(results_dir: Path = Path("results")) -> pd.DataFrame:
    """Finds the best configuration across all 6 hardware targets (for side-by-side comparison)."""
    rec_rows = []
    for hw_key, spec in HARDWARE_TARGETS.items():
        gpu_mode = "batch32" if hw_key == "NVIDIA GPU" else "batch1"
        df, win, _ = optimize_for_hardware(
            hw_key,
            priority="Balanced",
            max_size_mb=spec.default_size_budget_mb,
            max_latency_ms=spec.default_latency_budget_ms,
            gpu_batch_mode=gpu_mode,
            results_dir=results_dir,
        )
        i8_lat = float(df.loc[df["config_id"] == "B7a_INT8", "latency_ms"].values[0])
        fp32_lat = float(df.loc[df["config_id"] == "B7a_FP32", "latency_ms"].values[0])
        rec_rows.append(
            {
                "hardware": hw_key,
                "isa": spec.isa_summary,
                "selected_config": win["short_name"],
                "precision": win["precision"],
                "size_mb": win["size_mb"],
                "latency_ms": win["latency_ms"],
                "b7a_fp32_ms": fp32_lat,
                "b7a_int8_ms": i8_lat,
                "int8_vs_fp32_verdict": (
                    f"INT8 Faster ({fp32_lat / i8_lat:.2f}x)"
                    if i8_lat < fp32_lat
                    else f"INT8 Slower ({i8_lat / fp32_lat:.2f}x)"
                ),
                "test_acc": win["test_acc"],
                "test_eodd": win["test_eodd"],
                "energy_mj_per_img": win["energy_mj_per_img"],
                "hw_score_100": win["hw_score_100"],
                "data_source": win["data_source"],
            }
        )
    return pd.DataFrame(rec_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    all_hw = build_all_hardware_summary(rdir)
    out_summary = rdir / "multi_hw_recommendations_e2.csv"
    all_hw.to_csv(out_summary, index=False)

    full_rows = []
    for hw_key in HARDWARE_TARGETS:
        gpu_mode = "batch32" if hw_key == "NVIDIA GPU" else "batch1"
        df, _, _ = optimize_for_hardware(hw_key, gpu_batch_mode=gpu_mode, results_dir=rdir)
        full_rows.append(df)
    out_full = rdir / "multi_hw_opt_e2.csv"
    pd.concat(full_rows, ignore_index=True).to_csv(out_full, index=False)

    print(f"Saved {out_summary} and {out_full}\n")
    print("=== Automatic Multi-Hardware Optimisation Across All 6 Targets ===")
    print(
        all_hw[
            [
                "hardware",
                "selected_config",
                "size_mb",
                "b7a_fp32_ms",
                "b7a_int8_ms",
                "int8_vs_fp32_verdict",
                "test_eodd",
                "data_source",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()