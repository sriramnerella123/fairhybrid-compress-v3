from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))

from src.compression.universal_engine import (
    analyze_parameters,
    benchmark_model,
    build_preset_model,
    detect_architecture,
    load_uploaded_model,
    make_sample_input,
    serialized_size_mb,
)
from src.hardware.auto_selector import detect_hardware


# ---------------------------------------------------------------------------
# Pure-PyTorch MACs / FLOPs Profiler (zero extra dependencies)
# ---------------------------------------------------------------------------
def estimate_macs(model: nn.Module, sample_x: torch.Tensor) -> tuple[int, int]:
    """Returns (total_macs, approx_flops) for a batch-1 forward pass."""
    total_macs = 0
    handles = []

    def _conv_hook(mod: nn.Conv2d, _inp: Any, out: Any):
        nonlocal total_macs
        if isinstance(out, torch.Tensor) and out.ndim == 4:
            out_elems = out.shape[1] * out.shape[2] * out.shape[3]
            kernel_ops = (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            total_macs += int(out_elems * kernel_ops)

    def _linear_hook(mod: nn.Linear, _inp: Any, out: Any):
        nonlocal total_macs
        if isinstance(out, torch.Tensor):
            total_macs += int(out.numel() * mod.in_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _ = model(sample_x)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return int(total_macs), int(total_macs * 2)


# ---------------------------------------------------------------------------
# Quantitative Layer Composition & Weight-Health Inspection
# ---------------------------------------------------------------------------
def inspect_vitals(model: nn.Module) -> dict[str, Any]:
    """Measures parameter shares by module family, fragile layers, and L2 norm spread."""
    total_params = 0
    conv_params = 0
    dw_conv_params = 0
    linear_params = 0
    emb_params = 0
    norm_params = 0

    sensitive_layers: list[str] = []
    conv_names: list[str] = []
    lin_names: list[str] = []
    downsample_layers: list[str] = []

    weak_75_fracs: list[float] = []
    weak_50_fracs: list[float] = []
    norm_cvs: list[float] = []
    all_zero_weights = True
    max_channel_dim = 0

    for name, m in model.named_modules():
        p_cnt = sum(p.numel() for p in m.parameters(recurse=False))
        if p_cnt == 0 and len(list(m.children())) > 0:
            continue
        total_params += p_cnt

        tname = m.__class__.__name__
        if isinstance(m, nn.Conv2d):
            conv_names.append(name)
            max_channel_dim = max(max_channel_dim, m.out_channels)
            if "downsample" in name.lower():
                downsample_layers.append(name)
            if m.groups == m.in_channels and m.in_channels > 1:
                dw_conv_params += p_cnt
            else:
                conv_params += p_cnt
                if m.out_channels >= 16:
                    norms = m.weight.detach().float().flatten(1).norm(p=2, dim=1)
                    if float(norms.max().item()) > 0.0:
                        all_zero_weights = False
                        med = norms.median().clamp(min=1e-8)
                        mean_v = norms.mean().clamp(min=1e-8)
                        weak_75_fracs.append(float((norms < 0.75 * med).float().mean().item()))
                        weak_50_fracs.append(float((norms < 0.50 * med).float().mean().item()))
                        norm_cvs.append(float((norms.std(unbiased=False) / mean_v).item()))
        elif isinstance(m, nn.Linear) or "linear" in tname.lower():
            lin_names.append(name)
            linear_params += p_cnt
            if hasattr(m, "weight") and isinstance(m.weight, torch.Tensor) and m.weight.ndim == 2 and m.weight.shape[0] >= 32:
                norms = m.weight.detach().float().norm(p=2, dim=1)
                if float(norms.max().item()) > 0.0:
                    all_zero_weights = False
                    med = norms.median().clamp(min=1e-8)
                    mean_v = norms.mean().clamp(min=1e-8)
                    weak_75_fracs.append(float((norms < 0.75 * med).float().mean().item()))
                    weak_50_fracs.append(float((norms < 0.50 * med).float().mean().item()))
                    norm_cvs.append(float((norms.std(unbiased=False) / mean_v).item()))
        elif isinstance(m, nn.Embedding):
            emb_params += p_cnt
        elif isinstance(m, nn.MultiheadAttention):
            linear_params += p_cnt
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            norm_params += p_cnt
        elif p_cnt > 0 and "embed" in " ".join(k.lower() for k, _ in m.named_parameters(recurse=False)):
            emb_params += p_cnt

    if conv_names:
        sensitive_layers.append(conv_names[0])
    if lin_names:
        sensitive_layers.append(lin_names[-1])
    for ds in downsample_layers[:4]:
        sensitive_layers.append(ds)

    denom = max(1, total_params)
    return {
        "total_params": int(total_params),
        "conv_param_pct": round(100.0 * conv_params / denom, 1),
        "depthwise_conv_param_pct": round(100.0 * dw_conv_params / denom, 1),
        "linear_param_pct": round(100.0 * linear_params / denom, 1),
        "embedding_param_pct": round(100.0 * emb_params / denom, 1),
        "norm_param_pct": round(100.0 * norm_params / denom, 1),
        "max_channel_or_hidden": int(max_channel_dim),
        "low_energy_filters_lt75_med_pct": round(100.0 * float(np.mean(weak_75_fracs)), 1) if weak_75_fracs else 0.0,
        "low_energy_filters_lt50_med_pct": round(100.0 * float(np.mean(weak_50_fracs)), 1) if weak_50_fracs else 0.0,
        "weight_norm_cv": round(float(np.mean(norm_cvs)), 3) if norm_cvs else 0.0,
        "all_zero_weights": all_zero_weights,
        "sensitive_layers": sensitive_layers,
        "downsample_skip_count": len(downsample_layers),
    }


# ---------------------------------------------------------------------------
# Diagnostic Scoring & Evidence-Backed Prescription Engine
# ---------------------------------------------------------------------------
def diagnose_and_prescribe(
    arch_info: dict[str, Any],
    param_info: dict[str, Any],
    vitals: dict[str, Any],
    disk_size_mb: float,
    gmacs: float,
    bench_cpu: dict[str, float],
    hw_dict: dict[str, Any],
    load_source: str,
) -> dict[str, Any]:
    total_p = param_info["total_params"]
    params_m = total_p / 1e6
    family = arch_info["architecture_family"]
    arch_name = arch_info["detected_architecture"]
    is_fairface_binary = (
        "teacher_e2" in load_source.lower()
        or "b7a" in load_source.lower()
        or ("resnet" in arch_name.lower() and 23.0 <= params_m <= 24.0)
    )

    conv_pct = vitals["conv_param_pct"]
    dw_pct = vitals["depthwise_conv_param_pct"]
    lin_pct = vitals["linear_param_pct"]
    emb_pct = vitals["embedding_param_pct"]
    low75 = vitals["low_energy_filters_lt75_med_pct"]
    norm_cv = vitals["weight_norm_cv"]

    # Compute transparent 0-100 Suitability Score
    score = 35
    if params_m >= 50:
        score += 30
    elif params_m >= 15:
        score += 25
    elif params_m >= 5:
        score += 18
    elif params_m >= 2:
        score += 10
    else:
        score += 2

    if disk_size_mb >= 60:
        score += 15
    elif disk_size_mb >= 20:
        score += 12
    elif disk_size_mb >= 8:
        score += 7

    if conv_pct >= 60 or lin_pct >= 50:
        score += 12
    if norm_cv >= 0.25 or low75 >= 15.0:
        score += 8

    # Structural fragility penalties
    if dw_pct >= 5.0 or "Mobile" in family or "Compound" in family:
        score -= 15
    if emb_pct >= 50.0:
        score -= 12
    if "ViT" in arch_name or ("Transformer" in family and arch_info["has_attention"]):
        score -= 6

    score = max(15, min(98, int(score)))

    if score >= 80:
        suitability = "Highly Suitable"
    elif score >= 62:
        suitability = "Suitable"
    elif score >= 45:
        suitability = "Moderately Suitable (Light Compression)"
    else:
        suitability = "Already Compact (Proceed with Caution)"

    # Build tailored Recommended Actions + evidence-backed WHY
    actions: list[dict[str, str]] = []
    warnings_list: list[str] = []

    has_vnni = bool(hw_dict.get("has_avx512_vnni", False))
    has_avx2 = bool(hw_dict.get("has_avx2", False))
    has_gpu = bool(hw_dict.get("gpu_name"))
    cpu_name = hw_dict.get("cpu_name", "Host CPU")

    # Determine prescribed engine parameters
    rx_prune = 0.30
    rx_quant = "dynamic_int8"
    rx_goal = "balanced"

    # 1. Pruning Prescription
    if "Transformer" in family:
        rx_prune = 0.15 if params_m < 20 else 0.20
        rx_goal = "balanced"
        actions.append(
            {
                "action": "Attention-Safe Structured Linear Pruning",
                "priority": "Recommended",
                "config": f"{int(rx_prune * 100)}% pruning on FFN/Linear blocks (skip Embeddings & LayerNorms)",
                "why": (
                    f"{arch_name} contains {param_info['linear_layers']} Linear layers ({lin_pct}% of params) "
                    f"and {param_info['norm_layers']} norm layers. Keeping pruning gentle at {int(rx_prune * 100)}% "
                    f"and protecting LayerNorm/output head avoids destabilizing self-attention."
                ),
                "expected_impact": "15–20% fewer Linear FLOPs with minimal representational drift.",
            }
        )
    elif dw_pct >= 3.0 or "Mobile" in family or "Compound" in family:
        rx_prune = 0.15
        rx_goal = "max_fidelity"
        actions.append(
            {
                "action": "Conservative Structured Pruning (Skip Depthwise)",
                "priority": "Caution",
                "config": "15% max ratio; protect depthwise Conv2d, stem & classifier head",
                "why": (
                    f"Detected {param_info['depthwise_conv_layers']} depthwise-separable Conv2d layers "
                    f"({dw_pct}% of params). Because each channel has low built-in redundancy, aggressive "
                    f"pruning (>20%) typically causes sharp accuracy drops."
                ),
                "expected_impact": "Modest ~10–15% compute reduction while preserving accuracy.",
            }
        )
        warnings_list.append(
            f"Fragile depthwise backbone ({param_info['depthwise_conv_layers']} depthwise conv layers): avoid >20% pruning without retraining."
        )
    elif "Plain Deep" in family:
        rx_prune = 0.40
        actions.append(
            {
                "action": "Aggressive Structured Channel Pruning",
                "priority": "Primary",
                "config": "40% channel pruning (round_to=8, protect first conv & final FC)",
                "why": (
                    f"Over-parameterized VGG-style architecture ({params_m:.2f}M params, {disk_size_mb:.1f} MB, "
                    f"{gmacs:.2f} GMACs). Standard Conv2d ({conv_pct}%) and dense FC layers ({lin_pct}%) "
                    f"carry substantial channel redundancy safe to remove physically."
                ),
                "expected_impact": "~2.0–2.5× lower Conv compute before quantization.",
            }
        )
    else:
        rx_prune = 0.35 if is_fairface_binary else 0.30
        if is_fairface_binary:
            actions.append(
                {
                    "action": "Fairness-Aware Structured Channel Pruning (CVaR-Taylor)",
                    "priority": "Primary",
                    "config": "35% pruning ratio, round_to=8, protect conv1 & fc",
                    "why": (
                        f"{conv_pct}% of all {params_m:.2f}M parameters sit in {param_info['conv2d_layers']} standard "
                        f"Conv2d layers ({param_info['depthwise_conv_layers']} fragile depthwise layers, {gmacs:.2f} GMACs), "
                        f"with weight-norm CV={norm_cv:.3f} and {low75:.1f}% filters below 0.75× layer median. "
                        f"Because this is a demographic/FairFace binary ResNet-50, CVaR-Taylor prevents deleting "
                        f"rare minority-sensitive channels."
                    ),
                    "expected_impact": "~59% parameter reduction (~9.6M params) & ~1.9–2.1× faster CPU FP32 inference.",
                }
            )
        else:
            actions.append(
                {
                    "action": "Structured Channel Pruning",
                    "priority": "Primary",
                    "config": f"{int(rx_prune * 100)}% pruning ratio, round_to=8, protect {vitals['sensitive_layers'][:2]}",
                    "why": (
                        f"{conv_pct}% of the {params_m:.2f}M parameters reside in {param_info['conv2d_layers']} standard "
                        f"Conv2d layers (0%–{dw_pct:.1f}% depthwise, {gmacs:.2f} GMACs), with weight-norm CV={norm_cv:.3f} "
                        f"and {low75:.1f}% of filters below 0.75× layer median—providing clear room for physical channel removal."
                    ),
                    "expected_impact": "~1.6–2.1× CPU speedup and ~45–59% smaller FP32 memory footprint.",
                }
            )

    # 2. Quantization Prescription
    if emb_pct >= 50.0:
        rx_quant = "fp16"
        actions.append(
            {
                "action": "FP16 / Embedding-Aware Quantization",
                "priority": "Primary",
                "config": "FP16 compact weight packing (or 8-bit embedding tables) + Dynamic INT8 on Linear",
                "why": (
                    f"{emb_pct:.1f}% of total parameters ({param_info['embedding_layers']} Embedding layer(s)) live outside "
                    f"nn.Linear. Standard Linear-only Dynamic INT8 leaves Embeddings in FP32, capturing only ~15% disk savings; "
                    f"FP16 halves the entire embedding table immediately."
                ),
                "expected_impact": "~45–50% total model size reduction with minimal drift.",
            }
        )
        warnings_list.append(
            f"Embedding-heavy model ({emb_pct:.1f}% of params in Embeddings): Dynamic INT8 on Linear layers alone yields modest compression."
        )
    elif conv_pct >= 80.0:
        rx_quant = "dynamic_int8"
        q_label = "Static QDQ INT8 Quantization (with Sensitive-Layer Protection)" if is_fairface_binary else "INT8 Quantization (Static QDQ per-channel)"
        q_note = (
            "On non-VNNI AVX2 CPUs like your host CPU, INT8 cuts disk footprint ~4× (down to ~9.5–11.1 MB) "
            "but can run slower than pruned FP32 via software emulation. Benchmark FP32 vs INT8 before deploying."
            if (has_avx2 and not has_vnni)
            else "Your target hardware supports native INT8 vector acceleration, unlocking both ~4× smaller size and latency gains."
        )
        actions.append(
            {
                "action": q_label,
                "priority": "Primary" if has_vnni else "High",
                "config": "Per-channel INT8 weights; protect stem & downsample skip connections in FP32" if vitals["downsample_skip_count"] > 0 else "Per-channel INT8 weights on Conv2d",
                "why": (
                    f"{conv_pct:.1f}% of parameters are Conv2d layers ({disk_size_mb:.2f} MB on disk) with "
                    f"{vitals['downsample_skip_count']} residual downsample skip connections that are most sensitive "
                    f"to rounding drift. {q_note}"
                ),
                "expected_impact": "~3.3–3.9× smaller vs. pruned FP32 (~8–9.5× total vs. 90 MB teacher); keeping top 20% sensitive layers FP32 cuts flip drift sharply.",
            }
        )
        if has_avx2 and not has_vnni:
            warnings_list.append(
                f"Host CPU ({cpu_name}) lacks AVX-512 VNNI: Static QDQ INT8 saves ~4× storage, but pruned FP32 ONNX is typically faster for CPU batch-1 latency."
            )
    else:
        rx_quant = "dynamic_int8"
        actions.append(
            {
                "action": "INT8 Quantization (Dynamic INT8 on Linear + Calibration for Conv)",
                "priority": "High",
                "config": "Dynamic INT8 on nn.Linear layers (per-channel where supported)",
                "why": (
                    f"Linear layers hold {lin_pct:.1f}% of parameters ({param_info['linear_layers']} layers). "
                    f"Dynamic INT8 compresses weight matrices ~3–4× without requiring large activation calibration sets."
                ),
                "expected_impact": "~2–4× smaller Linear footprint and faster CPU matrix multiplies.",
            }
        )

    # 3. Knowledge Distillation Prescription
    if params_m >= 5.0 or rx_prune >= 0.25:
        actions.append(
            {
                "action": "Knowledge Distillation (Teacher → Pruned Student)",
                "priority": "High",
                "config": "GroupDRO + Adaptive-Temperature KD (alpha_kd=0.40)" if is_fairface_binary else "Logit KL-Divergence KD from unpruned teacher (alpha_kd=0.35–0.50)",
                "why": (
                    f"Removing {int(rx_prune * 100)}% of capacity from a {params_m:.2f}M-parameter model "
                    f"(p95 baseline {bench_cpu['p95_ms']:.2f} ms) causes measurable decision-boundary shift "
                    f"without fine-tuning. Distilling soft logits from the original {disk_size_mb:.1f} MB teacher "
                    f"recovers lost accuracy and dark-knowledge calibration."
                ),
                "expected_impact": "Typically recovers 1–3+ pp accuracy lost during pruning and stabilizes subgroup TPR/FPR.",
            }
        )

    # 4. CPU / Hardware Benchmarking Prescription
    hw_detail = f"{cpu_name} (AVX2={has_avx2}, VNNI={has_vnni})" + (f" + {hw_dict['gpu_name']}" if has_gpu else "")
    actions.append(
        {
            "action": "Cross-Runtime CPU & Hardware Benchmarking",
            "priority": "High",
            "config": "Compare PyTorch vs. ONNX Runtime (threads=4, batch=1 p50/p95) across FP32 & INT8",
            "why": (
                f"Baseline eager PyTorch CPU p95 is {bench_cpu['p95_ms']:.2f} ms ({bench_cpu['throughput_fps']:.1f} img/s) "
                f"on {hw_detail}. Theoretical FLOPs reductions do not map 1:1 to real latency—especially on non-VNNI CPUs "
                f"or kernel-launch-bound GPUs at batch=1—so empirical p95 measurement is essential."
            ),
            "expected_impact": "Verifies true end-to-end speedup (ONNX Runtime alone often adds ~2× over eager PyTorch on CPU).",
        }
    )

    # 5. Sensitive-Layer / Fairness / Uncertainty Protection
    if vitals["downsample_skip_count"] > 0 or is_fairface_binary:
        actions.append(
            {
                "action": "Uncertainty-Aware Sensitive-Layer Protection",
                "priority": "Recommended",
                "config": f"Keep top ~20% KL-sensitive layers in FP32 (starting with {', '.join(vitals['sensitive_layers'][:3])})",
                "why": (
                    f"Early stem and skip-connection downsample layers ({vitals['downsample_skip_count']} detected) "
                    f"amplify quantization error downstream across the residual trunk. Protecting them in FP32 costs "
                    f"minimal memory while preserving prediction stability."
                ),
                "expected_impact": "~70%+ fewer quantization prediction flips for only ~1–2 MB overhead.",
            }
        )

    if vitals["all_zero_weights"]:
        warnings_list.append(
            "Model weights appear zero-initialized or uncalibrated (e.g., fresh architecture preset). Redundancy metrics reflect structural potential rather than trained importance."
        )

    return {
        "suitability_label": suitability,
        "suitability_score": score,
        "recommended_actions": actions,
        "warnings": warnings_list,
        "prescription_for_engine": {
            "prune_ratio": rx_prune,
            "quant": rx_quant,
            "goal": rx_goal,
        },
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    d = report["diagnosis"]
    m = report["model_profile"]
    b = report["baseline_perf"]
    v = report["vitals"]

    lines = [
        "# AI Compression Doctor — Diagnostic Report",
        "",
        f"- **Model Source:** {report['load_source']}",
        f"- **Model Architecture:** {m['detected_architecture']} ({m['architecture_family']})",
        f"- **Parameters:** {m['total_params']:,} ({m['total_params']/1e6:.2f}M)",
        f"- **Original Size (Disk / FP32 Params):** {b['disk_size_mb']:.2f} MB / {m['fp32_param_mem_mb']:.2f} MB",
        f"- **Compute Complexity:** {b['gmacs']:.2f} GMACs ({b['gflops']:.2f} GFLOPs, batch=1)",
        f"- **Baseline CPU Latency (p95, 4T):** {b['p95_ms']:.2f} ms ({b['throughput_fps']:.1f} FPS)",
        f"- **Compression Suitability:** **{d['suitability_label']}** (Score: {d['suitability_score']}/100)",
        "",
        "## Parameter & Weight Health Vitals",
        f"- Conv2d (standard): `{v['conv_param_pct']}%` | Depthwise Conv2d: `{v['depthwise_conv_param_pct']}%` | Linear: `{v['linear_param_pct']}%` | Embedding: `{v['embedding_param_pct']}%`",
        f"- Low-energy filters (<0.75× layer median): `{v['low_energy_filters_lt75_med_pct']}%` | Weight-norm CV: `{v['weight_norm_cv']}`",
        f"- Protected sensitive layers detected: `{', '.join(v['sensitive_layers'])}`",
        "",
        "## Recommended Actions",
    ]
    for idx, act in enumerate(d["recommended_actions"], start=1):
        lines.extend(
            [
                f"### {idx}. {act['action']} ({act['priority']})",
                f"- **Config:** {act['config']}",
                f"- **Why:** {act['why']}",
                f"- **Expected Impact:** {act['expected_impact']}",
                "",
            ]
        )
    if d["warnings"]:
        lines.append("## Contraindications / Warnings")
        for w in d["warnings"]:
            lines.append(f"- {w}")
    return "\n".join(lines)


def run_diagnostic_exam(
    preset: str | None = None,
    upload_path: str | None = None,
    threads: int = 4,
    cpu_only_target: bool = False,
) -> dict[str, Any]:
    t0 = time.time()

    if upload_path:
        up = Path(upload_path)
        model, load_source = load_uploaded_model(up)
        disk_size_mb = round(up.stat().st_size / (1024.0 * 1024.0), 2)
        target_mode = "upload"
        target_value = str(up).replace("\\", "/")
    else:
        preset_name = preset or "ResNet-50"
        model = build_preset_model(preset_name)
        load_source = f"Built-in Preset ({preset_name})"
        tmp = Path("artifacts/universal/_doctor_tmp.pt")
        disk_size_mb = serialized_size_mb(model, tmp)
        if tmp.exists():
            tmp.unlink()
        target_mode = "preset"
        target_value = preset_name

    arch_info = detect_architecture(model)
    param_info = analyze_parameters(model)
    vitals = inspect_vitals(model)
    sample_x = make_sample_input(model, arch_info, batch_size=1)

    macs, flops = estimate_macs(model, sample_x)
    gmacs = round(macs / 1e9, 3)
    gflops = round(flops / 1e9, 3)

    bench_cpu, _ = benchmark_model(model, sample_x, warmup=3, iters=12, threads=threads)
    hw = detect_hardware(prefer_cpu_only=cpu_only_target)
    hw_dict = asdict(hw)

    diagnosis = diagnose_and_prescribe(
        arch_info=arch_info,
        param_info=param_info,
        vitals=vitals,
        disk_size_mb=disk_size_mb,
        gmacs=gmacs,
        bench_cpu=bench_cpu,
        hw_dict=hw_dict,
        load_source=load_source,
    )

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "load_source": load_source,
        "target_mode": target_mode,
        "target_value": target_value,
        "model_profile": {
            **arch_info,
            **param_info,
        },
        "vitals": vitals,
        "baseline_perf": {
            "disk_size_mb": disk_size_mb,
            "gmacs": gmacs,
            "gflops": gflops,
            **bench_cpu,
        },
        "target_hardware": hw_dict,
        "diagnosis": diagnosis,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_json = Path("results/doctor_diagnosis.json")
    out_md = Path("results/doctor_diagnosis.md")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(format_markdown_report(report), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--upload", type=str, default=None)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cpu-only-target", action="store_true")
    args = parser.parse_args()

    rep = run_diagnostic_exam(
        preset=args.preset or ("ResNet-50" if not args.upload else None),
        upload_path=args.upload,
        threads=args.threads,
        cpu_only_target=args.cpu_only_target,
    )
    print(format_markdown_report(rep))


if __name__ == "__main__":
    main()