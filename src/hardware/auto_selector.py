from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_name: str
    logical_cores: int
    has_avx2: bool
    has_avx512_vnni: bool
    has_arm_dotprod: bool
    gpu_name: str | None
    gpu_vram_mb: int | None
    device_tier: str  # "gpu_tensor", "cpu_vnni", "cpu_avx2", "edge_arm", "cpu_generic"


@dataclass
class CompressionRecommendation:
    target_device: str
    recommended_variant: str
    prune_ratio: float
    precision: str
    artifact_file: str
    runtime_provider: str
    optimal_threads: int
    expected_p95_ms: str
    expected_size_mb: str
    expected_flip_rate: str
    rationale: str
    cli_command: str


def _get_windows_cpu_name() -> str:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(name).strip()
    except Exception:
        return platform.processor() or "Unknown x86_64 CPU"


def _detect_cpu_flags() -> tuple[str, bool, bool, bool]:
    """Returns (cpu_name, has_avx2, has_avx512_vnni, has_arm_dotprod)."""
    sys_name = platform.system()
    arch = platform.machine().lower()

    if sys_name == "Windows":
        cpu_name = _get_windows_cpu_name()
        try:
            k32 = ctypes.windll.kernel32
            # Windows IsProcessorFeaturePresent flags: 40 = AVX2, 41 = AVX512F
            has_avx2 = bool(k32.IsProcessorFeaturePresent(40))
            has_avx512 = bool(k32.IsProcessorFeaturePresent(41))
        except Exception:
            has_avx2, has_avx512 = ("intel" in cpu_name.lower() or "amd" in cpu_name.lower()), False
        return cpu_name, has_avx2, has_avx512, ("arm" in arch or "aarch64" in arch)

    # Linux / WSL
    cpu_name = platform.processor() or "Unknown CPU"
    flags = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        text = cpuinfo.read_text(errors="ignore")
        for line in text.splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_name = line.split(":", 1)[1].strip()
            if line.lower().startswith("flags") or line.lower().startswith("features"):
                flags = line.split(":", 1)[1].lower()
                break
    flag_set = set(flags.split())
    has_avx2 = "avx2" in flag_set
    has_avx512_vnni = "avx512_vnni" in flag_set
    has_arm_dotprod = "asimddp" in flag_set or "dotprod" in flag_set
    return cpu_name, has_avx2, has_avx512_vnni, has_arm_dotprod


def _detect_nvidia_gpu() -> tuple[str | None, int | None]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            name, vram = [p.strip() for p in first_line.split(",", 1)]
            return name, int(float(vram))
    except Exception:
        pass
    return None, None


def detect_hardware(prefer_cpu_only: bool = False) -> HardwareProfile:
    """Auto-detects host CPU ISA features and NVIDIA GPU without requiring PyTorch."""
    cpu_name, has_avx2, has_avx512_vnni, has_arm_dotprod = _detect_cpu_flags()
    gpu_name, gpu_vram = (None, None) if prefer_cpu_only else _detect_nvidia_gpu()
    cores = os.cpu_count() or 4
    arch = platform.machine().lower()

    if gpu_name and not prefer_cpu_only:
        tier = "gpu_tensor"
    elif has_avx512_vnni:
        tier = "cpu_vnni"
    elif has_arm_dotprod or "arm" in arch or "aarch64" in arch:
        tier = "edge_arm"
    elif has_avx2:
        tier = "cpu_avx2"
    else:
        tier = "cpu_generic"

    return HardwareProfile(
        os_name=platform.system(),
        arch=arch,
        cpu_name=cpu_name,
        logical_cores=cores,
        has_avx2=has_avx2,
        has_avx512_vnni=has_avx512_vnni,
        has_arm_dotprod=has_arm_dotprod,
        gpu_name=gpu_name,
        gpu_vram_mb=gpu_vram,
        device_tier=tier,
    )


def preset_profile(preset_name: str) -> HardwareProfile:
    """Simulated hardware targets for live demo comparison."""
    presets = {
        "Laptop CPU (AVX2, no VNNI — i7-13700HX)": HardwareProfile(
            "Windows", "x86_64", "Intel Core i7-13700HX (CPU-only deployment)", 24,
            True, False, False, None, None, "cpu_avx2",
        ),
        "Server CPU (AVX-512 VNNI — Intel Xeon)": HardwareProfile(
            "Linux", "x86_64", "Intel Xeon Scalable (AVX-512 VNNI)", 32,
            True, True, False, None, None, "cpu_vnni",
        ),
        "NVIDIA GPU (Tensor Cores — RTX / T4)": HardwareProfile(
            "Linux", "x86_64", "Host x86_64 CPU", 16,
            True, False, False, "NVIDIA GeForce RTX 5050 / Tensor Core GPU", 8192, "gpu_tensor",
        ),
        "Edge ARM Device (Raspberry Pi / Mobile)": HardwareProfile(
            "Linux", "aarch64", "ARM Cortex-A76 (NEON DotProd)", 4,
            False, False, True, None, None, "edge_arm",
        ),
    }
    return presets[preset_name]


def recommend_compression(
    hw: HardwareProfile,
    priority: str = "balanced",  # "balanced", "min_latency", "min_size", "strict_fairness"
    max_size_mb: float | None = None,
) -> CompressionRecommendation:
    """Selects optimal FairHybrid-Compress v3 pruning + quantization recipe for target hardware."""
    threads = max(1, min(4, hw.logical_cores // 2))

    # Hard storage constraint or explicit min_size always picks B7a INT8
    if priority == "min_size" or (max_size_mb is not None and max_size_mb < 20.0):
        return CompressionRecommendation(
            target_device=hw.gpu_name or hw.cpu_name,
            recommended_variant="B7a (35% CVaR-Taylor Pruned + Static QDQ INT8)",
            prune_ratio=0.35,
            precision="Static QDQ INT8 (per-channel)",
            artifact_file="artifacts/B7a_e2_s42_int8.onnx",
            runtime_provider="CPUExecutionProvider",
            optimal_threads=threads,
            expected_p95_ms="~12–15 ms (non-VNNI) / ~5–7 ms (VNNI/ARM)",
            expected_size_mb="9.51 MB (4x smaller than pruned FP32)",
            expected_flip_rate="5.0% (lowest among all variants)",
            rationale=(
                "Storage-constrained target detected. Combines 35% fairness-aware structured pruning "
                "with Static QDQ INT8 quantization to achieve a 9.51 MB footprint while keeping prediction "
                "flips at 5.0%."
            ),
            cli_command="python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a --quantize int8",
        )

    if hw.device_tier == "gpu_tensor":
        return CompressionRecommendation(
            target_device=f"{hw.gpu_name} ({hw.gpu_vram_mb} MB VRAM)",
            recommended_variant="B7a (35% CVaR-Taylor Pruned + BF16/FP16)",
            prune_ratio=0.35,
            precision="BF16 / FP16 Tensor Core AMP",
            artifact_file="artifacts/B7a_e2_s123_confirm.pt",
            runtime_provider="CUDAExecutionProvider / PyTorch AMP",
            optimal_threads=threads,
            expected_p95_ms="< 2.5 ms (batch-1 GPU)",
            expected_size_mb="36.61 MB (FP32) / ~18.5 MB (FP16)",
            expected_flip_rate="< 0.5% (no INT8 rounding drift)",
            rationale=(
                "NVIDIA Tensor-Core GPU detected. Structured 35% channel pruning reduces FLOPs and VRAM "
                "while BF16/FP16 AMP maximizes throughput without INT8 quantization flip noise."
            ),
            cli_command="python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a",
        )

    if hw.device_tier in ("cpu_vnni", "edge_arm"):
        isa_label = "AVX-512 VNNI" if hw.device_tier == "cpu_vnni" else "ARM NEON DotProd"
        return CompressionRecommendation(
            target_device=hw.cpu_name,
            recommended_variant="B7a (35% CVaR-Taylor Pruned + Static QDQ INT8)",
            prune_ratio=0.35,
            precision="Static QDQ INT8 (Hardware-Accelerated)",
            artifact_file="artifacts/B7a_e2_s42_int8.onnx",
            runtime_provider="CPUExecutionProvider (INT8 fast-path)",
            optimal_threads=threads,
            expected_p95_ms="~5.5–7.0 ms (estimated via INT8 vector ops)",
            expected_size_mb="9.51 MB",
            expected_flip_rate="5.0%",
            rationale=(
                f"{isa_label} hardware INT8 vector instructions detected. Combining 35% structured pruning "
                "with Static QDQ INT8 unlocks both real latency speedup and a 9.51 MB footprint."
            ),
            cli_command="python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a --quantize int8",
        )

    # Default: AVX2 without VNNI (e.g., Intel Core i7-13700HX CPU-only deployment)
    return CompressionRecommendation(
        target_device=hw.cpu_name,
        recommended_variant="B7a (35% CVaR-Taylor Pruned FP32)",
        prune_ratio=0.35,
        precision="FP32 (AVX2 SIMD)",
        artifact_file="artifacts/B7a_e2_s42_fp32.onnx",
        runtime_provider="CPUExecutionProvider (AVX2 FP32)",
        optimal_threads=threads,
        expected_p95_ms="8.87 ms (measured, t=4 — 2.0x speedup vs B0)",
        expected_size_mb="36.61 MB (59% fewer params than B0)",
        expected_flip_rate="0.0% (native FP32, zero quantization drift)",
        rationale=(
            "AVX2 CPU without AVX-512 VNNI detected. On non-VNNI x86 CPUs, INT8 QDQ emulates in software "
            "and adds latency overhead; physically pruned B7a FP32 delivers the fastest measured latency "
            "(8.87 ms p95) and best fairness (test EOdd = 0.1301) with zero quantization flips."
        ),
        cli_command="python experiments/run_3seed_confirm.py --scenario e2 --prune-ratio 0.35 --variants B7a",
    )


if __name__ == "__main__":
    hw = detect_hardware(prefer_cpu_only=False)
    rec = recommend_compression(hw)
    print("=== Auto-Detected Hardware ===")
    for k, v in asdict(hw).items():
        print(f"  {k}: {v}")
    print("\n=== Recommended Compression Config ===")
    for k, v in asdict(rec).items():
        print(f"  {k}: {v}")