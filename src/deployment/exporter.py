from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd


DEPLOYMENT_TARGETS: dict[str, dict[str, Any]] = {
    "ONNX Runtime": {
        "key": "onnx",
        "extension": ".onnx",
        "best_for": "Cross-platform CPU/GPU serving (Windows, Linux, AMD, Intel AVX2/VNNI)",
        "pip_packages": ["onnxruntime", "numpy"],
    },
    "PyTorch": {
        "key": "pytorch",
        "extension": ".pt",
        "best_for": "Native Python/CUDA research & GPU Tensor Core (BF16/FP16) serving",
        "pip_packages": ["torch", "torchvision", "numpy"],
    },
    "TensorFlow Lite": {
        "key": "tflite",
        "extension": ".tflite",
        "best_for": "Android, iOS, Raspberry Pi & ultra-low-power mobile/MCU deployments",
        "pip_packages": ["ai-edge-litert", "numpy"],
    },
    "OpenVINO": {
        "key": "openvino",
        "extension": ".xml",
        "best_for": "Intel CPUs (Core / Xeon), Intel iGPUs & Intel NPU accelerators",
        "pip_packages": ["openvino", "numpy"],
    },
    "NVIDIA TensorRT": {
        "key": "tensorrt",
        "extension": ".engine",
        "best_for": "Maximum throughput & lowest latency on NVIDIA GPUs / Jetson Orin",
        "pip_packages": ["tensorrt", "pycuda", "numpy"],
    },
}

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "B7a — FairHybrid FP32 ONNX (Recommended CPU)": {
        "id": "B7a_FP32",
        "onnx_path": "artifacts/B7a_e2_s42_fp32.onnx",
        "pt_path": "artifacts/B7a_e2_s42_confirm.pt",
        "precision": "FP32",
        "params": 9_607_449,
        "input_shape": [1, 3, 224, 224],
        "modality": "image",
        "task": "FairFace binary attribute classification",
        "size_mb": 36.61,
        "test_acc": 0.8126,
        "test_wga": 0.7904,
        "test_eodd": 0.1410,
        "intel_p95_ms": 8.87,
        "gpu_b32_fps": 1037.0,
        "gpu_b32_mj": 73.00,
    },
    "B7a — FairHybrid Static QDQ INT8 ONNX (9.5 MB Edge)": {
        "id": "B7a_INT8",
        "onnx_path": "artifacts/B7a_e2_s42_int8.onnx",
        "pt_path": "artifacts/B7a_e2_s42_confirm.pt",
        "precision": "Static QDQ INT8",
        "params": 9_607_449,
        "input_shape": [1, 3, 224, 224],
        "modality": "image",
        "task": "FairFace binary attribute classification",
        "size_mb": 9.51,
        "test_acc": 0.8124,
        "test_wga": 0.7899,
        "test_eodd": 0.1449,
        "intel_p95_ms": 9.86,
        "gpu_b32_fps": None,
        "gpu_b32_mj": None,
    },
    "B7a-14G — Intersectional Race × Gender (PyTorch)": {
        "id": "B7a_14G",
        "onnx_path": "artifacts/B7a_intersectional_e2_s42.onnx",
        "pt_path": "artifacts/B7a_intersectional_e2_s42.pt",
        "precision": "FP32",
        "params": 9_607_449,
        "input_shape": [1, 3, 224, 224],
        "modality": "image",
        "task": "FairFace binary attribute classification (14-group fair)",
        "size_mb": 36.65,
        "test_acc": 0.8136,
        "test_wga": 0.7859,
        "test_eodd": 0.1715,
        "intel_p95_ms": 8.87,
        "gpu_b32_fps": 1037.0,
        "gpu_b32_mj": 73.00,
    },
    "B1 — Conventional Pruned (Baseline Comparison)": {
        "id": "B1",
        "onnx_path": "artifacts/B1_e2_s42_fp32.onnx",
        "pt_path": "artifacts/B1_e2_s42_confirm.pt",
        "precision": "FP32",
        "params": 9_607_449,
        "input_shape": [1, 3, 224, 224],
        "modality": "image",
        "task": "FairFace binary attribute classification",
        "size_mb": 36.65,
        "test_acc": 0.8118,
        "test_wga": 0.7853,
        "test_eodd": 0.1658,
        "intel_p95_ms": 7.96,
        "gpu_b32_fps": 1054.0,
        "gpu_b32_mj": 75.26,
    },
}


def detect_available_runtimes() -> dict[str, bool]:
    """Probes which export/inference runtimes are installed on the current host."""
    return {
        "ONNX Runtime": importlib.util.find_spec("onnxruntime") is not None,
        "PyTorch": importlib.util.find_spec("torch") is not None,
        "TensorFlow Lite": (
            importlib.util.find_spec("onnx2tf") is not None
            or importlib.util.find_spec("tensorflow") is not None
            or importlib.util.find_spec("ai_edge_torch") is not None
        ),
        "OpenVINO": importlib.util.find_spec("openvino") is not None,
        "NVIDIA TensorRT": (
            importlib.util.find_spec("tensorrt") is not None
            or shutil.which("trtexec") is not None
        ),
    }


def load_catalog_with_universal(results_dir: Path = Path("results")) -> dict[str, dict[str, Any]]:
    """Appends the latest Universal Compression Engine output if present."""
    catalog = dict(MODEL_CATALOG)
    urep = results_dir / "universal_report.json"
    if urep.exists():
        try:
            rep = json.loads(urep.read_text(encoding="utf-8"))
            s1 = rep["stage_1_architecture"]
            s6 = rep["stage_6_compressed_perf"]
            art = rep["stage_7_artifact_path"]
            modality = s1["modality"]
            shape = [1, 64] if modality == "text" else ([1, 3, 224, 224] if modality == "image" else [1, 64])
            label = f"Latest Universal Export: {rep['model_tag']} ({s6['disk_size_mb']} MB)"
            catalog[label] = {
                "id": f"universal_{rep['model_tag']}",
                "onnx_path": str(Path(art).with_suffix(".onnx")).replace("\\", "/"),
                "pt_path": str(art).replace("\\", "/"),
                "precision": rep["stage_5_compression_details"]["applied_quantization"],
                "params": int(s6["remaining_params"]),
                "input_shape": shape,
                "modality": modality,
                "task": s1["detected_architecture"],
                "size_mb": float(s6["disk_size_mb"]),
                "test_acc": None,
                "test_wga": None,
                "test_eodd": None,
                "intel_p95_ms": float(s6["p95_ms"]),
                "gpu_b32_fps": None,
                "gpu_b32_mj": None,
                "cosine_similarity": float(s6["cosine_similarity"]),
                "top1_agreement_pct": float(s6["top1_agreement_pct"]),
            }
        except Exception:
            pass
    return catalog


def _inference_script(target_name: str, model_filename: str, input_shape: list[int], modality: str) -> tuple[str, str]:
    sample_expr = (
        f"np.random.randint(0, 1000, size={input_shape}, dtype=np.int64)"
        if modality == "text"
        else f"np.random.randn(*{input_shape}).astype(np.float32)"
    )

    if target_name == "ONNX Runtime":
        return "infer_onnx.py", f'''import time
import numpy as np
import onnxruntime as ort

sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 4
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

session = ort.InferenceSession("{model_filename}", sess_options=sess_opts, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
x = {sample_expr}

for _ in range(10):
    _ = session.run(None, {{input_name: x}})

times = []
for _ in range(50):
    t0 = time.perf_counter()
    out = session.run(None, {{input_name: x}})
    times.append((time.perf_counter() - t0) * 1000.0)

print("Output shape:", out[0].shape)
print(f"p50={{np.percentile(times, 50):.2f}} ms | p95={{np.percentile(times, 95):.2f}} ms")
'''

    if target_name == "PyTorch":
        torch_expr = (
            f"torch.randint(0, 1000, {tuple(input_shape)}, dtype=torch.long, device=device)"
            if modality == "text"
            else f"torch.randn({tuple(input_shape)}, device=device)"
        )
        return "infer_pytorch.py", f'''import time
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

model = torch.load("{model_filename}", map_location=device, weights_only=False).eval()
x = {torch_expr}

with torch.no_grad():
    for _ in range(10):
        _ = model(x)
    times = []
    for _ in range(30):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)

out_t = out[0] if isinstance(out, (tuple, list)) else out
print("Device:", device, "| Output shape:", tuple(out_t.shape))
print(f"p50={{sorted(times)[len(times)//2]:.2f}} ms | p95={{sorted(times)[int(len(times)*0.95)]:.2f}} ms")
'''

    if target_name == "OpenVINO":
        stem = Path(model_filename).stem
        return "infer_openvino.py", f'''import time
import numpy as np
import openvino as ov

core = ov.Core()
compiled = core.compile_model("{stem}.xml", device_name="CPU")
output_layer = compiled.output(0)
x = {sample_expr}

for _ in range(10):
    _ = compiled([x])[output_layer]

times = []
for _ in range(50):
    t0 = time.perf_counter()
    out = compiled([x])[output_layer]
    times.append((time.perf_counter() - t0) * 1000.0)

print("Output shape:", out.shape)
print(f"OpenVINO CPU p50={{np.percentile(times, 50):.2f}} ms | p95={{np.percentile(times, 95):.2f}} ms")
'''

    if target_name == "TensorFlow Lite":
        stem = Path(model_filename).stem
        return "infer_tflite.py", f'''import time
import numpy as np
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

interp = Interpreter(model_path="{stem}.tflite", num_threads=4)
interp.allocate_tensors()
in_det = interp.get_input_details()[0]
out_det = interp.get_output_details()[0]

x = {sample_expr}
if list(in_det["shape"]) != list(x.shape) and len(x.shape) == 4:
    x = np.transpose(x, (0, 2, 3, 1))
x = x.astype(in_det["dtype"])

for _ in range(10):
    interp.set_tensor(in_det["index"], x)
    interp.invoke()

times = []
for _ in range(50):
    t0 = time.perf_counter()
    interp.set_tensor(in_det["index"], x)
    interp.invoke()
    out = interp.get_tensor(out_det["index"])
    times.append((time.perf_counter() - t0) * 1000.0)

print("Output shape:", out.shape)
print(f"TFLite p50={{np.percentile(times, 50):.2f}} ms | p95={{np.percentile(times, 95):.2f}} ms")
'''

    stem = Path(model_filename).stem
    return "infer_tensorrt.py", f'''import time
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

logger = trt.Logger(trt.Logger.WARNING)
with open("{stem}.engine", "rb") as f, trt.Runtime(logger) as runtime:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()
x = {sample_expr}
d_input = cuda.mem_alloc(x.nbytes)
out_shape = tuple(engine.get_tensor_shape(engine.get_tensor_name(1)))
out_host = np.empty(out_shape, dtype=np.float32)
d_output = cuda.mem_alloc(out_host.nbytes)
stream = cuda.Stream()

cuda.memcpy_htod_async(d_input, x, stream)
context.set_tensor_address(engine.get_tensor_name(0), int(d_input))
context.set_tensor_address(engine.get_tensor_name(1), int(d_output))

for _ in range(10):
    context.execute_async_v3(stream_handle=stream.handle)
stream.synchronize()

times = []
for _ in range(50):
    t0 = time.perf_counter()
    cuda.memcpy_htod_async(d_input, x, stream)
    context.execute_async_v3(stream_handle=stream.handle)
    cuda.memcpy_dtoh_async(out_host, d_output, stream)
    stream.synchronize()
    times.append((time.perf_counter() - t0) * 1000.0)

print("Output shape:", out_host.shape)
print(f"TensorRT p50={{np.percentile(times, 50):.2f}} ms | p95={{np.percentile(times, 95):.2f}} ms")
'''


def _conversion_script(target_name: str, src_name: str, precision: str, input_shape: list[int]) -> tuple[str, str] | None:
    stem = Path(src_name).stem
    if target_name == "OpenVINO":
        return "convert_to_openvino.py", f'''import openvino as ov

model = ov.convert_model("{src_name}")
ov.save_model(model, "{stem}.xml", compress_to_fp16={"True" if "FP16" in precision else "False"})
print("Exported OpenVINO IR: {stem}.xml + {stem}.bin")
'''
    if target_name == "TensorFlow Lite":
        return "convert_to_tflite.sh", f'''#!/usr/bin/env bash
set -euo pipefail
onnx2tf -i "{src_name}" -o tflite_out {"-oiqt" if "INT8" in precision else ""}
echo "TFLite artifact written under ./tflite_out/"
'''
    if target_name == "NVIDIA TensorRT":
        fp_flag = "--fp16" if "INT8" not in precision else "--int8 --fp16"
        shape_str = "x".join(str(d) for d in input_shape)
        return "build_tensorrt_engine.sh", f'''#!/usr/bin/env bash
set -euo pipefail
trtexec --onnx="{src_name}" --saveEngine="{stem}.engine" {fp_flag} --shapes=input:{shape_str} --warmUp=500 --iterations=200
echo "Built TensorRT engine: {stem}.engine"
'''
    return None


def _build_benchmark_report(meta: dict[str, Any], target_name: str, bundle_status: str, results_dir: Path) -> tuple[dict[str, Any], str]:
    energy_csv = results_dir / "energy_audit_e2.csv"
    cert_csv = results_dir / "fairness_cert_summary_e2.csv"
    cert_info = None
    if cert_csv.exists():
        cdf = pd.read_csv(cert_csv)
        key = "B7a" if "B7a" in meta["id"] and "14G" not in meta["id"] else ("B1" if meta["id"] == "B1" else "")
        if key:
            hit = cdf[cdf["model"].str.contains(key, na=False)]
            if len(hit) > 0:
                r = hit.iloc[0]
                cert_info = {
                    "acc": float(r["acc"]),
                    "wga": float(r["wga"]),
                    "eodd": float(r["eodd"]),
                    "eodd_ci95": [float(r["eodd_ci_lo"]), float(r["eodd_ci_hi"])],
                }

    energy_info = None
    if energy_csv.exists() and "B7a" in meta["id"]:
        edf = pd.read_csv(energy_csv)
        hit = edf[(edf["device"].str.contains("RTX 5050", na=False)) & (edf["variant"].str.contains("B7a", na=False))]
        if len(hit) > 0:
            energy_info = hit[["variant", "avg_power_w", "energy_mj_per_img", "fps_per_watt", "power_source"]].to_dict(orient="records")

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_id": meta["id"],
        "task": meta["task"],
        "target_runtime": target_name,
        "bundle_status": bundle_status,
        "precision": meta["precision"],
        "parameters": meta["params"],
        "disk_size_mb": meta["size_mb"],
        "measured_intel_cpu_p95_ms": meta.get("intel_p95_ms"),
        "measured_rtx5050_b32_fps": meta.get("gpu_b32_fps"),
        "measured_rtx5050_b32_mj_per_img": meta.get("gpu_b32_mj"),
        "test_acc": meta.get("test_acc"),
        "test_wga": meta.get("test_wga"),
        "test_eodd": meta.get("test_eodd"),
        "bootstrap_cert_95ci": cert_info,
        "gpu_energy_profile": energy_info,
    }
    md = [
        f"# Benchmark & Audit Report — {meta['id']} ({target_name})",
        "",
        f"- **Generated:** {report['generated_at']}",
        f"- **Bundle Status:** {bundle_status}",
        f"- **Task:** {meta['task']}",
        f"- **Precision:** {meta['precision']}",
        f"- **Parameters:** {meta['params']:,}",
        f"- **Disk Footprint:** {meta['size_mb']} MB",
        f"- **Intel CPU p95 Latency (4T):** {meta.get('intel_p95_ms')} ms",
    ]
    if meta.get("test_acc") is not None:
        md.extend(
            [
                f"- **Untouched Test Accuracy (n=19,540):** {meta['test_acc']:.4f}",
                f"- **Untouched Test WGA:** {meta['test_wga']:.4f}",
                f"- **Untouched Test EOdd:** {meta['test_eodd']:.4f}",
            ]
        )
    if cert_info:
        md.append(f"- **95% Bootstrap EOdd CI (B=1,000):** [{cert_info['eodd_ci95'][0]:.4f}, {cert_info['eodd_ci95'][1]:.4f}]")
    if meta.get("cosine_similarity") is not None:
        md.append(f"- **Output Cosine Similarity:** {meta['cosine_similarity']:.4f} | Top-1 Agreement: {meta['top1_agreement_pct']:.1f}%")
    md.append("")
    return report, "\n".join(md)


def build_deployment_bundle(
    model_label: str,
    target_name: str,
    results_dir: Path = Path("results"),
    out_dir: Path = Path("artifacts/deployments"),
    try_live_convert: bool = True,
) -> dict[str, Any]:
    catalog = load_catalog_with_universal(results_dir)
    if model_label not in catalog:
        raise ValueError(f"Unknown model label: {model_label}")
    meta = catalog[model_label]
    tinfo = DEPLOYMENT_TARGETS[target_name]
    avail = detect_available_runtimes()

    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"deploy_{meta['id']}_{tinfo['key']}.zip"

    onnx_p = Path(meta["onnx_path"])
    pt_p = Path(meta["pt_path"])
    src_model_path: Path | None = (
        (pt_p if pt_p.exists() else (onnx_p if onnx_p.exists() else None))
        if target_name == "PyTorch"
        else (onnx_p if onnx_p.exists() else (pt_p if pt_p.exists() else None))
    )

    converted_files: list[tuple[str, bytes]] = []
    bundle_status = "Ready-to-Convert Package"

    if try_live_convert and target_name == "OpenVINO" and avail["OpenVINO"] and src_model_path is not None and src_model_path.suffix == ".onnx":
        try:
            import openvino as ov

            tmp_ov = out_dir / f"_ov_{meta['id']}"
            tmp_ov.mkdir(parents=True, exist_ok=True)
            ov_model = ov.convert_model(str(src_model_path))
            xml_out = tmp_ov / f"{meta['id']}.xml"
            bin_out = tmp_ov / f"{meta['id']}.bin"
            ov.save_model(ov_model, str(xml_out), compress_to_fp16=("FP16" in meta["precision"]))
            if xml_out.exists() and bin_out.exists():
                converted_files = [(xml_out.name, xml_out.read_bytes()), (bin_out.name, bin_out.read_bytes())]
                bundle_status = "Compiled OpenVINO IR (.xml + .bin)"
        except Exception:
            bundle_status = "Ready-to-Convert Package (OpenVINO source + script)"
    elif target_name == "ONNX Runtime" and src_model_path is not None and src_model_path.suffix == ".onnx":
        bundle_status = "Native Ready Artifact (.onnx)"
    elif target_name == "PyTorch" and src_model_path is not None and src_model_path.suffix == ".pt":
        bundle_status = "Native Ready Artifact (.pt)"
    elif src_model_path is not None:
        bundle_status = f"Ready-to-Convert Package (bundles {src_model_path.name} + {target_name} build script)"
    else:
        bundle_status = f"Manifest & Scripts Package (missing local artifact for {meta['id']})"

    model_filename = converted_files[0][0] if converted_files else (src_model_path.name if src_model_path is not None else f"{meta['id']}{tinfo['extension']}")

    config_payload = {
        "model_id": meta["id"],
        "target_runtime": target_name,
        "runtime_extension": tinfo["extension"],
        "model_file_in_bundle": model_filename,
        "bundle_status": bundle_status,
        "precision": meta["precision"],
        "input_shape": meta["input_shape"],
        "modality": meta["modality"],
        "normalization": (
            {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
            if meta["modality"] == "image"
            else {"tokenizer": "standard wordpiece / vocab ids"}
        ),
        "recommended_threads": 4,
        "decision_threshold": 0.5 if "FairFace" in meta["task"] else None,
        "best_for": tinfo["best_for"],
    }

    bench_json, bench_md = _build_benchmark_report(meta, target_name, bundle_status, results_dir)
    infer_name, infer_code = _inference_script(target_name, model_filename, meta["input_shape"], meta["modality"])
    conv_spec = _conversion_script(target_name, model_filename, meta["precision"], meta["input_shape"])
    reqs = "\n".join(tinfo["pip_packages"]) + "\n"

    readme_lines = [
        f"# One-Click Deployment Package — {meta['id']} → {target_name}",
        "",
        f"**Status:** {bundle_status}",
        f"**Best For:** {tinfo['best_for']}",
        "",
        "## Included Files",
        f"- `{model_filename}` — compressed model artifact" + (" (plus `.bin` weights)" if converted_files else ""),
        "- `deploy_config.json` — input shape, normalization, threshold, precision",
        "- `benchmark_report.json` & `benchmark_report.md` — latency, size, fairness/quality report",
        f"- `{infer_name}` — ready-to-run inference & latency sanity script",
        f"- `requirements_{tinfo['key']}.txt` — Python runtime dependencies",
    ]
    if conv_spec is not None and not converted_files:
        readme_lines.append(f"- `{conv_spec[0]}` — automated build/conversion script for target hardware")

    readme_lines.extend(["", "## Quick Start", "```bash", f"pip install -r requirements_{tinfo['key']}.txt"])
    if conv_spec is not None and not converted_files:
        readme_lines.append(f"{'bash' if conv_spec[0].endswith('.sh') else 'python'} {conv_spec[0]}")
    if target_name == "ONNX Runtime" and src_model_path is not None and src_model_path.suffix == ".pt":
        readme_lines.append(f"# Export .pt -> .onnx first: python src/deployment/pt_to_onnx.py --pt-path {src_model_path.name} --onnx-path {Path(src_model_path.name).stem}.onnx --input-shape {','.join(map(str, meta['input_shape']))} --modality {meta['modality']}")
    readme_lines.extend(
        [
            f"python {infer_name}",
            "```",
            "",
            "## Notes",
            "- If a target compiler (`trtexec`, `onnx2tf`, or OpenVINO IR) is absent on the build host, this packager ships the validated source artifact plus the exact conversion script rather than fabricating fake compiled binaries.",
            "",
        ]
    )
    readme_md = "\n".join(readme_lines)

    included_files: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if converted_files:
            for cname, cbytes in converted_files:
                zf.writestr(cname, cbytes)
                included_files.append(cname)
        elif src_model_path is not None and src_model_path.exists():
            zf.write(src_model_path, arcname=src_model_path.name)
            included_files.append(src_model_path.name)

        for fname, content in [
            ("deploy_config.json", json.dumps(config_payload, indent=2)),
            ("benchmark_report.json", json.dumps(bench_json, indent=2)),
            ("benchmark_report.md", bench_md),
            (infer_name, infer_code),
            (f"requirements_{tinfo['key']}.txt", reqs),
            ("README_DEPLOY.md", readme_md),
        ]:
            zf.writestr(fname, content)
            included_files.append(fname)

        if conv_spec is not None and not converted_files:
            zf.writestr(conv_spec[0], conv_spec[1])
            included_files.append(conv_spec[0])

    return {
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024.0 * 1024.0), 2),
        "target_runtime": target_name,
        "bundle_status": bundle_status,
        "included_files": included_files,
        "config": config_payload,
        "benchmark_report": bench_json,
        "readme_md": readme_md,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--model", type=str, default="B7a — FairHybrid FP32 ONNX (Recommended CPU)")
    parser.add_argument("--target", type=str, default="ONNX Runtime")
    args = parser.parse_args()

    if args.list:
        print("Available runtimes on this host:", json.dumps(detect_available_runtimes(), indent=2))
        print("Available models:", list(load_catalog_with_universal().keys()))
        return

    res = build_deployment_bundle(args.model, args.target)
    print(f"Created {res['zip_path']} ({res['zip_size_mb']} MB) — {res['bundle_status']}")
    print("Files:", res["included_files"])


if __name__ == "__main__":
    main()