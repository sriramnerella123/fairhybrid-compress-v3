import inspect
import json
import platform
import time
from pathlib import Path

import cpuinfo
import numpy as np
import onnx
import onnxruntime as ort
import psutil
import torch
import torchvision
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class RandomReader(CalibrationDataReader):
    def __init__(self, input_name: str, num_samples: int = 16):
        rng = np.random.default_rng(42)
        self.data = [
            {input_name: rng.standard_normal((1, 3, 224, 224)).astype(np.float32)}
            for _ in range(num_samples)
        ]
        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)


def get_cpu_info():
    info = cpuinfo.get_cpu_info()
    flags = [f.lower() for f in info.get("flags", [])]
    interesting = ["avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8", "asimddp"]
    return {
        "model_name": info.get("brand_raw", platform.processor() or "unknown"),
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "int8_simd_flags": {f: (f in flags) for f in interesting},
    }


def benchmark_onnx(onnx_path: Path, threads: int, warmup: int = 20, runs: int = 100):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {inp_name: x})

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return {
        "size_mb": round(onnx_path.stat().st_size / (1024 ** 2), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def main():
    out_dir = Path("results")
    art_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    art_dir.mkdir(exist_ok=True)

    fp32_path = art_dir / "_probe_resnet50_fp32.onnx"
    int8_path = art_dir / "_probe_resnet50_int8_s8s8.onnx"

    model = torchvision.models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 1)
    model.eval()
    dummy = torch.randn(1, 3, 224, 224)

    export_kwargs = dict(
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, dummy, str(fp32_path), **export_kwargs)

    int8_status = "ok"
    try:
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            calibration_data_reader=RandomReader("input", num_samples=16),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
        )
    except Exception as e:
        int8_status = f"failed: {type(e).__name__}: {e}"

    bench = {"fp32": {}, "int8_s8s8": {}}
    for th in (1, 4):
        bench["fp32"][f"t{th}"] = benchmark_onnx(fp32_path, threads=th)
        if int8_path.exists() and int8_status == "ok":
            bench["int8_s8s8"][f"t{th}"] = benchmark_onnx(int8_path, threads=th)

    report = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": get_cpu_info(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "ort_providers": ort.get_available_providers(),
        "int8_probe_status": int8_status,
        "resnet50_batch1_probe": bench,
    }

    out_file = out_dir / "hardware_env.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    for p in (fp32_path, int8_path):
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()