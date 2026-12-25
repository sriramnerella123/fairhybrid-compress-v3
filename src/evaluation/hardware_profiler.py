from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def _make_session(onnx_path: str | Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def benchmark_onnx_cpu(
    onnx_path: str | Path,
    threads_list: tuple[int, ...] = (1, 4),
    warmup: int = 30,
    runs: int = 200,
) -> dict:
    p = Path(onnx_path)
    out = {"size_mb": round(p.stat().st_size / (1024 ** 2), 2), "threads": {}}
    proc = psutil.Process(os.getpid())
    x = np.random.randn(1, 3, 224, 224).astype(np.float32)

    for th in threads_list:
        sess = _make_session(p, threads=th)
        inp_name = sess.get_inputs()[0].name
        for _ in range(warmup):
            sess.run(None, {inp_name: x})

        times = np.empty(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {inp_name: x})
            times[i] = (time.perf_counter() - t0) * 1000.0

        out["threads"][f"t{th}"] = {
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2),
            "mean_ms": round(float(times.mean()), 2),
        }

    out["peak_rss_mb"] = round(proc.memory_info().rss / (1024 ** 2), 2)
    return out


def run_onnx_inference(onnx_path: str | Path, loader, threads: int = 4):
    sess = _make_session(onnx_path, threads=threads)
    inp_name = sess.get_inputs()[0].name
    logits_all, y_all, g_all = [], [], []
    for batch in loader:
        x, y, g = batch[0], batch[1], batch[2]
        x_np = x.numpy().astype(np.float32)
        outs = []
        # Static batch-1 graph compatibility
        for i in range(x_np.shape[0]):
            out = sess.run(None, {inp_name: x_np[i : i + 1]})[0]
            outs.append(float(out.reshape(-1)[0]))
        logits_all.append(np.array(outs, dtype=np.float32))
        y_all.append(y.numpy().astype(int))
        g_all.append(g.numpy().astype(int))
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)