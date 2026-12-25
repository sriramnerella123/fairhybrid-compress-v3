from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)


class TensorCalibrationReader(CalibrationDataReader):
    def __init__(self, input_name: str, images: np.ndarray):
        self.data = [{input_name: images[i : i + 1].astype(np.float32)} for i in range(len(images))]
        self._iter = iter(self.data)

    def get_next(self):
        return next(self._iter, None)


def collect_calibration_images(
    hf_ds_dict,
    meta_df,
    quant_cal_idx: np.ndarray,
    transform,
    per_group: int = 32,
    balanced: bool = True,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sub = meta_df.iloc[quant_cal_idx]

    chosen_positions = []
    if balanced:
        for grp in range(7):
            pos = np.where(sub["race"].to_numpy() == grp)[0]
            k = min(per_group, len(pos))
            chosen_positions.append(rng.choice(pos, size=k, replace=False))
        chosen = np.concatenate(chosen_positions)
    else:
        total = min(per_group * 7, len(sub))
        chosen = rng.choice(np.arange(len(sub)), size=total, replace=False)

    imgs = []
    for p in chosen:
        row = sub.iloc[int(p)]
        img = hf_ds_dict[row["hf_split"]][int(row["hf_idx"])]["image"].convert("RGB")
        imgs.append(transform(img).numpy())
    return np.stack(imgs, axis=0)


def quantize_onnx_static_qdq(
    fp32_onnx_path: str | Path,
    out_int8_onnx_path: str | Path,
    calib_images: np.ndarray,
    exclude_fc_head: bool = True,
) -> None:
    nodes_to_exclude = []
    if exclude_fc_head:
        import onnx

        m = onnx.load(str(fp32_onnx_path))
        # Exclude the last Gemm / MatMul node (ResNet-50 fc head)
        for node in reversed(m.graph.node):
            if node.op_type in ("Gemm", "MatMul"):
                nodes_to_exclude.append(node.name)
                break

    reader = TensorCalibrationReader("input", calib_images)
    quantize_static(
        model_input=str(fp32_onnx_path),
        model_output=str(out_int8_onnx_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=nodes_to_exclude,
    )