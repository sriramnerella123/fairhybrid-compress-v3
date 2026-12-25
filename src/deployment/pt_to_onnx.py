from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt-path", required=True)
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--input-shape", default="1,3,224,224")
    parser.add_argument("--modality", choices=["image", "text", "tabular"], default="image")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    pt_file = Path(args.pt_path)
    onnx_file = Path(args.onnx_path)
    onnx_file.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    model = torch.load(pt_file, map_location="cpu", weights_only=False).eval()
    shape = tuple(int(x.strip()) for x in args.input_shape.split(","))
    dummy = torch.randint(0, 1000, shape, dtype=torch.long) if args.modality == "text" else torch.randn(*shape, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_file),
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    print(f"Exported ONNX: {onnx_file} ({onnx_file.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()