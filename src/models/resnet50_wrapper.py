from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


def build_resnet50_binary(pretrained: bool = True) -> nn.Module:
    weights = torchvision.models.ResNet50_Weights.DEFAULT if pretrained else None
    model = torchvision.models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model


def export_fp32_onnx(model: nn.Module, out_path: str, opset: int = 17) -> None:
    import inspect

    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    kwargs = dict(opset_version=opset, input_names=["input"], output_names=["logits"])
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, dummy, str(out_path), **kwargs)