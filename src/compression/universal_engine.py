from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import warnings
warnings.filterwarnings('ignore', category=DeprecationWarning)
import torch
if hasattr(torch.backends, 'mha'):
    torch.backends.mha.set_fastpath_enabled(False)
import torch.nn as nn
import torch.nn.utils.prune as prune


# ---------------------------------------------------------------------------
# Lightweight built-in architectures for offline zero-download demo presets
# ---------------------------------------------------------------------------
class _ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class MiniYOLODetector(nn.Module):
    """YOLO-style CSP/SPPF object detector backbone + detection head."""

    def __init__(self, num_classes: int = 80):
        super().__init__()
        self.stem = _ConvBNAct(3, 32, 3, 2)
        self.c2f_1 = nn.Sequential(_ConvBNAct(32, 64, 3, 2), _ConvBNAct(64, 64, 3, 1))
        self.c2f_2 = nn.Sequential(_ConvBNAct(64, 128, 3, 2), _ConvBNAct(128, 128, 3, 1))
        self.c2f_3 = nn.Sequential(_ConvBNAct(128, 256, 3, 2), _ConvBNAct(256, 256, 3, 1))
        self.sppf = nn.Sequential(_ConvBNAct(256, 256, 1, 1), nn.MaxPool2d(5, 1, 2), _ConvBNAct(256, 256, 1, 1))
        self.detect_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes + 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.c2f_1(x)
        x = self.c2f_2(x)
        x = self.c2f_3(x)
        x = self.sppf(x)
        return self.detect_head(x)


class MiniBertClassifier(nn.Module):
    """BERT-style Transformer encoder for sequence classification."""

    def __init__(self, vocab_size: int = 30522, d_model: int = 256, nhead: int = 4, num_layers: int = 4, num_classes: int = 2):
        super().__init__()
        self.bert_embeddings = nn.Embedding(vocab_size, d_model)
        self.pos_embeddings = nn.Parameter(torch.zeros(1, 128, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, batch_first=True, activation="gelu"
        )
        self.bert_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.pooler = nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh())
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        x = self.bert_embeddings(input_ids) + self.pos_embeddings[:, :seq_len, :]
        x = self.bert_encoder(x)
        cls_out = self.pooler(x[:, 0, :])
        return self.classifier(cls_out)


class CustomPyTorchMLPConv(nn.Module):
    """Example custom PyTorch hybrid model."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_preset_model(preset: str) -> nn.Module:
    """Instantiates any of the 8 supported architecture presets offline (no large downloads)."""
    import torchvision.models as tvm

    key = preset.lower().strip()
    if key == "resnet-50":
        return tvm.resnet50(weights=None)
    if key == "vgg-16":
        return tvm.vgg16(weights=None)
    if key == "mobilenet":
        return tvm.mobilenet_v3_large(weights=None)
    if key == "efficientnet":
        return tvm.efficientnet_b0(weights=None)
    if key == "yolo":
        return MiniYOLODetector(num_classes=80)
    if key == "bert":
        return MiniBertClassifier()
    if key in ("vision transformer", "vit"):
        return tvm.vit_b_16(weights=None)
    if key == "custom pytorch":
        return CustomPyTorchMLPConv(num_classes=10)
    raise ValueError(f"Unsupported preset: {preset}")


# ---------------------------------------------------------------------------
# Stage 1: Automatic Architecture Detection
# ---------------------------------------------------------------------------
def detect_architecture(model: nn.Module) -> dict[str, Any]:
    cls_name = model.__class__.__name__
    module_names = [n.lower() for n, _ in model.named_modules()]
    module_types = [m.__class__.__name__.lower() for _, m in model.named_modules()]
    joined_names = " ".join(module_names)
    joined_types = " ".join(module_types)

    has_conv = any(isinstance(m, nn.Conv2d) for m in model.modules())
    has_attn = any(
        isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer)) or "attention" in t
        for t, m in zip(module_types, model.modules())
    )
    has_emb = any(isinstance(m, nn.Embedding) for m in model.modules())

    if "bert" in cls_name.lower() or "bert" in joined_names or (has_emb and has_attn and not has_conv):
        arch, family, modality = "BERT / NLP Transformer", "Transformer (NLP)", "text"
    elif "visiontransformer" in cls_name.lower() or "vit" in cls_name.lower() or (has_attn and has_conv):
        arch, family, modality = "Vision Transformer (ViT)", "Transformer (Vision)", "image"
    elif "yolo" in cls_name.lower() or ("sppf" in joined_names or "c2f" in joined_names or "detect_head" in joined_names):
        arch, family, modality = "YOLO Object Detector", "CNN (Detector)", "image"
    elif "resnet" in cls_name.lower() or ("bottleneck" in joined_types and "layer4" in joined_names):
        arch, family, modality = "ResNet-50 / ResNet", "CNN (Residual)", "image"
    elif "vgg" in cls_name.lower() or ("features.28" in joined_names and "classifier.6" in joined_names):
        arch, family, modality = "VGG-16 / VGG", "CNN (Plain Deep)", "image"
    elif "mobilenet" in cls_name.lower() or "invertedresidual" in joined_types:
        arch, family, modality = "MobileNet", "CNN (Mobile / Depthwise)", "image"
    elif "efficientnet" in cls_name.lower() or "mbconv" in joined_types:
        arch, family, modality = "EfficientNet", "CNN (Compound Scaled)", "image"
    elif has_conv:
        arch, family, modality = f"Custom PyTorch CNN ({cls_name})", "Custom CNN", "image"
    elif has_attn:
        arch, family, modality = f"Custom Transformer ({cls_name})", "Custom Transformer", "text"
    else:
        arch, family, modality = f"Custom PyTorch Model ({cls_name})", "Custom MLP / Generic", "tabular"

    return {
        "detected_architecture": arch,
        "architecture_family": family,
        "modality": modality,
        "class_name": cls_name,
        "has_conv": has_conv,
        "has_attention": has_attn,
        "has_embedding": has_emb,
    }


def load_uploaded_model(file_path: Path) -> tuple[nn.Module, str]:
    """Loads full nn.Module checkpoints or reconstructs standard state_dict checkpoints."""
    obj = torch.load(file_path, map_location="cpu", weights_only=False)
    if isinstance(obj, nn.Module):
        return obj.eval(), "Full PyTorch nn.Module"

    if isinstance(obj, dict):
        sd = obj.get("state_dict", obj.get("model_state_dict", obj))
        if isinstance(sd, dict):
            keys = list(sd.keys())
            joined = " ".join(keys).lower()
            # Reconstruct ResNet-50 state_dict (including binary FairFace teacher_e2.pt)
            if "layer4.2.conv3.weight" in joined:
                import torchvision.models as tvm

                m = tvm.resnet50(weights=None)
                fc_key = [k for k in keys if k.endswith("fc.weight")]
                if fc_key:
                    out_dim = sd[fc_key[0]].shape[0]
                    m.fc = nn.Linear(m.fc.in_features, out_dim)
                clean_sd = {k.replace("backbone.", "").replace("module.", ""): v for k, v in sd.items()}
                m.load_state_dict(clean_sd, strict=False)
                return m.eval(), "Reconstructed ResNet-50 from state_dict"
            if "features.28.weight" in joined:
                import torchvision.models as tvm

                m = tvm.vgg16(weights=None)
                m.load_state_dict(sd, strict=False)
                return m.eval(), "Reconstructed VGG-16 from state_dict"

    raise ValueError(
        "Uploaded .pt/.pth file is an unrecognized state_dict without architecture definition. "
        "Please upload a full PyTorch model saved via torch.save(model, 'model.pt') or select a built-in architecture."
    )


# ---------------------------------------------------------------------------
# Stage 2: Parameter & Layer Analysis
# ---------------------------------------------------------------------------
def _count_including_quantized(model: nn.Module) -> int:
    total = sum(p.numel() for p in model.parameters())
    for m in model.modules():
        if "DynamicQuantizedLinear" in m.__class__.__name__:
            try:
                w = m.weight()
                total += w.numel() if w is not None else 0
                b = m.bias()
                total += b.numel() if b is not None else 0
            except Exception:
                pass
    return int(total)


def analyze_parameters(model: nn.Module) -> dict[str, Any]:
    total_params = _count_including_quantized(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    layer_counts: Counter[str] = Counter()
    param_by_type: Counter[str] = Counter()
    depthwise_convs = 0
    for m in model.modules():
        if len(list(m.children())) == 0:  # leaf module
            tname = m.__class__.__name__
            layer_counts[tname] += 1
            p_cnt = sum(p.numel() for p in m.parameters(recurse=False))
            if p_cnt > 0:
                param_by_type[tname] += p_cnt
            if isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.in_channels > 1:
                depthwise_convs += 1

    fp32_mem_mb = (total_params * 4) / (1024.0 * 1024.0)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "fp32_param_mem_mb": round(fp32_mem_mb, 2),
        "conv2d_layers": int(layer_counts.get("Conv2d", 0)),
        "depthwise_conv_layers": int(depthwise_convs),
        "linear_layers": int(layer_counts.get("Linear", 0)),
        "embedding_layers": int(layer_counts.get("Embedding", 0)),
        "norm_layers": int(layer_counts.get("BatchNorm2d", 0) + layer_counts.get("LayerNorm", 0)),
        "param_breakdown": {k: int(v) for k, v in param_by_type.most_common(8)},
    }


def make_sample_input(model: nn.Module, arch_info: dict[str, Any], batch_size: int = 1) -> torch.Tensor:
    modality = arch_info["modality"]
    if modality == "text":
        vocab = 1000
        for m in model.modules():
            if isinstance(m, nn.Embedding):
                vocab = m.num_embeddings
                break
        return torch.randint(0, min(vocab, 1000), (batch_size, 64), dtype=torch.long)

    if modality == "image":
        in_ch = 3
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                in_ch = m.in_channels
                break
        return torch.randn(batch_size, in_ch, 224, 224)

    in_feat = 64
    for m in model.modules():
        if isinstance(m, nn.Linear):
            in_feat = m.in_features
            break
    return torch.randn(batch_size, in_feat)


def serialized_size_mb(model: nn.Module, tmp_path: Path) -> float:
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, tmp_path)
    return round(tmp_path.stat().st_size / (1024.0 * 1024.0), 2)


# ---------------------------------------------------------------------------
# Stage 3: Baseline Measurement
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_model(model: nn.Module, sample_x: torch.Tensor, warmup: int = 4, iters: int = 15, threads: int = 4) -> tuple[dict[str, float], torch.Tensor]:
    torch.set_num_threads(threads)
    model.eval()
    for _ in range(warmup):
        out = model(sample_x)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = model(sample_x)
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times, dtype=np.float64)
    if isinstance(out, (tuple, list)):
        out = out[0]
    elif isinstance(out, dict):
        out = next(iter(out.values()))

    stats = {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "throughput_fps": round(float((sample_x.size(0) * 1000.0) / arr.mean()), 1),
    }
    return stats, out.detach().float().cpu()


# ---------------------------------------------------------------------------
# Stage 4: Automatic Compression Strategy Selection
# ---------------------------------------------------------------------------
def select_compression_strategy(
    arch_info: dict[str, Any],
    param_info: dict[str, Any],
    goal: str = "balanced",
    override_prune: float | None = None,
    override_quant: str | None = None,
) -> dict[str, Any]:
    family = arch_info["architecture_family"]
    has_depthwise = param_info["depthwise_conv_layers"] > 0

    if "Transformer" in family:
        default_prune = 0.20
        default_quant = "dynamic_int8"
        rationale = (
            "Transformer architecture dominated by nn.Linear projections & attention blocks. "
            "Dynamic INT8 quantization on Linear layers + gentle 20% structured pruning delivers "
            "strong size & CPU speedup while protecting embeddings and LayerNorms."
        )
    elif has_depthwise or "Mobile" in family or "Compound" in family:
        default_prune = 0.15
        default_quant = "dynamic_int8"
        rationale = (
            "Depthwise-separable mobile backbone detected (MobileNet/EfficientNet). "
            "Uses gentle 15% pruning (skipping sensitive depthwise & first/last layers) + "
            "Dynamic INT8 on classifier heads to avoid accuracy collapse."
        )
    elif "Plain Deep" in family:
        default_prune = 0.40
        default_quant = "dynamic_int8"
        rationale = (
            "Over-parameterized VGG-style CNN with massive FC classifier layers. "
            "Aggressive 40% structured pruning + Dynamic INT8 on Linear layers slashes footprint by >4x."
        )
    else:
        default_prune = 0.30 if goal != "min_size" else 0.40
        default_quant = "fp16" if goal == "max_fidelity" else "dynamic_int8"
        rationale = (
            "Residual/Standard CNN detected. Structured channel pruning (protecting stem & final head) "
            "paired with precision reduction balances latency, memory, and prediction fidelity."
        )

    if goal == "min_size":
        default_prune = min(0.45, default_prune + 0.10)
        default_quant = "fp16_storage" if (param_info["linear_layers"] < 3 and param_info["conv2d_layers"] > 5) else "dynamic_int8"
    elif goal == "max_fidelity":
        default_prune = max(0.10, default_prune - 0.10)

    prune_ratio = float(override_prune) if override_prune is not None else default_prune
    quant_mode = override_quant if (override_quant and override_quant != "auto") else default_quant

    return {
        "prune_ratio": round(prune_ratio, 2),
        "quantization": quant_mode,
        "protect_sensitive_layers": True,
        "rationale": rationale,
    }


# ---------------------------------------------------------------------------
# Stage 5: Universal Compression Execution
# ---------------------------------------------------------------------------
def compress_model_universal(
    model: nn.Module,
    arch_info: dict[str, Any],
    strategy: dict[str, Any],
    sample_x: torch.Tensor,
) -> tuple[nn.Module, dict[str, Any]]:
    comp = copy.deepcopy(model).cpu().eval()
    pr = float(strategy["prune_ratio"])
    qmode = strategy["quantization"]

    pruned_layers = 0
    physical_pruned = False
    protected_names: list[str] = []

    # Step 5A: Pruning (try physical DepGraph pruning on standard CNNs if torch_pruning is installed, else structured L1)
    if pr > 0.0:
        conv_names = [n for n, m in comp.named_modules() if isinstance(m, nn.Conv2d)]
        lin_names = [n for n, m in comp.named_modules() if isinstance(m, nn.Linear)]
        if conv_names:
            protected_names.append(conv_names[0])
        if lin_names:
            protected_names.append(lin_names[-1])

        # Try physical channel pruning via torch_pruning for CNNs (non-transformer, non-depthwise)
        if arch_info["modality"] == "image" and not arch_info["has_attention"]:
            try:
                import torch_pruning as tp

                ignored = []
                for n, m in comp.named_modules():
                    if n in protected_names or isinstance(m, nn.Linear):
                        ignored.append(m)
                imp = tp.importance.MagnitudeImportance(p=2)
                pruner = tp.pruner.MagnitudePruner(
                    comp,
                    example_inputs=sample_x,
                    importance=imp,
                    pruning_ratio=pr,
                    ignored_layers=ignored,
                    round_to=8,
                )
                pruner.step()
                physical_pruned = True
                pruned_layers = max(1, len(conv_names) - len(protected_names))
            except Exception:
                physical_pruned = False

        # Universal fallback: structured L1 pruning across eligible Conv2d & Linear layers
        if not physical_pruned:
            for name, m in comp.named_modules():
                if name in protected_names:
                    continue
                if isinstance(m, nn.Conv2d) and m.groups == 1 and m.out_channels >= 16:
                    prune.ln_structured(m, name="weight", amount=pr, n=1, dim=0)
                    prune.remove(m, "weight")
                    pruned_layers += 1
                elif isinstance(m, nn.Linear) and m.out_features >= 32:
                    prune.ln_structured(m, name="weight", amount=pr, n=1, dim=0)
                    prune.remove(m, "weight")
                    pruned_layers += 1

    # Measure effective zero sparsity
    total_w, zero_w = 0, 0
    for p in comp.parameters():
        total_w += p.numel()
        zero_w += int((p == 0).sum().item())
    sparsity_pct = round(100.0 * zero_w / max(1, total_w), 2)

    # Step 5B: Quantization / Precision Reduction
    applied_quant = "None (FP32)"
    if qmode == "dynamic_int8":
        has_lin = any(isinstance(m, nn.Linear) for m in comp.modules())
        if has_lin:
            try:
                comp = torch.ao.quantization.quantize_dynamic(comp, {nn.Linear}, dtype=torch.qint8)
                applied_quant = "Dynamic INT8 (Linear)"
            except Exception:
                applied_quant = "FP32 (Dynamic INT8 fallback)"
    elif qmode in ("fp16", "fp16_storage"):
        # Store compressed artifact in FP16 for 2x universal disk savings
        applied_quant = "FP16 Compact Weights"

    return comp, {
        "physical_channel_pruning": physical_pruned,
        "pruned_layers_count": pruned_layers,
        "protected_layers": protected_names,
        "weight_sparsity_pct": sparsity_pct,
        "applied_quantization": applied_quant,
    }


# ---------------------------------------------------------------------------
# Stage 6 & 7: Fidelity Test + Save Downloadable Artifact
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_fidelity(orig_out: torch.Tensor, comp_out: torch.Tensor) -> dict[str, float]:
    o = orig_out.view(orig_out.size(0), -1).float()
    c = comp_out.view(comp_out.size(0), -1).float()
    if o.shape != c.shape:
        return {"cosine_similarity": 0.0, "top1_agreement_pct": 0.0, "mean_abs_logit_diff": 999.0}
    if torch.allclose(o, torch.zeros_like(o)) and torch.allclose(c, torch.zeros_like(c)):
        return {
            "cosine_similarity": 1.0,
            "top1_agreement_pct": 100.0,
            "mean_abs_logit_diff": 0.0,
            "fidelity_note": "Zero-init head logits detected; upload trained weights for meaningful output fidelity.",
        }

    cos = float(torch.nn.functional.cosine_similarity(o, c, dim=1).mean().item())
    mae = float((o - c).abs().mean().item())
    if o.size(1) > 1:
        agree = float((o.argmax(dim=1) == c.argmax(dim=1)).float().mean().item() * 100.0)
    else:
        agree = float(((o >= 0) == (c >= 0)).float().mean().item() * 100.0)
    return {
        "cosine_similarity": round(cos, 4),
        "top1_agreement_pct": round(agree, 2),
        "mean_abs_logit_diff": round(mae, 5),
    }


def run_universal_pipeline(
    preset: str | None = None,
    upload_path: str | None = None,
    goal: str = "balanced",
    override_prune: float | None = None,
    override_quant: str | None = None,
    out_dir: str = "artifacts/universal",
) -> dict[str, Any]:
    t0 = time.time()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load & Detect Architecture
    if upload_path:
        up = Path(upload_path)
        model, load_source = load_uploaded_model(up)
        model_tag = up.stem
    else:
        model = build_preset_model(preset or "ResNet-50")
        load_source = f"Built-in Preset ({preset})"
        model_tag = (preset or "ResNet-50").lower().replace(" ", "_").replace("-", "")

    arch_info = detect_architecture(model)

    # 2. Analyze Parameters
    orig_params = analyze_parameters(model)

    # 3. Measure Original Size & Performance
    sample_x = make_sample_input(model, arch_info, batch_size=1)
    fidelity_x = make_sample_input(model, arch_info, batch_size=4)
    orig_tmp = out_root / f"{model_tag}_orig_tmp.pt"
    orig_size_mb = serialized_size_mb(model, orig_tmp)
    orig_bench, _ = benchmark_model(model, sample_x, warmup=3, iters=12)
    with torch.no_grad():
        orig_fid_out = model(fidelity_x)
        if isinstance(orig_fid_out, (tuple, list)):
            orig_fid_out = orig_fid_out[0]
        orig_fid_out = orig_fid_out.detach().float().cpu()

    # 4. Select Suitable Compression Strategy
    strategy = select_compression_strategy(arch_info, orig_params, goal, override_prune, override_quant)

    # 5. Compress Model
    comp_model, comp_details = compress_model_universal(model, arch_info, strategy, sample_x)

    # 6. Test Accuracy / Fidelity & Performance
    comp_params = analyze_parameters(comp_model)
    comp_bench, _ = benchmark_model(comp_model, sample_x, warmup=3, iters=12)
    with torch.no_grad():
        comp_fid_out = comp_model(fidelity_x)
        if isinstance(comp_fid_out, (tuple, list)):
            comp_fid_out = comp_fid_out[0]
        comp_fid_out = comp_fid_out.detach().float().cpu()
    fidelity = evaluate_fidelity(orig_fid_out, comp_fid_out)

    # 7. Save Downloadable Artifact (FP16 compact packaging if fp16 requested)
    out_model_path = out_root / f"{model_tag}_compressed.pt"
    if strategy["quantization"] in ("fp16", "fp16_storage"):
        save_copy = copy.deepcopy(comp_model).half()
        comp_size_mb = serialized_size_mb(save_copy, out_model_path)
    else:
        comp_size_mb = serialized_size_mb(comp_model, out_model_path)

    # Clean up temporary original file
    if orig_tmp.exists():
        orig_tmp.unlink()

    size_reduction_pct = round(100.0 * (orig_size_mb - comp_size_mb) / max(0.01, orig_size_mb), 2)
    speedup = round(orig_bench["p95_ms"] / max(0.01, comp_bench["p95_ms"]), 2)

    report = {
        "model_tag": model_tag,
        "load_source": load_source,
        "stage_1_architecture": arch_info,
        "stage_2_original_analysis": orig_params,
        "stage_3_original_perf": {"disk_size_mb": orig_size_mb, **orig_bench},
        "stage_4_selected_strategy": strategy,
        "stage_5_compression_details": comp_details,
        "stage_6_compressed_perf": {
            "disk_size_mb": comp_size_mb,
            "size_reduction_pct": size_reduction_pct,
            "compression_ratio_x": round(orig_size_mb / max(0.01, comp_size_mb), 2),
            "remaining_params": comp_params["total_params"],
            "speedup_x": speedup,
            **comp_bench,
            **fidelity,
        },
        "stage_7_artifact_path": str(out_model_path),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    report_path = Path("results/universal_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--upload", type=str, default=None)
    parser.add_argument("--goal", choices=["balanced", "min_size", "max_fidelity"], default="balanced")
    parser.add_argument("--prune-ratio", type=float, default=None)
    parser.add_argument("--quant", choices=["auto", "dynamic_int8", "fp16", "none"], default="auto")
    args = parser.parse_args()

    rep = run_universal_pipeline(
        preset=args.preset or ("ResNet-50" if not args.upload else None),
        upload_path=args.upload,
        goal=args.goal,
        override_prune=args.prune_ratio,
        override_quant=args.quant,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()