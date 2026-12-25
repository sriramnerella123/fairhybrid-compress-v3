from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch_pruning as tp


class PrecomputedDictImportance(tp.importance.Importance):
    """Wraps our precomputed audit-cal Macro-Shrunk CVaR Taylor dict for DepGraph."""

    def __init__(self, mod_to_scores: dict[nn.Module, torch.Tensor]):
        self.mod_to_scores = mod_to_scores

    def __call__(self, group):
        for dep, idxs in group:
            layer = dep.target.module
            if layer in self.mod_to_scores and idxs:
                scores = self.mod_to_scores[layer]
                valid = [i for i in idxs if i < len(scores)]
                if valid:
                    return scores[valid]
        # Fallback if a group has no precomputed conv/linear entry
        dep0, idxs0 = group[0]
        layer0 = dep0.target.module
        if hasattr(layer0, "weight") and layer0.weight is not None:
            return layer0.weight.detach().abs().view(layer0.weight.shape[0], -1).mean(dim=1)[idxs0]
        return torch.ones(len(idxs0))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def prune_resnet50_depgraph(
    teacher_model: nn.Module,
    pruning_ratio: float,
    device: torch.device,
    taylor_scores: dict[str, torch.Tensor] | None = None,
    method: str = "cvar_taylor",
) -> nn.Module:
    model = copy.deepcopy(teacher_model).to(device).eval()
    example_inputs = torch.randn(1, 3, 224, 224, device=device)

    ignored_layers = []
    if hasattr(model, "fc"):
        ignored_layers.append(model.fc)

    if method == "l1":
        imp = tp.importance.MagnitudeImportance(p=1)
    else:
        if taylor_scores is None:
            raise ValueError("taylor_scores required for cvar_taylor / avg_taylor pruning")
        name_to_mod = dict(model.named_modules())
        mod_to_scores = {
            name_to_mod[n]: s.to(device)
            for n, s in taylor_scores.items()
            if n in name_to_mod
        }
        imp = PrecomputedDictImportance(mod_to_scores)

    pruner = tp.pruner.MetaPruner(
        model,
        example_inputs=example_inputs,
        importance=imp,
        pruning_ratio=pruning_ratio,
        ignored_layers=ignored_layers,
        round_to=8,  # keeps channels friendly to AVX2/GPU kernels
    )
    pruner.step()
    return model