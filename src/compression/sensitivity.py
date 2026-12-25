from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_macro_shrunk_cvar_taylor(
    model: nn.Module,
    audit_cal_loader: DataLoader,
    num_groups: int,
    device: torch.device,
    min_cell_support: int = 50,
    shrinkage_tau: float = 100.0,
    cvar_frac: float = 0.30,
    avg_only: bool = False,
) -> tuple[dict[str, torch.Tensor], list[int], dict[int, tuple[int, int]]]:
    model.eval()
    target_modules = {
        n: m for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))
    }

    group_scores = {
        g: {n: torch.zeros(m.weight.shape[0], device=device) for n, m in target_modules.items()}
        for g in range(num_groups)
    }
    pos_counts = {g: 0 for g in range(num_groups)}
    neg_counts = {g: 0 for g in range(num_groups)}

    for x, y, g_ids in audit_cal_loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long().view(-1)
        g_ids = g_ids.to(device, non_blocking=True)

        for g in range(num_groups):
            mask = g_ids == g
            if not mask.any():
                continue
            y_g = y[mask]
            pos_counts[g] += int((y_g == 1).sum().item())
            neg_counts[g] += int((y_g == 0).sum().item())

            model.zero_grad(set_to_none=True)
            out = model(x[mask]).view(-1)
            loss = F.binary_cross_entropy_with_logits(out, y_g.float(), reduction="sum")
            loss.backward()

            for name, mod in target_modules.items():
                if mod.weight.grad is None:
                    continue
                taylor = (mod.weight.detach() * mod.weight.grad.detach()).abs()
                group_scores[g][name] += taylor.view(taylor.shape[0], -1).sum(dim=1)

    cell_counts = {g: (neg_counts[g], pos_counts[g]) for g in range(num_groups)}
    supported = [g for g, (n0, n1) in cell_counts.items() if min(n0, n1) >= min_cell_support]
    active = [g for g, (n0, n1) in cell_counts.items() if (n0 + n1) > 0]
    if not supported:
        raise ValueError(f"No group met min_cell_support={min_cell_support}: {cell_counts}")

    fused: dict[str, torch.Tensor] = {}
    top_m = max(2, min(len(active), math.ceil(cvar_frac * len(active))))

    for name in target_modules:
        if avg_only:
            total = sum(group_scores[g][name] for g in active)
            fused[name] = total / total.sum().clamp_min(1e-12)
            continue

        sup_norm = []
        for g in supported:
            n_g = float(neg_counts[g] + pos_counts[g])
            raw = group_scores[g][name] / n_g
            sup_norm.append(raw / raw.sum().clamp_min(1e-12))
        p_macro = torch.stack(sup_norm, dim=0).mean(dim=0)

        shrunk = []
        for g in active:
            n_g = float(neg_counts[g] + pos_counts[g])
            raw = group_scores[g][name] / n_g
            p_g = raw / raw.sum().clamp_min(1e-12)
            w_g = n_g / (n_g + shrinkage_tau)
            shrunk.append(w_g * p_g + (1.0 - w_g) * p_macro)

        stacked = torch.stack(shrunk, dim=0)
        fused[name] = torch.topk(stacked, k=top_m, dim=0).values.mean(dim=0)

    return fused, supported, cell_counts