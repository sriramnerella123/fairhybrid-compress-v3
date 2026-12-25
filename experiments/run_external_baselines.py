from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import load_fairface_bundle, make_loader
def count_params(m): return sum(p.numel() for p in m.parameters())
from src.fairness.metrics import compute_group_metrics
from src.models.resnet50_wrapper import build_resnet50_binary


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_pt(model, loader, device):
    model.eval()
    logits_all, y_all, g_all = [], [], []
    for batch in loader:
        x, y, g = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            out = model(x).view(-1)
        logits_all.append(out.float().cpu().numpy())
        y_all.append(y.numpy())
        g_all.append(g.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)


def compute_group_channel_scores(model, loader, device, max_batches: int = 40):
    """Per-group first-order Taylor channel importance: |w * dL_g/dw| summed per output channel."""
    model.eval()
    group_scores: dict[int, dict[str, torch.Tensor]] = {}

    for b_idx, batch in enumerate(loader):
        if max_batches and b_idx >= max_batches:
            break
        x = batch[0].to(device, non_blocking=True)
        y = batch[1].float().to(device, non_blocking=True)
        g = batch[2].numpy()

        for grp in np.unique(g):
            grp_i = int(grp)
            mask = torch.tensor(g == grp, device=device)
            if int(mask.sum().item()) == 0:
                continue

            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(x[mask]).view(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y[mask])
            loss.backward()

            if grp_i not in group_scores:
                group_scores[grp_i] = {}
            for name, m in model.named_modules():
                if isinstance(m, nn.Conv2d) and m.weight.grad is not None:
                    score = (
                        (m.weight.detach().float() * m.weight.grad.detach().float())
                        .abs()
                        .sum(dim=(1, 2, 3))
                        .cpu()
                    )
                    if name in group_scores[grp_i]:
                        group_scores[grp_i][name] += score
                    else:
                        group_scores[grp_i][name] = score
    return group_scores


def run_fairgrape_adapted(
    teacher,
    g_scores,
    tr_loader,
    val_loader,
    test_loader,
    device,
    prune_ratio: float = 0.35,
    epochs: int = 4,
    lr: float = 3e-4,
    seed: int = 42,
):
    """FairGRAPE-adapted (Lin et al., ECCV 2022) greedy group-importance balancing at channel level."""
    set_seed(seed)
    model = copy.deepcopy(teacher).to(device)
    groups = sorted(g_scores.keys())

    masks: dict[str, torch.Tensor] = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d) and name in g_scores[groups[0]]:
            c_out = m.out_channels
            keep_k = max(1, int(round(c_out * (1.0 - prune_ratio))))
            mat = torch.stack([g_scores[g][name] for g in groups], dim=0)  # (G, C)
            totals = mat.sum(dim=1) + 1e-8
            kept_mass = torch.zeros(len(groups))
            selected = []
            available = set(range(c_out))

            while len(selected) < keep_k:
                # Select the group with largest relative importance deficit
                rel_loss = 1.0 - (kept_mass / totals)
                worst_g = int(torch.argmax(rel_loss).item())
                best_c = max(available, key=lambda c: float(mat[worst_g, c]))
                selected.append(best_c)
                available.remove(best_c)
                kept_mass += mat[:, best_c]

            mask = torch.zeros(c_out, device=device)
            mask[selected] = 1.0
            masks[name] = mask
            with torch.no_grad():
                m.weight.mul_(mask.view(-1, 1, 1, 1))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score, best_state = -1e9, None

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        for batch in tr_loader:
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                loss = F.binary_cross_entropy_with_logits(model(x).view(-1), y)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for name, m in model.named_modules():
                    if name in masks:
                        m.weight.mul_(masks[name].view(-1, 1, 1, 1))
        sched.step()

        v_l, v_y, v_g = predict_pt(model, val_loader, device)
        vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
        sel_score = vm["wga"] - 0.5 * vm["eodd"]
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  [FairGRAPE-Adapted s={seed}] ep {ep+1}/{epochs} | val_acc={vm['acc']:.4f} "
            f"| wga={vm['wga']:.4f} | eodd={vm['eodd']:.4f} | {time.time()-t0:.1f}s"
        )

    model.load_state_dict(best_state)
    model = model.to(device)
    v_l, v_y, v_g = predict_pt(model, val_loader, device)
    t_l, t_y, t_g = predict_pt(model, test_loader, device)
    vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
    tm = compute_group_metrics(t_l, t_y, t_g, min_cell_support=100)
    nz_params = sum(int((p != 0).sum().item()) for p in model.parameters())

    return {
        "method": "FairGRAPE-Adapted (Structured Mask)",
        "params": nz_params,
        "val_acc": round(vm["acc"], 4),
        "val_wga": round(vm["wga"], 4),
        "val_eodd": round(vm["eodd"], 4),
        "test_acc": round(tm["acc"], 4),
        "test_wga": round(tm["wga"], 4),
        "test_eodd": round(tm["eodd"], 4),
    }


def run_fairquanti_adapted(
    teacher,
    g_scores,
    val_loader,
    test_loader,
    device,
    protect_frac: float = 0.15,
):
    """FairQuanti-adapted (Cao et al., 2025) role-aware mixed FP32/INT8 fake quantization."""
    model = copy.deepcopy(teacher).to(device)
    groups = sorted(g_scores.keys())

    with torch.no_grad():
        for name, m in model.named_modules():
            if isinstance(m, nn.Conv2d) and name in g_scores[groups[0]]:
                mat = torch.stack([g_scores[g][name] for g in groups], dim=0)
                norm_mat = mat / (mat.sum(dim=1, keepdim=True) + 1e-8)
                role_score = norm_mat.max(dim=0).values
                k = max(1, int(round(m.out_channels * protect_frac)))
                keep_idx = torch.topk(role_score, k).indices.to(device)

                w = m.weight.data
                scale = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
                w_q = torch.round(w / scale).clamp(-127, 127) * scale
                # Keep top group-role channels in FP32
                w_q[keep_idx] = w[keep_idx]
                m.weight.data.copy_(w_q)

    v_l, v_y, v_g = predict_pt(model, val_loader, device)
    t_l, t_y, t_g = predict_pt(model, test_loader, device)
    vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=100)
    tm = compute_group_metrics(t_l, t_y, t_g, min_cell_support=100)

    print(
        f"  [FairQuanti-Adapted] val_acc={vm['acc']:.4f} wga={vm['wga']:.4f} eodd={vm['eodd']:.4f} "
        f"| test_acc={tm['acc']:.4f} wga={tm['wga']:.4f} eodd={tm['eodd']:.4f}"
    )

    return {
        "method": "FairQuanti-Adapted (Role-INT8)",
        "params": count_params(model),
        "val_acc": round(vm["acc"], 4),
        "val_wga": round(vm["wga"], 4),
        "val_eodd": round(vm["eodd"], 4),
        "test_acc": round(tm["acc"], 4),
        "test_wga": round(tm["wga"], 4),
        "test_eodd": round(tm["eodd"], 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--prune-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    tr_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    oof_logits = np.load(f"results/oof_logits_{args.scenario}.npy")

    tr_loader = make_loader(
        hf_ds_dict, meta_df, tr_idx, batch_size=args.batch_size, is_train=True, oof_logits=oof_logits
    )
    aud_loader = make_loader(hf_ds_dict, meta_df, aud_idx, batch_size=128, is_train=False)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)
    test_loader = make_loader(hf_ds_dict, meta_df, test_idx, batch_size=128, is_train=False)

    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    print("Computing per-group Taylor channel scores on audit_cal...")
    g_scores = compute_group_channel_scores(teacher, aud_loader, device, max_batches=40)

    print("\n=== Running FairGRAPE-Adapted ===")
    fg_row = run_fairgrape_adapted(
        teacher, g_scores, tr_loader, val_loader, test_loader,
        device=device, prune_ratio=args.prune_ratio, epochs=args.epochs, seed=args.seed,
    )

    print("\n=== Running FairQuanti-Adapted ===")
    fq_row = run_fairquanti_adapted(
        teacher, g_scores, val_loader, test_loader, device=device, protect_frac=0.15
    )

    rows = [
        {
            "method": "Conventional Structured (B1, 3-seed mean)",
            "params": 9607449,
            "val_acc": 0.8122, "val_wga": 0.7802, "val_eodd": 0.1590,
            "test_acc": 0.8127, "test_wga": 0.7877, "test_eodd": 0.1610,
        },
        fg_row,
        fq_row,
        {
            "method": "FairHybrid-Compress v3 (B7a, 3-seed mean)",
            "params": 9607449,
            "val_acc": 0.8158, "val_wga": 0.7815, "val_eodd": 0.1633,
            "test_acc": 0.8133, "test_wga": 0.7863, "test_eodd": 0.1301,
        },
    ]

    out = Path(f"results/external_baselines_{args.scenario}.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()