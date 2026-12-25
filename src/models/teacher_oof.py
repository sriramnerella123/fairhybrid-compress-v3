from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.loaders import load_fairface_bundle, make_loader
from src.models.resnet50_wrapper import build_resnet50_binary, export_fp32_onnx


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    all_logits, all_y, all_g = [], [], []
    for x, y, g in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x).view(-1)
        all_logits.append(logits.float().cpu().numpy())
        all_y.append(y.numpy())
        all_g.append(g.numpy())
    return np.concatenate(all_logits), np.concatenate(all_y), np.concatenate(all_g)


def compute_quick_fairness(logits: np.ndarray, y: np.ndarray, g: np.ndarray, num_groups: int = 7):
    preds = (logits >= 0.0).astype(int)
    y_i = y.astype(int)
    accs, tprs, fprs = [], [], []
    for grp in range(num_groups):
        m = g == grp
        if m.sum() == 0:
            continue
        accs.append(float((preds[m] == y_i[m]).mean()))
        m1 = m & (y_i == 1)
        m0 = m & (y_i == 0)
        if m1.sum() > 0:
            tprs.append(float((preds[m1] == 1).mean()))
        if m0.sum() > 0:
            fprs.append(float((preds[m0] == 1).mean()))
    tpr_gap = max(tprs) - min(tprs)
    fpr_gap = max(fprs) - min(fprs)
    return {
        "acc": float((preds == y_i).mean()),
        "wga": float(min(accs)),
        "eopp1": float(tpr_gap),
        "eodd": float(max(tpr_gap, fpr_gap)),
    }


def train_one_model(hf_ds_dict, meta_df, tr_idx, val_idx, device, epochs=5, batch_size=64, lr=2e-4, seed=42):
    set_seed(seed)
    model = build_resnet50_binary(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_loader = make_loader(hf_ds_dict, meta_df, tr_idx, batch_size=batch_size, is_train=True)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)

    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x).view(-1)
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            opt.step()
            running_loss += float(loss.detach()) * x.size(0)
        sched.step()

        v_logits, v_y, v_g = predict_logits(model, val_loader, device)
        stats = compute_quick_fairness(v_logits, v_y, v_g)
        avg_loss = running_loss / len(tr_idx)
        print(
            f"  ep {ep}/{epochs} | loss={avg_loss:.4f} | val_acc={stats['acc']:.4f} "
            f"| wga={stats['wga']:.4f} | eodd={stats['eodd']:.4f} | {time.time()-t0:.1f}s"
        )
        if stats["acc"] > best_acc:
            best_acc = stats["acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model.to(device)


def stratified_k_fold_indices(strata: np.ndarray, k: int = 3, seed: int = 42):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for s in np.unique(strata):
        pos = np.where(strata == s)[0]
        rng.shuffle(pos)
        for i, chunk in enumerate(np.array_split(pos, k)):
            folds[i].append(chunk)
    return [np.sort(np.concatenate(f)) for f in folds]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--oof-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--skip-oof", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running teacher_oof ({args.scenario}) on {device}")

    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )
    train_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    audit_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)

    Path("artifacts").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    # 1. Train full B0 Teacher
    print("\n[1/2] Training full B0 FP32 Teacher...")
    teacher = train_one_model(
        hf_ds_dict, meta_df, train_idx, val_idx, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=42,
    )
    pt_path = Path(f"artifacts/teacher_{args.scenario}.pt")
    onnx_path = Path(f"artifacts/teacher_{args.scenario}_fp32.onnx")
    torch.save(teacher.state_dict(), pt_path)
    export_fp32_onnx(teacher, str(onnx_path))

    # Log B0 metrics on val & audit_cal
    teacher = teacher.to(device)
    val_loader = make_loader(hf_ds_dict, meta_df, val_idx, batch_size=128, is_train=False)
    aud_loader = make_loader(hf_ds_dict, meta_df, audit_idx, batch_size=128, is_train=False)
    v_logits, v_y, v_g = predict_logits(teacher, val_loader, device)
    a_logits, a_y, a_g = predict_logits(teacher, aud_loader, device)

    b0_report = {
        "scenario": args.scenario,
        "val": compute_quick_fairness(v_logits, v_y, v_g),
        "audit_cal": compute_quick_fairness(a_logits, a_y, a_g),
        "pt_path": str(pt_path),
        "onnx_path": str(onnx_path),
    }
    Path(f"results/b0_{args.scenario}_baseline.json").write_text(json.dumps(b0_report, indent=2))
    print(f"\nSaved {pt_path} & {onnx_path}")
    print("B0 baseline:", json.dumps(b0_report, indent=2))

    # 2. Compute 3-fold OOF teacher logits for train_idx (prevents memorized KD saturation)
    if not args.skip_oof:
        print("\n[2/2] Computing 3-fold Out-of-Fold (OOF) teacher logits...")
        strata = meta_df.iloc[train_idx]["strata"].to_numpy()
        folds = stratified_k_fold_indices(strata, k=3, seed=42)
        oof_logits = np.zeros(len(train_idx), dtype=np.float32)

        for fi in range(3):
            print(f"\n--- OOF Fold {fi+1}/3 ---")
            fold_val_pos = folds[fi]
            fold_tr_pos = np.setdiff1d(np.arange(len(train_idx)), fold_val_pos)
            fold_model = train_one_model(
                hf_ds_dict, meta_df,
                train_idx[fold_tr_pos], val_idx, device,
                epochs=args.oof_epochs, batch_size=args.batch_size, lr=args.lr, seed=100 + fi,
            )
            fv_loader = make_loader(
                hf_ds_dict, meta_df, train_idx[fold_val_pos], batch_size=128, is_train=False
            )
            fl, _, _ = predict_logits(fold_model, fv_loader, device)
            oof_logits[fold_val_pos] = fl

        oof_path = Path(f"results/oof_logits_{args.scenario}.npy")
        np.save(oof_path, oof_logits)
        y_tr = meta_df.iloc[train_idx]["y"].to_numpy()
        oof_acc = float(((oof_logits >= 0.0).astype(int) == y_tr).mean())
        print(f"\nSaved {oof_path} | OOF train acc={oof_acc:.4f}")


if __name__ == "__main__":
    main()