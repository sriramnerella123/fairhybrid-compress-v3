from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.loaders import load_fairface_bundle, make_loader
from src.compression.sensitivity import compute_macro_shrunk_cvar_taylor
from src.compression.structured_prune import count_params, prune_resnet50_depgraph
from src.fairness.hybrid_v3_loss import FairHybridV3Loss
from src.fairness.metrics import bootstrap_se_and_ci, compute_group_metrics
from src.models.resnet50_wrapper import build_resnet50_binary

RACE_LABELS = [
    "East Asian",
    "Indian",
    "Black",
    "White",
    "Middle Eastern",
    "Latino_Hispanic",
    "Southeast Asian",
]
GENDER_LABELS = ["Male", "Female"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encode_intersectional(meta_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Builds 14 intersectional Race x Gender IDs (race * 2 + gender) in a copy of meta_df."""
    df = meta_df.copy()
    race = pd.factorize(df["race"])[0] if df["race"].dtype == object else df["race"].to_numpy(dtype=np.int64)
    gender = pd.factorize(df["gender"])[0] if df["gender"].dtype == object else df["gender"].to_numpy(dtype=np.int64)
    g_int = (race * 2 + gender).astype(np.int64)
    df["race"] = g_int  # make_loader reads meta_df["race"] as the group label
    return df, race, gender


@torch.no_grad()
def predict_pt(model, loader, device):
    model.eval()
    logits_all, y_all, g_all = [], [], []
    for batch in loader:
        x, y, g = batch[0].to(device, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
        ):
            out = model(x).view(-1)
        logits_all.append(out.float().cpu().numpy())
        y_all.append(y.numpy())
        g_all.append(g.numpy())
    return np.concatenate(logits_all), np.concatenate(y_all), np.concatenate(g_all)


def subgroup_breakdown(model_name: str, logits: np.ndarray, y: np.ndarray, g_int: np.ndarray) -> list[dict]:
    preds = (logits >= 0.0).astype(np.int64)
    y_i = y.astype(np.int64)
    rows = []
    for gid in range(14):
        mask = g_int == gid
        n = int(mask.sum())
        if n == 0:
            continue
        r_idx, s_idx = divmod(gid, 2)
        acc = float((preds[mask] == y_i[mask]).mean())
        pos = mask & (y_i == 1)
        neg = mask & (y_i == 0)
        tpr = float((preds[pos] == 1).mean()) if pos.sum() > 0 else np.nan
        fpr = float((preds[neg] == 1).mean()) if neg.sum() > 0 else np.nan
        rows.append(
            {
                "model": model_name,
                "group_id": gid,
                "race": RACE_LABELS[r_idx] if r_idx < len(RACE_LABELS) else f"Race {r_idx}",
                "gender": GENDER_LABELS[s_idx] if s_idx < len(GENDER_LABELS) else f"Gender {s_idx}",
                "subgroup": f"{RACE_LABELS[r_idx]} / {GENDER_LABELS[s_idx]}",
                "n": n,
                "acc": round(acc, 4),
                "tpr": round(tpr, 4),
                "fpr": round(fpr, 4),
            }
        )
    return rows


def evaluate_both(
    model_name: str,
    model: torch.nn.Module,
    test_loader_int,
    test_race: np.ndarray,
    device: torch.device,
) -> tuple[dict, list[dict]]:
    logits, y, g_int = predict_pt(model, test_loader_int, device)
    # 7-group race metrics vs. 14-group intersectional metrics
    m_race = compute_group_metrics(logits, y, test_race, min_cell_support=100)
    m_int = compute_group_metrics(logits, y, g_int, min_cell_support=40)

    summary = {
        "model": model_name,
        "params": count_params(model),
        "test_acc": round(m_int["acc"], 4),
        "race_wga": round(m_race["wga"], 4),
        "race_eodd": round(m_race["eodd"], 4),
        "intersectional_wga": round(m_int["wga"], 4),
        "intersectional_eodd": round(m_int["eodd"], 4),
    }
    sub_rows = subgroup_breakdown(model_name, logits, y, g_int)
    return summary, sub_rows


def train_intersectional_b7a(
    student: torch.nn.Module,
    tr_loader,
    aud_loader,
    val_loader,
    train_group_counts: list[int],
    b0_aud_eodd: float,
    b0_aud_eopp: float,
    device: torch.device,
    epochs: int = 4,
    lr: float = 3e-4,
    dual_lr_init: float = 1.5,
    seed: int = 42,
):
    set_seed(seed)
    student = student.to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    crit = FairHybridV3Loss(
        train_group_counts=train_group_counts,
        alpha_kd=0.40,
        use_dro=True,
        use_adaptive_t=True,
        eps_eodd=b0_aud_eodd + 0.01,
        eps_eopp=b0_aud_eopp + 0.01,
        dual_lr_init=dual_lr_init,
        dual_warmup_epochs=1,
    ).to(device)

    best_score, best_state = -1e9, None
    for ep in range(epochs):
        t0 = time.time()
        student.train()
        for x, y, g, t_oof in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            g = g.to(device, non_blocking=True)
            t_oof = t_oof.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")
            ):
                s_logits = student(x).view(-1)
                loss, _ = crit(s_logits, t_oof, y, g)
            loss.backward()
            opt.step()
        sched.step()

        a_l, a_y, a_g = predict_pt(student, aud_loader, device)
        am = compute_group_metrics(a_l, a_y, a_g, min_cell_support=25)
        bse = (
            bootstrap_se_and_ci(a_l, a_y, a_g, n_boot=200, seed=seed + ep)
            if not crit.se_frozen
            else {"eodd_se": 0.0, "eopp1_se": 0.0}
        )
        crit.dual_step(am["eodd"], am["eopp1"], bse["eodd_se"], bse["eopp1_se"], epoch=ep)

        v_l, v_y, v_g = predict_pt(student, val_loader, device)
        vm = compute_group_metrics(v_l, v_y, v_g, min_cell_support=40)
        sel_score = vm["wga"] - 0.5 * vm["eodd"]
        if sel_score > best_score:
            best_score = sel_score
            best_state = {k: v.cpu().clone() for k, v in student.state_dict().items()}
        print(
            f"  [B7a-Intersectional s={seed}] ep {ep+1}/{epochs} | val_acc={vm['acc']:.4f} "
            f"| int_wga={vm['wga']:.4f} | int_eodd={vm['eodd']:.4f} "
            f"| lam_eo={float(crit.lambda_eodd):.4f} | {time.time()-t0:.1f}s"
        )

    student.load_state_dict(best_state)
    return student.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["e1", "e2"], default="e2")
    parser.add_argument("--prune-ratio", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dual-lr-init", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf_ds_dict, meta_df, manifest = load_fairface_bundle(
        cfg["dataset"]["hf_name"], cfg["dataset"]["hf_config"]
    )

    meta_int, raw_race, _ = encode_intersectional(meta_df)

    tr_idx = np.array(manifest["indices"][f"train_{args.scenario}"], dtype=np.int64)
    aud_idx = np.array(manifest["indices"]["audit_cal"], dtype=np.int64)
    val_idx = np.array(manifest["indices"]["val"], dtype=np.int64)
    test_idx = np.array(manifest["indices"]["test"], dtype=np.int64)
    oof_logits = np.load(f"results/oof_logits_{args.scenario}.npy")

    train_group_counts = [
        int((meta_int.iloc[tr_idx]["race"].to_numpy() == gid).sum()) for gid in range(14)
    ]
    print("14-group Race x Gender train counts:", train_group_counts)

    tr_loader = make_loader(
        hf_ds_dict, meta_int, tr_idx, batch_size=args.batch_size, is_train=True, oof_logits=oof_logits
    )
    aud_loader = make_loader(hf_ds_dict, meta_int, aud_idx, batch_size=128, is_train=False)
    val_loader = make_loader(hf_ds_dict, meta_int, val_idx, batch_size=128, is_train=False)
    test_loader = make_loader(hf_ds_dict, meta_int, test_idx, batch_size=128, is_train=False)
    test_race = raw_race[test_idx]

    # 1. Load Teacher (B0)
    teacher = build_resnet50_binary(pretrained=False)
    teacher.load_state_dict(
        torch.load(f"artifacts/teacher_{args.scenario}.pt", map_location="cpu", weights_only=True)
    )
    teacher = teacher.to(device).eval()

    summary_rows, subgroup_rows = [], []

    print("\n=== Evaluating Existing Models on 14 Race x Gender Subgroups (Untouched Test) ===")
    s, subs = evaluate_both("B0 (Teacher FP32)", teacher, test_loader, test_race, device)
    summary_rows.append(s)
    subgroup_rows.extend(subs)
    print("  B0:", s)

    for label, ckpt in [
        ("B1 (Conventional Pruned)", f"artifacts/B1_{args.scenario}_s{args.seed}_confirm.pt"),
        ("B7a (Race-Only FairHybrid)", f"artifacts/B7a_{args.scenario}_s{args.seed}_confirm.pt"),
    ]:
        p = Path(ckpt)
        if p.exists():
            m = torch.load(p, map_location="cpu", weights_only=False).to(device).eval()
            s, subs = evaluate_both(label, m, test_loader, test_race, device)
            summary_rows.append(s)
            subgroup_rows.extend(subs)
            print(f"  {label}:", s)

    # 2. Compute 14-group CVaR-Taylor sensitivity on audit_cal
    b0_aud_l, b0_aud_y, b0_aud_g = predict_pt(teacher, aud_loader, device)
    b0_am = compute_group_metrics(b0_aud_l, b0_aud_y, b0_aud_g, min_cell_support=25)

    print("\nComputing 14-Group Intersectional CVaR-30% Taylor on audit_cal...")
    cvar_taylor_14, _, _ = compute_macro_shrunk_cvar_taylor(
        teacher,
        aud_loader,
        num_groups=14,
        device=device,
        min_cell_support=25,
        shrinkage_tau=100.0,
        cvar_frac=0.30,
    )

    print("\n=== Pruning & Training B7a-Intersectional (14 Race x Gender Groups) ===")
    pruned = prune_resnet50_depgraph(
        teacher, args.prune_ratio, device, taylor_scores=cvar_taylor_14, method="cvar_taylor"
    )
    trained = train_intersectional_b7a(
        pruned,
        tr_loader,
        aud_loader,
        val_loader,
        train_group_counts,
        b0_am["eodd"],
        b0_am["eopp1"],
        device=device,
        epochs=args.epochs,
        dual_lr_init=args.dual_lr_init,
        seed=args.seed,
    )

    ckpt_out = Path(f"artifacts/B7a_intersectional_{args.scenario}_s{args.seed}.pt")
    torch.save(trained.cpu(), ckpt_out)
    trained = trained.to(device).eval()

    s, subs = evaluate_both("B7a-Intersectional (Race x Gender)", trained, test_loader, test_race, device)
    summary_rows.append(s)
    subgroup_rows.extend(subs)
    print("  B7a-Intersectional:", s)

    sum_path = Path(f"results/intersectional_summary_{args.scenario}.csv")
    sub_path = Path(f"results/intersectional_subgroups_{args.scenario}.csv")
    pd.DataFrame(summary_rows).to_csv(sum_path, index=False)
    pd.DataFrame(subgroup_rows).to_csv(sub_path, index=False)

    print(f"\nSaved {ckpt_out}, {sum_path}, and {sub_path}")
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()