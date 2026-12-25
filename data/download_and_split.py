import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset

RACE_NAMES = [
    "East Asian", "Indian", "Black", "White",
    "Middle Eastern", "Latino_Hispanic", "Southeast Asian",
]
GENDER_NAMES = ["Male", "Female"]


def stratified_split_5way(strata: np.ndarray, fracs=(0.50, 0.10, 0.05, 0.15, 0.20), seed: int = 42):
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in fracs]
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        rng.shuffle(idx)
        n = len(idx)
        cuts = np.cumsum([int(round(n * f)) for f in fracs[:-1]])
        parts = np.split(idx, cuts)
        for i, p in enumerate(parts):
            buckets[i].append(p)
    return [np.sort(np.concatenate(b)) for b in buckets]


def main():
    cfg = yaml.safe_load(Path("configs/fairface_resnet50_v3.yaml").read_text())
    ds_cfg = cfg["dataset"]
    seed = cfg["seed_split"]

    print(f"Downloading {ds_cfg['hf_name']} ({ds_cfg['hf_config']})...")
    ds_dict = load_dataset(ds_cfg["hf_name"], ds_cfg["hf_config"])

    frames = []
    for split_name in ("train", "validation"):
        meta = ds_dict[split_name].remove_columns(["image"])
        df = meta.to_pandas()
        df["hf_split"] = split_name
        df["hf_idx"] = np.arange(len(df), dtype=np.int64)
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full["global_idx"] = np.arange(len(full), dtype=np.int64)
    full["y"] = (full["age"] >= ds_cfg["binary_age_threshold_idx"]).astype(int)
    full["race_name"] = full["race"].map(lambda i: RACE_NAMES[int(i)])
    full["gender_name"] = full["gender"].map(lambda i: GENDER_NAMES[int(i)])
    full["strata"] = full["race"].astype(int) * 2 + full["y"].astype(int)

    train_idx, audit_idx, quant_idx, val_idx, test_idx = stratified_split_5way(
        full["strata"].to_numpy(), seed=seed
    )

    # Zero-leakage sanity check
    sets = [set(train_idx), set(audit_idx), set(quant_idx), set(val_idx), set(test_idx)]
    assert len(set().union(*sets)) == sum(len(s) for s in sets) == len(full), "Split overlap detected!"

    # Build E2 train indices (5x downsample of 2 pre-declared groups in train ONLY)
    rng = np.random.default_rng(seed)
    down_groups = set(ds_cfg["e2_downsample_groups"])
    keep_frac = float(ds_cfg["e2_keep_fraction"])
    e2_keep = []
    train_df = full.iloc[train_idx]
    for r_name in RACE_NAMES:
        for y_val in (0, 1):
            cell = train_df[(train_df["race_name"] == r_name) & (train_df["y"] == y_val)]["global_idx"].to_numpy()
            if r_name in down_groups:
                k = max(1, int(round(len(cell) * keep_frac)))
                cell = rng.choice(cell, size=k, replace=False)
            e2_keep.append(cell)
    train_e2_idx = np.sort(np.concatenate(e2_keep))

    print(f"\nTotal rows: {len(full)} | Overall y>=30 (age>=30): {full['y'].mean():.3f}")
    split_map = {
        "train_e1": train_idx,
        "train_e2": train_e2_idx,
        "audit_cal": audit_idx,
        "quant_cal": quant_idx,
        "val": val_idx,
        "test": test_idx,
    }

    summary = {}
    for sname, idxs in split_map.items():
        sub = full.iloc[idxs]
        ct = pd.crosstab(sub["race_name"], sub["y"]).reindex(index=RACE_NAMES, columns=[0, 1], fill_value=0)
        summary[sname] = {
            "total": int(len(idxs)),
            "by_race_y": {r: [int(ct.loc[r, 0]), int(ct.loc[r, 1])] for r in RACE_NAMES},
        }
        print(f"\n=== {sname} (n={len(idxs)}) ===")
        print(ct.assign(min_cell=ct.min(axis=1)))

    print("\n=== Intersectional Check (val): Race x Gender min(n0, n1) ===")
    val_sub = full.iloc[val_idx]
    ig = pd.crosstab([val_sub["race_name"], val_sub["gender_name"]], val_sub["y"])
    print(ig.assign(min_cell=ig.min(axis=1)))

    Path("data").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    full.to_csv("data/fairface_metadata.csv", index=False)

    manifest_payload = {
        "dataset": ds_cfg["hf_name"],
        "config": ds_cfg["hf_config"],
        "seed": seed,
        "counts": summary,
        "indices": {k: v.tolist() for k, v in split_map.items()},
    }
    raw_bytes = json.dumps(manifest_payload["indices"], sort_keys=True).encode("utf-8")
    manifest_payload["indices_sha256"] = hashlib.sha256(raw_bytes).hexdigest()

    Path("results/split_manifest.json").write_text(json.dumps(manifest_payload, indent=2))
    print(f"\nSaved results/split_manifest.json | SHA-256: {manifest_payload['indices_sha256'][:16]}...")


if __name__ == "__main__":
    main()