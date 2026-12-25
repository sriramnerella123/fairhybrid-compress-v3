from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(is_train: bool) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class FairFaceSubsetDataset(Dataset):
    def __init__(
        self,
        hf_ds_dict,
        meta_df: pd.DataFrame,
        indices: np.ndarray,
        transform: transforms.Compose,
        oof_logits: np.ndarray | None = None,
    ) -> None:
        self.hf_ds_dict = hf_ds_dict
        self.sub = meta_df.iloc[indices].reset_index(drop=True)
        self.transform = transform
        self.oof_logits = oof_logits  # aligned with indices order

    def __len__(self) -> int:
        return len(self.sub)

    def __getitem__(self, i: int):
        row = self.sub.iloc[i]
        img = self.hf_ds_dict[row["hf_split"]][int(row["hf_idx"])]["image"].convert("RGB")
        x = self.transform(img)
        y = torch.tensor(float(row["y"]), dtype=torch.float32)
        g = torch.tensor(int(row["race"]), dtype=torch.long)
        if self.oof_logits is not None:
            t_logit = torch.tensor(float(self.oof_logits[i]), dtype=torch.float32)
            return x, y, g, t_logit
        return x, y, g


def load_fairface_bundle(hf_name: str = "HuggingFaceM4/FairFace", hf_config: str = "0.25"):
    hf_ds_dict = load_dataset(hf_name, hf_config)
    meta_df = pd.read_csv("data/fairface_metadata.csv")
    manifest = json.loads(Path("results/split_manifest.json").read_text())
    return hf_ds_dict, meta_df, manifest


def make_group_balanced_sampler(meta_df: pd.DataFrame, indices: np.ndarray) -> WeightedRandomSampler:
    sub = meta_df.iloc[indices]
    g_vals = sub["race"].to_numpy()
    counts = np.bincount(g_vals, minlength=7).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / counts[g_vals]
    return WeightedRandomSampler(weights=torch.from_numpy(weights).double(), num_samples=len(indices), replacement=True)


def make_loader(
    hf_ds_dict,
    meta_df: pd.DataFrame,
    indices: np.ndarray,
    batch_size: int = 64,
    is_train: bool = False,
    balanced: bool = False,
    num_workers: int = 0,
    oof_logits: np.ndarray | None = None,
) -> DataLoader:
    ds = FairFaceSubsetDataset(
        hf_ds_dict, meta_df, indices, transform=get_transforms(is_train), oof_logits=oof_logits
    )
    sampler = make_group_balanced_sampler(meta_df, indices) if (is_train and balanced) else None
    shuffle = is_train and (sampler is None)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )