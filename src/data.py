import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATASET_CONFIGS = {
    "cifar10": (datasets.CIFAR10, 10, 500),
    "cifar100": (datasets.CIFAR100, 100, 50),
}


def _seed_worker(worker_id: int) -> None:
    """Fixes the seed inside DataLoader for augmentations"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_stratified_split(
    targets: List[int],
    num_classes: int,
    val_per_class: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Divides 50000 training indexes to balanced 45000 train and 5000 validation strictly equally for each class with a fixed seed."""
    rng = np.random.default_rng(seed)
    targets_np = np.asarray(targets)

    train_indices, val_indices = [], []
    for cls in range(num_classes):
        cls_indices = np.where(targets_np == cls)[0]
        rng.shuffle(cls_indices)
        val_indices.extend(cls_indices[:val_per_class])
        train_indices.extend(cls_indices[val_per_class:])

    train_indices = np.asarray(train_indices, dtype=np.int64)
    val_indices = np.asarray(val_indices, dtype=np.int64)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def compute_train_stats(
    data_uint8: np.ndarray,
    train_indices: np.ndarray,
) -> Tuple[List[float], List[float]]:
    """ Calculates the mean and standard deviation of RGB channels
    exclusively on 45000 images from train (without leakage from val and test)"""
    train_images = data_uint8[train_indices].astype(np.float32) / 255.0
    mean = train_images.mean(axis=(0, 1, 2), dtype=np.float64).tolist()
    std = train_images.std(axis=(0, 1, 2), dtype=np.float64).tolist()
    return [round(m, 6) for m in mean], [round(s, 6) for s in std]


def get_dataloaders(
    dataset_name: str = "cifar10",
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: Optional[int] = None,
    seed: int = 42,
    subset_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, int]:
    """Returns (train_loader, val_loader, test_loader, num_classes)
    The subset_size parameter (for example, 128) enables the pipeline quick debugging mode.
    """
    name = dataset_name.lower()
    if name not in DATASET_CONFIGS:
        raise ValueError(
            f"Неизвестный датасет '{dataset_name}'. Доступны: {list(DATASET_CONFIGS)}."
        )

    dataset_cls, num_classes, val_per_class = DATASET_CONFIGS[name]
    root = Path(data_dir)

    raw_train = dataset_cls(root=str(root), train=True, download=True)
    train_idx, val_idx = make_stratified_split(
        targets=raw_train.targets,
        num_classes=num_classes,
        val_per_class=val_per_class,
        seed=seed,
    )
    mean, std = compute_train_stats(raw_train.data, train_idx)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_base = dataset_cls(
        root=str(root), train=True, download=False, transform=train_transform
    )
    val_base = dataset_cls(
        root=str(root), train=True, download=False, transform=eval_transform
    )
    test_set = dataset_cls(
        root=str(root), train=False, download=True, transform=eval_transform
    )

    if subset_size is not None:
        train_idx = train_idx[:subset_size]
        val_idx = val_idx[: min(subset_size, len(val_idx))]

    train_set = Subset(train_base, train_idx.tolist())
    val_set = Subset(val_base, val_idx.tolist())

    workers = (0 if os.name == "nt" else 2) if num_workers is None else num_workers
    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
        worker_init_fn=_seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, num_classes


if __name__ == "__main__":
    for ds in ("cifar10", "cifar100"):
        cls, n_cls, val_pc = DATASET_CONFIGS[ds]
        raw = cls(root="./data", train=True, download=True)
        tr_idx, va_idx = make_stratified_split(raw.targets, n_cls, val_pc, seed=42)
        overlap = len(set(tr_idx).intersection(set(va_idx)))
        counts = np.bincount(np.asarray(raw.targets)[va_idx], minlength=n_cls)

        tr_loader, va_loader, te_loader, _ = get_dataloaders(ds, batch_size=128, seed=42)
        images, labels = next(iter(tr_loader))

        print(
            f"[{ds.upper()}] classes={n_cls} | "
            f"split={len(tr_loader.dataset)}/{len(va_loader.dataset)}/{len(te_loader.dataset)} | "
            f"overlap={overlap} | val_per_class={counts.min()}..{counts.max()} | "
            f"batch={tuple(images.shape)}"
        )

    tiny_tr, tiny_va, _, _ = get_dataloaders("cifar10", batch_size=32, subset_size=128)
    print(f"[TINY SUBSET] train={len(tiny_tr.dataset)}, val={len(tiny_va.dataset)}")