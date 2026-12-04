from pathlib import Path
from typing import List, Tuple
import numpy as np
from torchvision import datasets


DATASET_CONFIGS = {
    "cifar10": (datasets.CIFAR10, 10, 500),
    "cifar100": (datasets.CIFAR100, 100, 50),
}


def make_stratified_split(
    targets: List[int],
    num_classes: int,
    val_per_class: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    targets_np = np.asarray(targets)

    train_indices = []
    val_indices = []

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
    
    train_images = data_uint8[train_indices].astype(np.float32) / 255.0
    mean = train_images.mean(axis=(0, 1, 2), dtype=np.float64).tolist()
    std = train_images.std(axis=(0, 1, 2), dtype=np.float64).tolist()
    return [round(m, 6) for m in mean], [round(s, 6) for s in std]


if __name__ == "__main__":
    data_dir = Path("./data")

    for name in ("cifar10", "cifar100"):
        dataset_cls, num_classes, val_per_class = DATASET_CONFIGS[name]

        raw_train = dataset_cls(root=str(data_dir), train=True, download=True)
        raw_test = dataset_cls(root=str(data_dir), train=False, download=True)

        train_idx, val_idx = make_stratified_split(
            targets=raw_train.targets,
            num_classes=num_classes,
            val_per_class=val_per_class,
            seed=42,
        )
        mean, std = compute_train_stats(raw_train.data, train_idx)

        overlap = set(train_idx).intersection(set(val_idx))
        val_targets = np.asarray(raw_train.targets)[val_idx]
        counts_per_class = np.bincount(val_targets, minlength=num_classes)

        print(f"=== {name.upper()} ===")
        print(f"Sample size \n Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(raw_test)}")
        print(f"Intersection of Train и Val: {len(overlap)} ") #should be zero
        print(f"Number of picture for class in Val: min={counts_per_class.min()}, max={counts_per_class.max()}")
        print(f"Train RGB mean: {mean}")
        print(f"Train RGB std:  {std}\n")