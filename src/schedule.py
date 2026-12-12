"""Epoch-wise linear warm-up and cosine annealing, without PyTorch dependencies."""
import math


def epoch_lr(epoch, epochs, peak_lr, min_lr, warmup_epochs, warmup_lr):
    """Epoch 1 starts at warmup_lr, epoch 5 reaches peak_lr, epoch 100 reaches min_lr."""
    if not 1 <= epoch <= epochs:
        raise ValueError("Epoch outside training schedule")
    if warmup_epochs == 1 and epoch == 1:
        return peak_lr
    if warmup_epochs > 1 and epoch <= warmup_epochs:
        return warmup_lr + (peak_lr - warmup_lr) * (epoch - 1) / (warmup_epochs - 1)
    # An optional zero-warmup schedule starts at peak on the first epoch.
    start = max(1, warmup_epochs)
    progress = (epoch - start) / max(1, epochs - start)
    return min_lr + (peak_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2


def gradient_batch_indices(n_batches, samples):
    """Evenly spread samples, including first and last batch where possible."""
    if min(n_batches, samples) < 1:
        raise ValueError("Positive batch/sample counts required")
    k = min(n_batches, samples)
    if k == 1:
        return {0}
    return {i * (n_batches - 1) // (k - 1) for i in range(k)}
