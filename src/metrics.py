import math
from collections import defaultdict
import torch
from torch import nn


class EpochMeter:
    def __init__(self):
        self.loss = self.correct = self.total = 0

    def update(self, logits, targets, loss):
        n = targets.numel()
        self.loss += loss.detach().item() * n
        self.correct += (logits.detach().argmax(1) == targets).sum().item()
        self.total += n

    def result(self):
        if not self.total:
            raise ValueError("Empty dataloader")
        return {"loss": self.loss / self.total, "accuracy": self.correct / self.total}


class GradientMeter:
    """Mean of minibatch Frobenius norms, measured before optimizer.step()."""
    def __init__(self, model):
        self.layers = [(name, m.weight) for name, m in model.named_modules()
                       if isinstance(m, (nn.Conv2d, nn.Linear))]
        self.values = defaultdict(list)

    @torch.no_grad()
    def update(self):
        # One device-to-host synchronization for the vector of sampled norms.
        active = [(name, p) for name, p in self.layers if p.grad is not None]
        if not active:
            return
        norms = torch.stack([p.grad.detach().float().norm() for _, p in active]).cpu().tolist()
        for (name, p), norm in zip(active, norms):
            self.values[name].append(norm)

    def result(self, epoch):
        rows = []
        for index, (name, p) in enumerate(self.layers):
            vals = self.values[name]
            if vals:
                norm = sum(vals) / len(vals)
                rows.append(dict(epoch=epoch, layer_index=index, layer=name,
                                 parameters=p.numel(), samples=len(vals),
                                 frobenius=norm, normalized=norm/math.sqrt(p.numel())))
        return rows


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    meter = EpochMeter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        meter.update(logits, y, criterion(logits, y))
    return meter.result()
