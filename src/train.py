import argparse
import os
import time
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from .activations import ACTIVATIONS
from .models.resnet import build_model
from .metrics import EpochMeter, GradientMeter, evaluate
from .schedule import epoch_lr, gradient_batch_indices
from .utils import seed_all, rng_state, restore_rng, atomic_save, write_csv, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    p.add_argument("--architecture", choices=["resnet20", "resnet56"], default="resnet20")
    p.add_argument("--activation", choices=ACTIVATIONS, default="relu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--subset-size", type=int)
    p.add_argument("--synthetic", action="store_true", help="Offline smoke test, not research")
    for key in ("epochs", "batch_size", "num_workers", "split_seed", "gradient_samples", "warmup_epochs"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("lr", "min_lr", "warmup_lr", "momentum", "weight_decay"):
        p.add_argument("--" + key.replace("_", "-"), type=float)
    p.add_argument("--data-dir")
    p.add_argument("--output-dir")
    args = vars(p.parse_args())
    config = yaml.safe_load(Path(args.pop("config")).read_text())
    config.update({k: v for k, v in args.items() if v is not None})
    return config


def make_loaders(c):
    if c["synthetic"]:
        g = torch.Generator().manual_seed(c["split_seed"])
        classes = 10 if c["dataset"] == "cifar10" else 100
        def dataset(n):
            return TensorDataset(torch.randn(n, 3, 32, 32, generator=g),
                                 torch.randint(classes, (n,), generator=g))
        train, val = dataset(32), dataset(16)
        loader = DataLoader(train, batch_size=c["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(c["seed"]))
        return loader, DataLoader(val, batch_size=c["batch_size"]), DataLoader(train, batch_size=c["batch_size"]), classes
    from .data import get_dataloaders
    train, val, _, classes = get_dataloaders(
        dataset_name=c["dataset"], data_dir=c["data_dir"],
        batch_size=c["batch_size"], num_workers=c["num_workers"],
        seed=c["split_seed"], subset_size=c.get("subset_size"))
    
    # Preserve the common split; change only shuffling/augmentation seed per run.
    train.generator.manual_seed(c["seed"])
    # Evaluate clean training data using the validation dataset's transforms.
    clean_train = Subset(val.dataset.dataset, train.dataset.indices)
    clean_loader = DataLoader(clean_train, batch_size=c["batch_size"],
                              num_workers=c["num_workers"], shuffle=False,
                              pin_memory=train.pin_memory)
    return train, val, clean_loader, classes


def main():
    c = parse_args()
    if min(c["epochs"], c["batch_size"], c["gradient_samples"]) < 1:
        raise ValueError("epochs, batch size and gradient sample count must be positive")
    if c["warmup_epochs"] < 0 or not 0 <= c["min_lr"] <= c["lr"] or not 0 <= c["warmup_lr"] <= c["lr"]:
        raise ValueError("Invalid learning rate schedule")
    if c.get("subset_size") is not None and c["subset_size"] < 1:
        raise ValueError("subset-size must be positive")
    debug = c["synthetic"] or c.get("subset_size") is not None
    if not debug and c["warmup_epochs"] >= c["epochs"]:
        raise ValueError("Full training requires epochs greater than warm-up epochs")
    c["debug"] = debug
    root = Path(c["output_dir"]) / ("debug" if debug else "runs")
    run = root / c["dataset"] / c["architecture"] / c["activation"] / f"seed_{c['seed']}"
    run.mkdir(parents=True, exist_ok=True)
    resume = c.pop("resume")
    latest = run / "last.pt"
    if latest.exists() and not resume:
        raise FileExistsError(f"{latest} exists; use --resume or a different output directory")
    if resume and not latest.exists():
        raise FileNotFoundError(latest)
    seed_all(c["seed"], c["deterministic"])
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if c["device"] == "auto" else c["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; check PyTorch and allocation")
    train, val, clean_train, classes = make_loaders(c)
    model = build_model(c["architecture"], classes, c["activation"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=c["lr"], momentum=c["momentum"],
                                weight_decay=c["weight_decay"])
    start, best, best_epoch = 1, -1., 0
    history, gradients = [], []
    elapsed = 0.
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["config"] != c:
            raise ValueError("Resume requires exactly the original configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], train.generator)
        start = state["epoch"] + 1
        best, best_epoch = state["best"], state["best_epoch"]
        history, gradients, elapsed = state["history"], state["gradients"], state["elapsed"]
        # Recover best checkpoint if interrupted between atomic saves.
        if state["epoch"] == best_epoch:
            atomic_save({"model": state["model"], "epoch": best_epoch, "config": c}, run / "best.pt")
    # Older checkpoints have no CUDA timings; retain missing values, not zeros.
    for row in history:
        row.setdefault("gpu_compute_seconds", None)
    write_json(c, run / "config.json")
    if not (run / "environment.json").exists():
        write_json(dict(torch=torch.__version__, cuda=torch.version.cuda, device=str(device),
                        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        parameters=sum(p.numel() for p in model.parameters())),
                   run / "environment.json")
    for epoch in range(start, c["epochs"] + 1):
        tick = time.perf_counter()
        model.train()
        meter, gm = EpochMeter(), GradientMeter(model)
        lr = epoch_lr(epoch, c["epochs"], c["lr"], c["min_lr"], c["warmup_epochs"], c["warmup_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        sample_indices = gradient_batch_indices(len(train), c["gradient_samples"])
        gpu_events = []
        for i, (x, y) in enumerate(train):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                begin, backward_end, step_begin, step_end = (
                    torch.cuda.Event(enable_timing=True) for _ in range(4))
                begin.record()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if device.type == "cuda":
                backward_end.record()
            if i in sample_indices:
                gm.update()
            if device.type == "cuda":
                step_begin.record()
            optimizer.step()
            if device.type == "cuda":
                step_end.record()
                gpu_events.append((begin, backward_end, step_begin, step_end))
            meter.update(logits, y, loss)
        gpu_compute_seconds = None
        if gpu_events:
            torch.cuda.synchronize(device)
            gpu_compute_seconds = sum(
                a.elapsed_time(b) + c_.elapsed_time(d)
                for a, b, c_, d in gpu_events
            ) / 1000
        tr = meter.result()
        va = evaluate(model, val, device, criterion)
        clean = evaluate(model, clean_train, device, criterion)
        seconds = time.perf_counter() - tick
        elapsed += seconds
        history.append(dict(epoch=epoch, lr=lr, train_loss=tr["loss"],
                            train_accuracy=tr["accuracy"], clean_train_loss=clean["loss"],
                            clean_train_accuracy=clean["accuracy"], val_loss=va["loss"],
                            val_accuracy=va["accuracy"], generalization_gap=clean["accuracy"]-va["accuracy"],
                            seconds=seconds, gpu_compute_seconds=gpu_compute_seconds))
        gradients.extend(gm.result(epoch))
        improved = va["accuracy"] > best
        if improved:
            best, best_epoch = va["accuracy"], epoch
        state = dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=rng_state(train.generator), config=c,
                     best=best, best_epoch=best_epoch, history=history, gradients=gradients, elapsed=elapsed)
        atomic_save(state, latest)
        if improved:
            atomic_save(dict(model=model.state_dict(), epoch=epoch, config=c), run / "best.pt")
        write_csv(history, run / "history.csv")
        write_csv(gradients, run / "gradients.csv")
        print(f"epoch {epoch:3d}/{c['epochs']} train={tr['accuracy']:.4f} val={va['accuracy']:.4f} time={seconds:.1f}s", flush=True)
    write_csv(history, run / "history.csv")
    write_csv(gradients, run / "gradients.csv")
    gpu_times = [r.get("gpu_compute_seconds") for r in history]
    gpu_total = sum(gpu_times) if gpu_times and all(t is not None for t in gpu_times) else None
    write_json(dict(gpu_compute_seconds=gpu_total,
                    gpu_timed_epochs=sum(t is not None for t in gpu_times),
                    best_epoch=best_epoch, best_val_accuracy=best, training_seconds=elapsed,
                    completed_epochs=len(history), debug=debug), run / "summary.json")
    print(f"Finished: {run}", flush=True)


if __name__ == "__main__":
    main()
