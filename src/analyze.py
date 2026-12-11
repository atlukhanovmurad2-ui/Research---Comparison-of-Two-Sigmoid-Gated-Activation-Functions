"""Summarize completed runs and plot mean curves and layer-wise gradients."""
import argparse
import csv
import json
import statistics
from itertools import accumulate
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .utils import write_csv


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def avg(values):
    return statistics.mean(values)


def sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/runs"))
    p.add_argument("--output", type=Path, default=Path("results/analysis"))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    runs, groups, plots = [], defaultdict(list), defaultdict(list)
    for path in sorted(a.root.glob("*/*/*/seed_*/summary.json")):
        run = path.parent
        c = json.loads((run / "config.json").read_text())
        s = json.loads(path.read_text())
        if c["debug"] or s["completed_epochs"] != c["epochs"]:
            continue
        h = rows(run / "history.csv")
        b = next(r for r in h if int(r["epoch"]) == s["best_epoch"])
        test = json.loads((run / "test.json").read_text()) if (run / "test.json").exists() else {}
        if test and test["epoch"] != s["best_epoch"]:
            raise ValueError(f"Test checkpoint mismatch: {run}")
        gpu_times = [float(r["gpu_compute_seconds"]) for r in h if r.get("gpu_compute_seconds")]
        gpu_complete = len(gpu_times) == len(h) and bool(h)
        row = dict(gpu_compute_hours=sum(gpu_times)/3600 if gpu_complete else None,
                   mean_gpu_epoch_seconds=avg(gpu_times) if gpu_complete else None,
                   dataset=c["dataset"], architecture=c["architecture"], activation=c["activation"],
                   seed=c["seed"], best_epoch=s["best_epoch"], val_accuracy=s["best_val_accuracy"],
                   generalization_gap=float(b["generalization_gap"]),
                   test_accuracy=test.get("test_accuracy"), test_loss=test.get("test_loss"),
                   training_hours=s["training_seconds"]/3600,
                   mean_epoch_seconds=avg([float(r["seconds"]) for r in h]))
        runs.append(row)
        key = (c["dataset"], c["architecture"], c["activation"])
        groups[key].append(row)
        plots[key[:2]].append((c["activation"], h, rows(run / "gradients.csv"), s["best_epoch"]))
    if not runs:
        raise SystemExit("No completed research runs found")
    write_csv(runs, a.output / "per_run.csv")
    summary = []
    for key, group in sorted(groups.items()):
        out = dict(zip(("dataset", "architecture", "activation"), key))
        out.update(n_runs=len(group), n_tested=sum(r["test_accuracy"] is not None for r in group),
                   n_gpu_timed=sum(r["gpu_compute_hours"] is not None for r in group),
                   seeds=";".join(str(r["seed"]) for r in group))
        for metric in ("val_accuracy", "test_accuracy", "test_loss", "generalization_gap", "best_epoch", "training_hours", "mean_epoch_seconds", "gpu_compute_hours", "mean_gpu_epoch_seconds"):
            values = [r[metric] for r in group if r[metric] is not None]
            out[metric + "_mean"] = avg(values) if values else None
            out[metric + "_sd"] = sd(values)
        summary.append(out)
    write_csv(summary, a.output / "summary.csv")
    for (ds, arch), series in plots.items():
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for activation in sorted({s[0] for s in series}):
            selected = [s for s in series if s[0] == activation]
            for ax, metric in zip(axes.flat, ("train_loss", "val_loss", "train_accuracy", "val_accuracy", "clean_train_accuracy", "generalization_gap")):
                by_epoch = defaultdict(list)
                for _, h, _, _ in selected:
                    for row in h:
                        by_epoch[int(row["epoch"])].append(float(row[metric]))
                x = sorted(by_epoch)
                y = [avg(by_epoch[e]) for e in x]
                line, = ax.plot(x, y, label=activation)
                if len(selected) > 1:
                    d = [sd(by_epoch[e]) or 0 for e in x]
                    ax.fill_between(x, [m-v for m,v in zip(y,d)], [m+v for m,v in zip(y,d)],
                                    color=line.get_color(), alpha=.12)
                ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
        axes[0,0].legend()
        fig.suptitle(f"{ds} / {arch}: mean ± sample SD")
        fig.tight_layout()
        fig.savefig(a.output / f"{ds}_{arch}_curves.png", dpi=160)
        plt.close(fig)
        
        # Timing comparisons use completed runs and the existing epoch timers.
        timing = [r for r in summary if r["dataset"] == ds and r["architecture"] == arch]
        names = [r["activation"] for r in timing]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, metric, scale, ylabel in (
            (axes[0], "training_hours", 60, "Total training time (min)"),
            (axes[1], "mean_epoch_seconds", 1, "Mean epoch duration (s)"),
        ):
            means = [r[metric + "_mean"] * scale for r in timing]
            ax.bar(names, means)
            for i, r in enumerate(timing):
                if r[metric + "_sd"] is not None:
                    ax.errorbar(i, means[i], yerr=r[metric + "_sd"] * scale,
                                fmt="none", color="black", capsize=4)
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=25)
        fig.suptitle(f"{ds} / {arch}: mean ± sample SD (when available)")
        fig.tight_layout()
        fig.savefig(a.output / f"{ds}_{arch}_training_time.png", dpi=160)
        plt.close(fig)

        # Only fully CUDA-timed runs contribute to GPU comparisons.
        gpu_timing = [r for r in timing if r["n_gpu_timed"]]
        if gpu_timing:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for ax, metric, scale, ylabel in (
                (axes[0], "gpu_compute_hours", 60, "Total GPU step time (min)"),
                (axes[1], "mean_gpu_epoch_seconds", 1, "GPU step time per epoch (s)"),
            ):
                labels = [f"{r['activation']} (n={r['n_gpu_timed']})" for r in gpu_timing]
                means = [r[metric + "_mean"] * scale for r in gpu_timing]
                ax.bar(labels, means)
                for i, r in enumerate(gpu_timing):
                    if r[metric + "_sd"] is not None:
                        ax.errorbar(i, means[i], yerr=r[metric + "_sd"] * scale,
                                    fmt="none", color="black", capsize=4)
                ax.set_ylabel(ylabel)
                ax.tick_params(axis="x", rotation=25)
            fig.suptitle(f"{ds} / {arch}: CUDA event timing")
            fig.tight_layout()
            fig.savefig(a.output / f"{ds}_{arch}_gpu_compute_time.png", dpi=160)
            plt.close(fig)

        # Plot each seed on its own actual time axis; no extrapolation or
        # averaging of accuracy at mismatched elapsed times.
        fig, ax = plt.subplots(figsize=(8, 5))
        for i, activation in enumerate(names):
            selected = [h for act, h, _, _ in series if act == activation]
            for j, h in enumerate(selected):
                h = sorted(h, key=lambda r: int(r["epoch"]))
                minutes = list(accumulate(float(r["seconds"])/60 for r in h))
                ax.plot(minutes, [100*float(r["val_accuracy"]) for r in h],
                        color=f"C{i % 10}", alpha=.65,
                        label=activation if j == 0 else None)
        ax.set(xlabel="Cumulative logged epoch time (min)", ylabel="Validation accuracy (%)",
               title=f"{ds} / {arch}: individual seed curves")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.output / f"{ds}_{arch}_accuracy_vs_time.png", dpi=160)
        plt.close(fig)

        # Use paired timing and test accuracy from the same evaluated runs.
        tested = [r for r in runs if r["dataset"] == ds and r["architecture"] == arch
                  and r["test_accuracy"] is not None]
        if tested:
            fig, ax = plt.subplots(figsize=(8, 5))
            for i, activation in enumerate(names):
                selected = [r for r in tested if r["activation"] == activation]
                if not selected:
                    continue
                x = [60*r["training_hours"] for r in selected]
                y = [100*r["test_accuracy"] for r in selected]
                color = f"C{i % 10}"
                ax.scatter(x, y, color=color, alpha=.35)
                ax.errorbar(avg(x), avg(y), xerr=sd(x), yerr=sd(y), fmt="o",
                            color=color, capsize=4, label=activation)
            ax.set(xlabel="Total logged training time (min)", ylabel="Test accuracy (%)",
                   title=f"{ds} / {arch}: accuracy–time trade-off")
            ax.legend()
            fig.tight_layout()
            fig.savefig(a.output / f"{ds}_{arch}_accuracy_time_tradeoff.png", dpi=160)
            plt.close(fig)

        # Compare gradients at common epochs (not different best epochs).
        common = set.intersection(*(set(int(r["epoch"]) for r in g) for _, _, g, _ in series))
        if common:
            chosen = sorted({min(common), max(common)})
            fig, axes = plt.subplots(len(chosen), 2, figsize=(12, 4*len(chosen)), squeeze=False)
            for idx, epoch in enumerate(chosen):
                for col, metric in enumerate(("frobenius", "normalized")):
                    ax = axes[idx,col]
                    for activation in sorted({s[0] for s in series}):
                        layer_values = defaultdict(list)
                        for act, _, g, _ in series:
                            if act == activation:
                                for r in g:
                                    if int(r["epoch"]) == epoch:
                                        layer_values[int(r["layer_index"])].append(float(r[metric]))
                        x = sorted(layer_values)
                        y = [max(avg(layer_values[i]), 1e-30) for i in x]
                        ax.plot(x, y, label=activation)
                    ax.set(xlabel="Conv/linear layer index", ylabel=metric, title=f"Epoch {epoch}", yscale="log")
            axes[0,0].legend()
            fig.tight_layout()
            fig.savefig(a.output / f"{ds}_{arch}_gradients.png", dpi=160)
            plt.close(fig)
    print(f"Analyzed {len(runs)} runs; logged training hours = {sum(r['training_hours'] for r in runs):.2f}")


if __name__ == "__main__":
    main()
