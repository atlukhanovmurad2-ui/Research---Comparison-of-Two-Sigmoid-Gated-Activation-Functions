"""Summarize completed runs and plot mean curves and layer-wise gradients."""
import argparse
import csv
import json
import statistics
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
        row = dict(dataset=c["dataset"], architecture=c["architecture"], activation=c["activation"],
                   seed=c["seed"], best_epoch=s["best_epoch"], val_accuracy=s["best_val_accuracy"],
                   generalization_gap=float(b["generalization_gap"]),
                   test_accuracy=test.get("test_accuracy"), test_loss=test.get("test_loss"),
                   training_hours=s["training_seconds"]/3600)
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
                   seeds=";".join(str(r["seed"]) for r in group))
        for metric in ("val_accuracy", "test_accuracy", "test_loss", "generalization_gap", "best_epoch", "training_hours"):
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
