"""Generate one job per configuration/seed, in seed-major order."""
import argparse
import itertools
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
p.add_argument("--output", type=Path, default=Path("experiments.tsv"))
a = p.parse_args()
rows = list(itertools.product(a.seeds, ("cifar10", "cifar100"),
                              ("resnet20", "resnet56"),
                              ("relu", "gated_tanh", "gated_erf", "tanh", "sigmoid")))
a.output.write_text("".join(f"{ds}\t{arch}\t{act}\t{seed}\n" for seed, ds, arch, act in rows))
print(f"{len(rows)} configurations. Submit one job: sbatch scripts/train.sh {a.output} 0")
print(f"Or, if the team queue is empty: sbatch --array=0-{min(7,len(rows)-1)}%1 train.sh {a.output}")
print("Wait for jobs to finish before submitting more; maximum 8 running + pending per team.")
