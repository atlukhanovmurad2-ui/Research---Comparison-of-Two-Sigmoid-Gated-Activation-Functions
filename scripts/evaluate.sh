#!/usr/bin/env bash
#SBATCH --job-name=act-eval
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/eval_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Run only after all training/configuration decisions are frozen.
while IFS= read -r -d '' summary; do
  run=$(dirname "$summary")
  [[ -f "$run/test.json" ]] || python -u -m src.evaluate "$run" --device cuda
done < <(find results/runs -name summary.json -print0)
