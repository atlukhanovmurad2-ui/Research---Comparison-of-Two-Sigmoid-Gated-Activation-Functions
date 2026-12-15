#!/usr/bin/env bash
#SBATCH --job-name=act-research
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
MANIFEST="${1:-experiments.tsv}"
INDEX="${SLURM_ARRAY_TASK_ID:-${2:-0}}"
[[ "$INDEX" =~ ^[0-9]+$ ]] || { echo "Invalid index"; exit 1; }
ROW=$(sed -n "$(($INDEX+1))p" "$MANIFEST")
IFS=$'\t' read -r DATASET ARCH ACT SEED <<< "$ROW"
[[ -n "$SEED" ]] || { echo "Missing manifest row"; exit 1; }
export OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
RUN="results/runs/$DATASET/$ARCH/$ACT/seed_$SEED"
RESUME=()
[[ ! -f "$RUN/last.pt" ]] || RESUME=(--resume)
python -u -m src.train --dataset "$DATASET" --architecture "$ARCH" --activation "$ACT" \
  --seed "$SEED" --device cuda "${RESUME[@]}"
