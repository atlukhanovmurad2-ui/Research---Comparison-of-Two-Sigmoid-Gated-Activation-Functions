
#!/bin/bash
set -euo pipefail

cd ~/activation_research
source ~/venv/bin/activate

MANIFEST="experiments.tsv"
TOTAL=$(wc -l < "$MANIFEST")
START=${1:-0}
BATCH=8

for ((i=START; i<TOTAL; i+=BATCH)); do
    END=$((i+BATCH-1))

    if ((END >= TOTAL)); then
        END=$((TOTAL-1))
    fi

    while [[ -n "$(squeue -h -u "$USER")" ]]; do
        sleep 60
    done

    echo "$(date): Submitting experiments $i-$END"

    sbatch --array="$i-$END%1" scripts/train.sh "$MANIFEST"

    sleep 60
done

while [[ -n "$(squeue -h -u "$USER")" ]]; do
    sleep 60
done

echo "$(date): All submitted jobs have finished."
