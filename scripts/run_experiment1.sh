#!/bin/bash
# Experiment 1: Channel ablation study (answers RQ1)
#
# Trains 6 progressively richer channel configurations and one baseline,
# each using the same architecture and training settings.
#
# Usage:
#   bash scripts/run_experiment1.sh
#
# Outputs are saved to outputs/checkpoints/ with the run label as suffix.
# After all runs complete, open notebooks/05_experiment_1_ablation.ipynb
# to collect results and generate comparison plots.

set -e

CONFIG="configs/experiment_1_ablation.yaml"

# Each entry: "label|channel_indices"
RUNS=(
    "baseline_grayscale|0"
    "hessian_2ch|0,1"
    "hessian_3ch_saddle|0,1,2"
    "hessian_4ch|0,1,2,3"
    "hessian_5ch|0,1,2,3,4"
    "hessian_6ch_proposed|0,1,2,3,4,5"
)

TOTAL=${#RUNS[@]}

for i in "${!RUNS[@]}"; do
    IFS='|' read -r LABEL CHANNELS <<< "${RUNS[$i]}"
    RUN_NUM=$((i + 1))

    echo ""
    echo "=========================================="
    echo "Experiment 1 - Run $RUN_NUM/$TOTAL"
    echo "Label   : $LABEL"
    echo "Channels: [$CHANNELS]"
    echo "=========================================="

    python train.py \
        --config "$CONFIG" \
        --channels "$CHANNELS"
done

echo ""
echo "=========================================="
echo "Experiment 1 complete. All $TOTAL runs done."
echo "=========================================="
