#!/bin/bash
# Experiment 3: Loss function ablation (answers RQ3)
#
# Trains the proposed model (all 6 channels) under 8 different
# loss weight configurations, from single-component to the full combined loss.
#
# Usage:
#   bash scripts/run_experiment3.sh
#
# After all runs complete, open notebooks/07_experiment_3_loss_ablation.ipynb
# to compile results and generate the ablation heatmap.

set -e

CONFIG="configs/experiment_3_loss_ablation.yaml"

# Each entry: "label|dice|sdf|boundary"
RUNS=(
    "dice_only|1.0|0.0|0.0"
    "sdf_only|0.0|1.0|0.0"
    "boundary_only|0.0|0.0|1.0"
    "dice_sdf|0.5|0.5|0.0"
    "dice_boundary|0.5|0.0|0.5"
    "sdf_boundary|0.0|0.5|0.5"
    "equal_weight|0.33|0.33|0.33"
    "proposed_0.4_0.4_0.2|0.4|0.4|0.2"
)

TOTAL=${#RUNS[@]}

for i in "${!RUNS[@]}"; do
    IFS='|' read -r LABEL DICE SDF BOUNDARY <<< "${RUNS[$i]}"
    RUN_NUM=$((i + 1))

    echo ""
    echo "=========================================="
    echo "Experiment 3 - Run $RUN_NUM/$TOTAL"
    echo "Label    : $LABEL"
    echo "dice=$DICE  sdf=$SDF  boundary=$BOUNDARY"
    echo "=========================================="

    python train.py \
        --config "$CONFIG" \
        --loss-dice    "$DICE" \
        --loss-sdf     "$SDF" \
        --loss-boundary "$BOUNDARY"
done

echo ""
echo "=========================================="
echo "Experiment 3 complete. All $TOTAL runs done."
echo "Open notebooks/07_experiment_3_loss_ablation.ipynb to compile results."
echo "=========================================="
