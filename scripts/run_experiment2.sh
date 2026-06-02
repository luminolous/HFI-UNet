#!/bin/bash
# Experiment 2: Data efficiency study (answers RQ2)
#
# Trains both the baseline (Ch1 only) and the proposed method (all 6 channels)
# at four training data fractions: 25%, 50%, 75%, and 100%.
# That gives 8 total runs.
#
# Usage:
#   bash scripts/run_experiment2.sh
#
# After all runs complete, open notebooks/06_experiment_2_data_efficiency.ipynb
# to plot the AJI vs data-fraction curves for both methods.

set -e

CONFIG="configs/experiment_2_data_efficiency.yaml"

FRACTIONS=(0.25 0.50 0.75 1.00)

# Methods: "label|channels"
METHODS=(
    "baseline_grayscale|0"
    "proposed_6ch|0,1,2,3,4,5"
)

TOTAL=$(( ${#FRACTIONS[@]} * ${#METHODS[@]} ))
RUN_NUM=0

for FRAC in "${FRACTIONS[@]}"; do
    for METHOD_ENTRY in "${METHODS[@]}"; do
        IFS='|' read -r LABEL CHANNELS <<< "$METHOD_ENTRY"
        RUN_NUM=$((RUN_NUM + 1))

        echo ""
        echo "=========================================="
        echo "Experiment 2 - Run $RUN_NUM/$TOTAL"
        echo "Method  : $LABEL"
        echo "Fraction: $FRAC"
        echo "Channels: [$CHANNELS]"
        echo "=========================================="

        python train.py \
            --config "$CONFIG" \
            --channels "$CHANNELS" \
            --data-fraction "$FRAC"
    done
done

echo ""
echo "=========================================="
echo "Experiment 2 complete. All $TOTAL runs done."
echo "Open notebooks/06_experiment_2_data_efficiency.ipynb to compile results."
echo "=========================================="
