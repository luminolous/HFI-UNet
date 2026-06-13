#!/bin/bash
# Experiment 3: Loss Function Ablation (answers RQ3)
#
# Tests 8 loss weight combinations on proposed 6ch multihead x 5 seeds = 40 runs.
# Runs all experiments automatically via run.py.
#
# Usage:
#   bash scripts/run_experiment3.sh
#
# Results: outputs/exp3_loss_ablation/
# Notebook: notebooks/07_experiment_3_loss_ablation.ipynb

set -e

python run.py --config configs/experiment_3_loss_ablation.yaml
