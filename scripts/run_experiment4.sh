#!/bin/bash
# Experiment 4: Channel Ablation (answers RQ4)
#
# Progressively adds Hessian channels [0] -> [0,1] -> ... -> [0..5], 6 configs x 5 seeds.
# Runs all experiments automatically via run.py.
#
# Usage:
#   bash scripts/run_experiment4.sh
#
# Results: outputs/exp4_channel_ablation/
# Notebook: notebooks/08_experiment_4_channel_ablation.ipynb

set -e

python run.py --config configs/experiment_4_channel_ablation.yaml
