#!/bin/bash
# Experiment 2: Data Efficiency Study (answers RQ2)
#
# Trains baseline-RGB and proposed 6ch at 4 data fractions x 5 seeds = 40 runs.
# Runs all experiments automatically via run.py.
#
# Usage:
#   bash scripts/run_experiment2.sh
#
# Results: outputs/exp2_data_efficiency/
# Notebook: notebooks/06_experiment_2_data_efficiency.ipynb

set -e

python run.py --config configs/experiment_2_data_efficiency.yaml
