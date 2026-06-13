#!/bin/bash
# Experiment 1: Architecture Ablation (answers RQ1)
#
# Compares 4 configurations: baseline-gray, baseline-RGB, SDF-only, proposed 6ch.
# Runs all experiments x 5 seeds automatically via run.py.
#
# Usage:
#   bash scripts/run_experiment1.sh
#
# Results: outputs/exp1_architecture/
# Notebook: notebooks/05_experiment_1_architecture.ipynb

set -e

python run.py --config configs/experiment_1_architecture.yaml
