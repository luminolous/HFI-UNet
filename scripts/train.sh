#!/bin/bash
# General-purpose training runner.
#
# Usage:
#   bash scripts/train.sh
#   bash scripts/train.sh configs/experiment_1_ablation.yaml
#   bash scripts/train.sh configs/experiment_1_ablation.yaml --channels 0,1,2
#   bash scripts/train.sh configs/experiment_2_data_efficiency.yaml --data-fraction 0.5
#
# The first argument is the config file path.
# All remaining arguments are forwarded directly to train.py.

set -e

CONFIG="${1:-configs/default.yaml}"
shift 2>/dev/null || true    # consume config arg; remaining args pass through

echo "=========================================="
echo "HFI-UNet Training"
echo "Config : $CONFIG"
echo "Args   : $*"
echo "=========================================="

python train.py --config "$CONFIG" "$@"
