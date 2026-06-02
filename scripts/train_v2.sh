#!/bin/bash
# train_v2.sh - Script to kick off YOLOv8m (v2) training

# Ensure conda is initialized for this script
source ~/miniconda3/etc/profile.d/conda.sh

# Activate the environment
conda activate mldl

# Run the training script in the background using nohup
echo "Starting v2 training in the background. Logs will be saved to train_v2_logs.txt"
nohup python -u src/train.py --train-config configs/train_config_v2.yaml > train_v2_logs.txt 2>&1 &
