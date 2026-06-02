#!/bin/bash
# train_v3.sh - Script to kick off YOLOv8l (v3) training

# Ensure conda is initialized for this script
source ~/miniconda3/etc/profile.d/conda.sh

# Activate the environment
conda activate mldl

# Run the training script in the background using nohup
echo "Starting v3 training in the background. Logs will be saved to logs/train_v3_logs.txt"
nohup python -u src/train.py --train-config configs/train_config_v3.yaml > logs/train_v3_logs.txt 2>&1 &
