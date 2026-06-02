#!/bin/bash
# train.sh - Script to kick off YOLOv8 training

# Ensure conda is initialized for this script
source ~/miniconda3/etc/profile.d/conda.sh



# Activate the environment
conda activate mldl

# Run the training script in the background using nohup
echo "Starting training in the background. Logs will be saved to train_logs.txt"
nohup python -u src/train.py > train_logs.txt 2>&1 &
