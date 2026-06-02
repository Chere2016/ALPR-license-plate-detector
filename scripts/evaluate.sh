#!/bin/bash
# evaluate.sh - Script to evaluate YOLOv8 model on CCPD test subsets

# Ensure conda is initialized for this script
source ~/miniconda3/etc/profile.d/conda.sh

# Activate the environment
conda activate mldl

WEIGHTS="runs/detect/runs/train/ccpd_yolov8s_baseline-2/weights/best.pt"

# Run the evaluation script in the background using nohup
echo "Starting evaluation in the background. Logs will be saved to eval_logs.txt"
nohup python -u src/evaluate.py --weights "$WEIGHTS" --device 1 > eval_logs.txt 2>&1 &
