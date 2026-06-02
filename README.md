# License Plate Localizer (ALPR Pipeline - Stage 1)

This repository contains the robust object detection pipeline for localizing license plates, acting as Stage 1 of the full Automatic License Plate Recognition (ALPR) system. The pipeline uses YOLOv8 and is trained on the extensive CCPD (Chinese City Parking Dataset) to guarantee high recall in extreme real-world conditions.

## 🚀 Project Overview

* **Goal:** High-accuracy license plate localization across challenging environments.
* **Architecture:** YOLOv8 Medium (V2)
* **Final Model Export:** ONNX (Dynamic axes enabled for flexible resolution input)

## 📊 Final Performance Metrics

The finalized YOLOv8m model was rigorously evaluated on over 111,000 extreme test cases, specifically separated by difficulty:

| Subset | Images | mAP50 | mAP50-95 | Difficulty Description |
|---|---|---|---|---|
| `ccpd_blur` | 20,611 | 0.9931 | 0.8316 | Extreme motion blur from fast-moving cars. |
| `ccpd_challenge` | 50,003 | 0.9905 | 0.8668 | Rain, snow, mud, and physical obstruction. |
| `ccpd_db` | 10,132 | 0.9907 | 0.7703 | Severe lighting conditions (Nighttime, high glare). |
| `ccpd_fn` | 20,967 | 0.9889 | 0.8414 | Extreme distance scaling (Far/Near). |
| `ccpd_rotate` | 10,053 | 0.9933 | 0.9074 | Extreme angle rotations (up to 45 degrees). |

**Note:** The model achieves ~99% `mAP50` across all subsets, proving exceptional robustness in finding the bounding box regardless of the environmental noise.

## 📁 File Structure
- `configs/`: YAML configuration files containing hyperparameters and dataset paths for training.
- `scripts/`: Shell scripts for automating environment setup and kicking off detached training runs.
- `src/`: Core Python source code:
  - `evaluate.py`: Automated loop to test the model across multiple validation/test subsets.
  - `infer.py`: Runs bounding box inference and saves visualizations.
  - `export.py`: Exports trained weights (`.pt`) to ONNX.

## ⚙️ Usage

### 1. Training a Model
Modify `configs/train_config.yaml` as needed, then execute:
```bash
conda run -n mldl bash scripts/train_v2.sh
```

### 2. Exporting to ONNX
Export a trained PyTorch model to a dynamic ONNX graph:
```bash
conda run -n mldl python src/export.py --weights runs/detect/<run_name>/weights/best.pt --output_dir models/ --dynamic
```

### 3. Inference
Run the model on new images:
```bash
conda run -n mldl python src/infer.py --weights models/best.onnx
```
