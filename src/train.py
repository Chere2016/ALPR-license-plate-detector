import argparse
import yaml
import os
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on CCPD dataset")
    parser.add_argument("--train-config", type=str, default="configs/train_config.yaml", help="Path to training config")
    parser.add_argument("--data-config", type=str, default="configs/data_config.yaml", help="Path to data config")
    args = parser.parse_args()

    print(f"Loading training configuration from {args.train_config}...")
    with open(args.train_config, 'r') as f:
        train_config = yaml.safe_load(f)

    # Extract model path and initialize model
    model_path = train_config.pop("model", "yolov8s.pt")
    print(f"Initializing YOLO model: {model_path}")
    model = YOLO(model_path)

    # Extract Weights & Biases configuration
    wandb_cfg = train_config.pop("wandb", {})
    if wandb_cfg.get("enabled", False):
        try:
            import wandb
            print("Configuring Weights & Biases for Ultralytics...")
            # Set environment variables for Ultralytics wandb callback
            os.environ["WANDB_PROJECT"] = wandb_cfg.get("project", "license-plate-localizer")
            
            entity = wandb_cfg.get("entity")
            if entity:
                os.environ["WANDB_ENTITY"] = entity
                
            run_name = train_config.get("name")
            if run_name:
                os.environ["WANDB_NAME"] = run_name
        except ImportError:
            print("WARNING: wandb is enabled in config but not installed.")

    print(f"Starting YOLOv8 training on dataset: {args.data_config}...")
    # Pass the data configuration and all remaining hyperparameter kwargs
    model.train(
        data=args.data_config,
        **train_config
    )

if __name__ == "__main__":
    main()
