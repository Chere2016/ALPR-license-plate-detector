"""
infer.py
========
Runs inference using a trained YOLOv8 model on test images and saves the visualizations.

Usage:
    python src/infer.py --weights runs/detect/ccpd_yolov8m_v2-3/weights/best.pt --source data/processed/images/test --num-images 10
"""

import os
import argparse
import random
from pathlib import Path
from ultralytics import YOLO

def main(args):
    # Load the trained model
    print(f"Loading model from {args.weights}...")
    if not os.path.exists(args.weights):
        print(f"Error: Model weights not found at {args.weights}")
        return
        
    model = YOLO(args.weights)
    
    # Get list of images
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"Error: Source path not found at {args.source}")
        return
        
    if source_path.is_dir():
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        # In CCPD, files might be symlinks, so resolve them or just use strings
        images = []
        for p in source_path.glob('*'):
            if p.suffix.lower() in image_extensions and p.exists() and os.path.getsize(p) > 0:
                images.append(p)
        
        if not images:
            print(f"No images found in {args.source}")
            return
            
        if args.num_images > 0 and len(images) > args.num_images:
            # Pick random subset to infer
            random.seed(42) # For reproducibility in testing
            images = random.sample(images, args.num_images)
    else:
        images = [source_path]
        
    print(f"Running inference on {len(images)} images...")
    
    # Run inference
    # YOLO handles saving automatically if save=True
    results = model.predict(
        source=[str(img) for img in images],
        save=True,
        project=args.project,
        name=args.name,
        conf=args.conf,
        exist_ok=True
    )
    
    save_dir = Path(args.project) / args.name
    print(f"\n✅ Inference complete! Visualized images saved to: {save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference")
    parser.add_argument("--weights", type=str, default="runs/detect/ccpd_yolov8m_v2-3/weights/best.pt", help="Path to trained model weights")
    parser.add_argument("--source", type=str, default="data/processed/images/test", help="Path to input image or directory")
    parser.add_argument("--num-images", type=int, default=10, help="Number of random images to infer (0 for all)")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--project", type=str, default="runs/detect", help="Output project directory")
    parser.add_argument("--name", type=str, default="inference_results", help="Output run name")
    
    args = parser.parse_args()
    main(args)
