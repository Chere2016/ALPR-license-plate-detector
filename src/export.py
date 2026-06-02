import argparse
from ultralytics import YOLO
import os
import shutil

def main():
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to ONNX format")
    parser.add_argument("--weights", type=str, required=True, help="Path to the model weights (.pt)")
    parser.add_argument("--output_dir", type=str, default="models", help="Directory to save the exported model")
    parser.add_argument("--dynamic", action="store_true", help="Export with dynamic axes")
    args = parser.parse_args()

    print(f"Loading model from {args.weights}...")
    model = YOLO(args.weights)

    print(f"Exporting model to ONNX format (dynamic={args.dynamic})...")
    exported_path = model.export(format='onnx', dynamic=args.dynamic)
    
    print(f"Exported successfully to {exported_path}")
    
    # Move to output dir if specified
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        filename = os.path.basename(exported_path)
        dest_path = os.path.join(args.output_dir, filename)
        shutil.move(exported_path, dest_path)
        print(f"Moved ONNX model to {dest_path}")

if __name__ == "__main__":
    main()
