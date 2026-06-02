import os
import glob
from pathlib import Path
import yaml
import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt")
    parser.add_argument("--device", type=str, default="1", help="GPU device")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data/processed"
    test_img_dir = processed_dir / "images/test"

    # Identify subsets
    print("Scanning test directory for subsets...")
    all_images = glob.glob(str(test_img_dir / "*.jpg"))
    subsets = set()
    for img_path in all_images:
        filename = os.path.basename(img_path)
        # e.g., ccpd_blur_001.jpg -> ccpd_blur
        parts = filename.split('_')
        if len(parts) >= 2:
            subset = f"{parts[0]}_{parts[1]}"
            subsets.add(subset)

    subsets = sorted(list(subsets))
    print(f"Found {len(subsets)} subsets: {subsets}")

    model = YOLO(args.weights)
    results_summary = {}

    for subset in subsets:
        print(f"\n{'='*50}\nEvaluating Subset: {subset}\n{'='*50}")
        
        # 1. Create a txt file with absolute paths to all images in this subset
        subset_imgs = [img for img in all_images if os.path.basename(img).startswith(subset) and os.path.exists(img)]
        
        if len(subset_imgs) == 0:
            print(f"Skipping {subset}: No valid images found (raw data likely not downloaded).")
            continue
            
        txt_path = processed_dir / f"test_{subset}.txt"
        with open(txt_path, 'w') as f:
            for img in subset_imgs:
                f.write(f"{img}\n")
                
        # 2. Create a temporary YAML config
        yaml_path = project_root / f"configs/temp_{subset}.yaml"
        yaml_config = {
            "path": str(processed_dir),
            "train": str(txt_path), # Dummy train path to satisfy YOLO requirements
            "val": str(txt_path),  # YOLO uses 'val' internally for the evaluation split
            "nc": 1,
            "names": {0: "license_plate"}
        }
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_config, f)
            
        # 3. Evaluate
        metrics = model.val(
            data=str(yaml_path),
            device=args.device,
            split='val',
            batch=64, # High batch size for faster evaluation
            project="runs/eval",
            name=f"eval_{subset}"
        )
        
        # metrics.box has map50, map, p, r (arrays/scalars depending on ultralytics version)
        results_summary[subset] = {
            "mAP50": float(metrics.box.map50),
            "mAP50-95": float(metrics.box.map),
            "Images": len(subset_imgs)
        }
        
        # Cleanup temp configs and cache to prevent collision
        os.remove(txt_path)
        os.remove(yaml_path)
        
        cache_file = processed_dir / "labels/test.cache"
        if cache_file.exists():
            cache_file.unlink()

    # Print markdown table
    print("\n\n" + "="*50)
    print("FINAL EVALUATION RESULTS")
    print("="*50)
    print("| Subset | Images | mAP50 | mAP50-95 |")
    print("|---|---|---|---|")
    for sub, res in results_summary.items():
        print(f"| {sub} | {res['Images']:,} | {res['mAP50']:.4f} | {res['mAP50-95']:.4f} |")

if __name__ == "__main__":
    main()
