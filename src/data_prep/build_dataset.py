"""
build_dataset.py
================
Reads the official CCPD splits (train.txt, val.txt) and builds a YOLO-ready
dataset in the `data/processed/` folder.

Instead of copying 200,000 images (which would waste 10GB of disk space),
this script creates fast **symbolic links** to the original images, and only
writes the small `.txt` YOLO label files.

Usage:
    python src/data_prep/build_dataset.py --config configs/data_config.yaml
"""

import os
import sys
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm

# Add project root to path so we can import parse_ccpd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data_prep.parse_ccpd import filename_to_yolo_label


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_split(split_name: str, split_txt_path: Path, raw_dir: Path, 
                img_out_dir: Path, lbl_out_dir: Path):
    """
    Process one official split (e.g., train.txt or val.txt).
    Creates symlinks for the images and .txt files for the YOLO labels.
    """
    if not split_txt_path.exists():
        print(f"⚠️  Split file not found: {split_txt_path}")
        return

    # Read the list of image paths from the split file
    with open(split_txt_path, 'r') as f:
        # Some lines might be empty or have whitespace
        lines = [line.strip() for line in f.readlines() if line.strip()]

    print(f"\n🚀 Processing '{split_name}' split ({len(lines):,} images)...")
    
    success_count = 0
    fail_count = 0

    for relative_path in tqdm(lines, desc=split_name, unit="img"):
        # The split file has relative paths like "ccpd_base/009...jpg"
        src_img_path = raw_dir / relative_path
        
        # We need a globally unique name. Some CCPD images have the same name 
        # but live in different folders. We'll prefix the folder name.
        # Example: ccpd_base_009...jpg
        folder_name = src_img_path.parent.name
        img_name = src_img_path.name
        unique_name = f"{folder_name}_{img_name}"
        
        # Output paths
        dst_img_path = img_out_dir / unique_name
        unique_lbl_name = f"{folder_name}_{src_img_path.stem}.txt"
        dst_lbl_path = lbl_out_dir / unique_lbl_name

        # Skip if already processed to save time on subsequent runs
        if dst_img_path.exists() and dst_lbl_path.exists():
            success_count += 1
            continue

        # 1. Parse the YOLO label
        yolo_label = filename_to_yolo_label(img_name)
        
        if yolo_label is None:
            fail_count += 1
            continue
            
        # 2. Write the .txt label
        with open(dst_lbl_path, 'w') as f:
            f.write(yolo_label + "\n")
            
        # 3. Create a symlink to the original image (if it doesn't already exist)
        try:
            if not dst_img_path.exists():
                os.symlink(src_img_path.resolve(), dst_img_path)
        except FileNotFoundError:
            # If the original image doesn't exist on disk, skip it
            if dst_lbl_path.exists():
                dst_lbl_path.unlink()  # Remove the label we just wrote
            fail_count += 1
            continue
        except FileExistsError:
            # Symlink already exists, safe to ignore
            pass
                
        success_count += 1

    print(f"✅ {split_name} complete: {success_count:,} successful | {fail_count:,} failed/skipped.")


def main(config_path: str):
    print("==================================================")
    print("  CCPD Dataset Builder (Using Official Splits)")
    print("==================================================")

    project_root = Path(config_path).resolve().parents[1]
    cfg = load_config(config_path)

    raw_dir = project_root / cfg["raw_data_dir"]
    splits_dir = raw_dir / "splits"
    
    # Processed output directories
    processed_dir = project_root / cfg["path"]
    train_images = processed_dir / cfg["train"]
    val_images = processed_dir / cfg["val"]
    test_images = processed_dir / cfg["test"]
    
    # YOLO expects labels/train and labels/val exactly matching images/train and images/val
    train_labels = processed_dir / "labels/train"
    val_labels = processed_dir / "labels/val"
    test_labels = processed_dir / "labels/test"

    # Create directories
    for d in [train_images, val_images, test_images, train_labels, val_labels, test_labels]:
        d.mkdir(parents=True, exist_ok=True)

    # Build the train split
    train_txt = splits_dir / "train.txt"
    build_split("train", train_txt, raw_dir, train_images, train_labels)

    # Build the val split
    val_txt = splits_dir / "val.txt"
    build_split("val", val_txt, raw_dir, val_images, val_labels)

    # Build the test split
    test_txt = splits_dir / "test.txt"
    build_split("test", test_txt, raw_dir, test_images, test_labels)

    print("\n🎉 Dataset build complete!")
    print(f"Output location: {processed_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/data_config.yaml")
    args = parser.parse_args()
    main(args.config)
