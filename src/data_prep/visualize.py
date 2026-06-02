import cv2
import os
import random
from pathlib import Path

def draw_yolo_boxes(image_path, label_path, output_path):
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not read {image_path}")
        return False
        
    h, w, _ = img.shape

    # Read label
    with open(label_path, 'r') as f:
        lines = f.readlines()

    # Draw each bounding box
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue
            
        class_id, cx, cy, bw, bh = map(float, parts)
        
        # Convert YOLO normalized coordinates back to pixels
        x_center = int(cx * w)
        y_center = int(cy * h)
        box_width = int(bw * w)
        box_height = int(bh * h)
        
        x1 = int(x_center - (box_width / 2))
        y1 = int(y_center - (box_height / 2))
        x2 = int(x_center + (box_width / 2))
        y2 = int(y_center + (box_height / 2))

        # Draw a thick green rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        # Add a small label above the box
        cv2.putText(img, "license_plate", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Save output
    cv2.imwrite(str(output_path), img)
    print(f"Saved visualization to {output_path}")
    return True

def main():
    print("==================================================")
    print("  CCPD Data Processing — Bounding Box Verification")
    print("==================================================")
    
    # Setup paths
    project_root = Path(__file__).resolve().parents[2]
    img_dir = project_root / "data" / "processed" / "images" / "train"
    lbl_dir = project_root / "data" / "processed" / "labels" / "train"
    out_dir = project_root / "notebooks" / "samples"
    
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    all_images = list(img_dir.glob("*.jpg"))
    if not all_images:
        print("No images found in train directory!")
        return

    # Pick exactly 10 successful images
    random.seed()  # True randomness
    random.shuffle(all_images)
    
    success_count = 0
    for img_path in all_images:
        if success_count >= 10:
            break
            
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            out_path = out_dir / f"verified_{img_path.name}"
            if draw_yolo_boxes(img_path, lbl_path, out_path):
                success_count += 1
        else:
            print(f"Missing label for {img_path.name}")
            
    print("\n✅ Verification complete! Please check the notebooks/samples/ folder.")

if __name__ == "__main__":
    main()
