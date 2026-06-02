"""
parse_ccpd.py
=============
Parses CCPD (Chinese City Parking Dataset) image filenames to extract
bounding box annotations, then converts them to YOLO format.

CCPD Filename Format — 7 segments separated by '-':
  [0] Area ratio of the plate to the full image (%)
  [1] Tilt degrees: "horizontal_vertical"
  [2] Bounding box: "x1&y1_x2&y2"  ← top-left & bottom-right corners (pixels)
  [3] Four corner vertices of the plate polygon
  [4] Plate number encoded as character indices
  [5] Brightness score (0-100)
  [6] Blurriness score (0-100)

Example filename:
  025-95_113-143&316_328&403-328&403_170&414_143&316_301&305-0_0_22_27_27_33_16-37-15.jpg
  → Bounding box (pixels): x1=143, y1=316, x2=328, y2=403

All CCPD images are exactly 1160 × 720 pixels.
"""

from pathlib import Path
from typing import Optional, Tuple


# ── CCPD image dimensions (fixed for all images) ─────────────────────────────
IMG_W = 720
IMG_H = 1160


def parse_bbox_from_filename(filename: str) -> Optional[Tuple[int, int, int, int]]:
    """
    Extract the bounding box (x1, y1, x2, y2) in pixel coordinates
    from a CCPD image filename.

    Args:
        filename: Image filename (basename), e.g. "025-95_113-143&316_328&403-...jpg"

    Returns:
        Tuple (x1, y1, x2, y2) in pixels, or None if parsing fails.
    """
    stem = Path(filename).stem
    parts = stem.split('-')

    # A valid CCPD filename has exactly 7 dash-separated segments
    if len(parts) != 7:
        return None

    try:
        # Segment 3: "328&403_170&414_143&316_301&305" (Vertices: BR_BL_TL_TR)
        vertices_segment = parts[3]
        vertices = vertices_segment.split('_')
        
        xs = []
        ys = []
        for v in vertices:
            x, y = map(int, v.split('&'))
            xs.append(x)
            ys.append(y)
            
        xmin = min(xs)
        xmax = max(xs)
        ymin = min(ys)
        ymax = max(ys)
        
        return (xmin, ymin, xmax, ymax)

    except (ValueError, IndexError):
        return None


def pixel_bbox_to_yolo(x1: int, y1: int, x2: int, y2: int) -> Tuple[float, float, float, float]:
    """
    Convert a pixel bounding box (x1, y1, x2, y2) to YOLO format
    (cx, cy, w, h), normalized by image dimensions.

    YOLO format requires:
      cx = center_x / image_width
      cy = center_y / image_height
      w  = box_width / image_width
      h  = box_height / image_height
    All values are in the range [0, 1].

    Args:
        x1, y1: Top-left corner in pixels.
        x2, y2: Bottom-right corner in pixels.

    Returns:
        Tuple (cx, cy, w, h) all normalized to [0.0, 1.0].
    """
    cx = ((x1 + x2) / 2.0) / IMG_W
    cy = ((y1 + y2) / 2.0) / IMG_H
    w  = (x2 - x1) / IMG_W
    h  = (y2 - y1) / IMG_H

    # Clamp to [0, 1] to guard against any edge cases
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    w  = max(0.0, min(1.0, w))
    h  = max(0.0, min(1.0, h))

    return (cx, cy, w, h)


def is_valid_yolo_bbox(cx: float, cy: float, w: float, h: float) -> bool:
    """
    Check if a YOLO bounding box is valid (non-zero area, within [0, 1]).

    Args:
        cx, cy, w, h: Normalized YOLO bounding box values.

    Returns:
        True if valid, False otherwise.
    """
    return (0.0 < w <= 1.0) and (0.0 < h <= 1.0) and \
           (0.0 <= cx <= 1.0) and (0.0 <= cy <= 1.0)


def filename_to_yolo_label(filename: str) -> Optional[str]:
    """
    High-level convenience function: parse a CCPD filename and return
    a ready-to-write YOLO label string.

    Args:
        filename: CCPD image filename (basename).

    Returns:
        A YOLO label string like "0 0.2030 0.4993 0.1595 0.1208",
        or None if the filename cannot be parsed or the bbox is invalid.
    """
    bbox_pixel = parse_bbox_from_filename(filename)
    if bbox_pixel is None:
        return None

    x1, y1, x2, y2 = bbox_pixel
    cx, cy, w, h = pixel_bbox_to_yolo(x1, y1, x2, y2)

    if not is_valid_yolo_bbox(cx, cy, w, h):
        return None

    # Class index 0 = license_plate (our only class)
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


# ── Sanity Test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  CCPD Filename Parser — Sanity Test")
    print("=" * 60)

    test_cases = [
        # Standard example from the CCPD paper
        "025-95_113-143&316_328&403-328&403_170&414_143&316_301&305-0_0_22_27_27_33_16-37-15.jpg",
        # A real filename from ccpd_base
        "00205459770115-90_85-352&516_448&547-444&547_368&549_364&517_440&515-0_0_22_10_26_29_24-128-7.jpg",
        # A real filename from ccpd_rotate (tilted plate)
        "0038-16_16-346&482_408&534-408&534_346&516_346&482_408&500-0_0_4_11_31_27_31-63-30.jpg",
        # Invalid: ccpd_np style (no annotations)
        "1005.jpg",
    ]

    for fname in test_cases:
        print(f"\nFilename : {fname[:60]}...")
        bbox_px = parse_bbox_from_filename(fname)

        if bbox_px is None:
            print("  ❌ Could not parse — skipping (expected for ccpd_np style)")
            continue

        x1, y1, x2, y2 = bbox_px
        yolo_label = filename_to_yolo_label(fname)

        print(f"  BBox (pixels) : x1={x1}, y1={y1}, x2={x2}, y2={y2}")
        print(f"  BBox width×h  : {x2-x1}px × {y2-y1}px")
        print(f"  YOLO label    : {yolo_label}")
        print(f"  Valid bbox    : {'✅' if yolo_label else '❌'}")

    print("\n" + "=" * 60)
    print("  Test complete.")
    print("=" * 60)
