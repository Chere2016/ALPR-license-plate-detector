#!/usr/bin/env bash
# =============================================================================
# download_data.sh
# Downloads CCPD2019 (Chinese City Parking Dataset) via the Kaggle API.
#
# Requirements:
#   - kaggle API key configured at ~/.kaggle/kaggle.json
#   - ~13 GB free disk space
#
# Usage:
#   bash scripts/download_data.sh
# =============================================================================

set -e  # Exit immediately if any command fails

# ── Resolve project root (one level up from scripts/) ────────────────────────
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${PROJECT_ROOT}/data/raw"

echo "================================================"
echo "  CCPD2019 Dataset Downloader (Kaggle API)"
echo "  Output directory: ${RAW_DIR}"
echo "================================================"

mkdir -p "${RAW_DIR}"

# ── Dataset slug ──────────────────────────────────────────────────────────────
# Source: https://www.kaggle.com/datasets/hrishirajdevsarmah/ccpd2019
# Usability rating: 1.0 (highest), Size: ~13 GB
KAGGLE_DATASET="hrishirajdevsarmah/ccpd2019"

# ── Check if already downloaded ───────────────────────────────────────────────
if [ -d "${RAW_DIR}/ccpd2019" ]; then
    IMG_COUNT=$(find "${RAW_DIR}/ccpd2019" -name "*.jpg" | wc -l)
    echo "✅ Already exists: ccpd2019  (${IMG_COUNT} images) — skipping download."
    echo ""
    echo "Next step:"
    echo "  python src/data_prep/parse_ccpd.py"
    exit 0
fi

# ── Download via Kaggle API ───────────────────────────────────────────────────
echo ""
echo "📥 Downloading CCPD2019 from Kaggle (~13 GB)..."
echo "   This will take several minutes depending on your connection."
echo ""

kaggle datasets download \
    -d "${KAGGLE_DATASET}" \
    -p "${RAW_DIR}" \
    --unzip

# ── Verify download ───────────────────────────────────────────────────────────
echo ""
echo "🔍 Verifying download..."
ls -lh "${RAW_DIR}/"

IMG_COUNT=$(find "${RAW_DIR}" -name "*.jpg" | wc -l)
echo ""
echo "================================================"
echo "✅ Download complete!"
echo "   Total .jpg images found: ${IMG_COUNT}"
echo ""
echo "Next step:"
echo "  python src/data_prep/parse_ccpd.py"
echo "================================================"
