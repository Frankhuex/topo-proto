#!/usr/bin/env bash
# =============================================================================
# Step 4a-1: Download & extract official CASIA-HWDB 2.0 (335 train + 84 test writers)
# Output: data/casia_hwdb/processed/{train,test}/{images/, manifest.jsonl, stats.json}
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

RAW_DIR="data/casia_hwdb/raw"
mkdir -p "$RAW_DIR"

echo "[1/3] Downloading HWDB2.0Train.zip (resumable)..."
curl -L -C - -o "$RAW_DIR/HWDB2.0Train.zip" \
  https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.0Train.zip

echo "[2/3] Downloading HWDB2.0Test.zip (resumable)..."
curl -L -C - -o "$RAW_DIR/HWDB2.0Test.zip" \
  https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.0Test.zip

echo "[3/3] Extracting .dgrl text lines -> height-64 PNGs + manifest.jsonl..."
uv run python -m adapters.handwriting.dgrl_parser \
  --raw-dir "$RAW_DIR" \
  --out-dir "data/casia_hwdb/processed" \
  --target-height 64
