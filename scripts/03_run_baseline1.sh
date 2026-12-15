#!/usr/bin/env bash
# =============================================================================
# Step 3: Run training-free Baseline 1 (Frozen ImageNet ConvNeXt-Tiny + core/)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

uv run python scripts/run_baseline1.py \
  --input-dir data/golden_novel \
  --cache-dir data/cache \
  --output-dir outputs/baseline1 \
  --backbone convnext_tiny \
  "$@"
