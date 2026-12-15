#!/usr/bin/env bash
# =============================================================================
# Step 4a-3: Run Trained Disentangled Style Encoder + core/ on golden scans
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

CKPT="${CKPT:-checkpoints/convnext_tiny_arcface_best.pt}"
NOVELTY_TH="${NOVELTY_TH:-0.28}"
MIN_RUN="${MIN_RUN:-4}"

uv run python scripts/run_baseline1.py \
  --input-dir data/golden_novel \
  --cache-dir data/cache \
  --output-dir outputs/step4a \
  --checkpoint "$CKPT" \
  --novelty-threshold "$NOVELTY_TH" \
  --min-novel-run "$MIN_RUN" \
  --novel-cohesion-threshold 0.35 \
  --smooth-alpha 0.65 \
  "$@"
