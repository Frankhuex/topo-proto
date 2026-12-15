#!/usr/bin/env bash
# =============================================================================
# Step 4a-3: Run Trained Disentangled Style Encoder + core/ on golden scans
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

CKPT="${CKPT:-checkpoints/convnext_tiny_arcface_best.pt}"
ROUTING_MODE="${ROUTING_MODE:-segment}"
NOVELTY_TH="${NOVELTY_TH:-0.52}"
SWITCH_PENALTY="${SWITCH_PENALTY:-2.2}"
MIN_SEG_LEN="${MIN_SEG_LEN:-4}"

uv run python scripts/run_baseline1.py \
  --input-dir data/golden_novel \
  --cache-dir data/cache \
  --output-dir outputs/step4a \
  --checkpoint "$CKPT" \
  --routing-mode "$ROUTING_MODE" \
  --novelty-threshold "$NOVELTY_TH" \
  --switch-penalty "$SWITCH_PENALTY" \
  --min-segment-len "$MIN_SEG_LEN" \
  "$@"
