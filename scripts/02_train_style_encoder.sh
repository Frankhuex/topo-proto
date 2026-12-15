#!/usr/bin/env bash
# =============================================================================
# Step 4a-2: Train Disentangled Handwriting Style Encoder (ConvNeXt-Tiny + GeM + ArcFace)
# Respects shared-server guards: VRAM_FRACTION (default 0.75), OMP_NUM_THREADS=4,
# auto bf16 (RTX A4000) / fp16 (NTU TC1 V100).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"

uv run python scripts/train_style_encoder.py \
  --data-dir data/casia_hwdb/processed \
  --ckpt-out checkpoints/convnext_tiny_arcface_best.pt \
  --log-out outputs/step4a/train_history.json \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE"
