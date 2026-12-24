#!/usr/bin/env bash
# =============================================================================
# Step 4b-2: Run 3-Way Quantitative Ablation Benchmark on Golden Scans
# Requires data/golden_novel/ground_truth.json (exportable in 1 click from HITL UI)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

uv run python scripts/evaluate_ablation.py \
  --input-dir data/golden_novel \
  --gt-path data/golden_novel/ground_truth.json \
  --checkpoint checkpoints/convnext_tiny_arcface_best.pt \
  --out-dir outputs/eval \
  "$@"
