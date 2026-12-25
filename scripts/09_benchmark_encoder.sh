#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
seed="${SEED:-42}"
out="outputs/step5/${RUN_ID:-s$seed}"
for group in deployed control short; do
  checkpoint="$out/$group/best.pt"
  if [[ $group == deployed ]]; then checkpoint=checkpoints/convnext_tiny_arcface_best.pt; fi
  uv run python -m scripts.encoder_benchmark --checkpoint "$checkpoint" --output "$out/$group.json"
done
uv run python -m scripts.encoder_report "$out"
