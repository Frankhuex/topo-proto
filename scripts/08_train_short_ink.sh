#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
seed="${SEED:-42}"
out="outputs/step5/${RUN_ID:-s$seed}"
mkdir -p "$out"
for group in short control; do
  prob=0
  if [[ $group == short ]]; then prob=0.30; fi
  mkdir "$out/$group"
  uv run python -u scripts/train_style_encoder.py --seed "$seed" --epochs "${EPOCHS:-15}" \
    --short-prob "$prob" --ckpt-out "$out/$group/best.pt" --log-out "$out/$group/history.json" \
    2>&1 | tee "$out/$group/train.log"
done
