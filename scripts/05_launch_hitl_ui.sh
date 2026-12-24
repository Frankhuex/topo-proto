#!/usr/bin/env bash
# =============================================================================
# Step 4b-1: Launch TopoProto HITL Interactive Web Annotation Studio
# Public standalone studio on port 32001. Set TOPO_PROTO_HOST=127.0.0.1 for local use.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOPO_PROTO_HOST="${TOPO_PROTO_HOST:-0.0.0.0}"
export TOPO_PROTO_PORT="${TOPO_PROTO_PORT:-32001}"

uv run python -m app.server --allow-external \
  --input-dir data/golden_novel \
  --checkpoint checkpoints/convnext_tiny_arcface_best.pt \
  --gt-out data/golden_novel/ground_truth.json \
  "$@"
