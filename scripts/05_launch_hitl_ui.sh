#!/usr/bin/env bash
# =============================================================================
# Step 4b-1: Launch TopoProto HITL Interactive Web Annotation Studio
# Strictly binds to 127.0.0.1:18600 by default (shared-server safe).
# Access via SSH tunnel: ssh -L 18600:127.0.0.1:18600 <user>@<server>
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export VRAM_FRACTION="${VRAM_FRACTION:-0.75}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOPO_PROTO_HOST="${TOPO_PROTO_HOST:-127.0.0.1}"
export TOPO_PROTO_PORT="${TOPO_PROTO_PORT:-18600}"

uv run python -m app.server \
  --input-dir data/golden_novel \
  --checkpoint checkpoints/convnext_tiny_arcface_best.pt \
  --gt-out data/golden_novel/ground_truth.json \
  "$@"
