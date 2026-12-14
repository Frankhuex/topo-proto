# Embodied / VLA Domain Adapter (`adapters/embodied_vla/`)

Cross-modal generalization validation (~20% of FYP thesis elevation).

## Core Constraint
**Zero modifications to `core/`**. Only the front-end feature stream changes (e.g., frozen DINOv2 embeddings over tabletop manipulation videos, or BridgeData / LIBERO trajectory hidden states).

## Modules
- `sequence_adapter.py` *(Step 1)*: Converts 1D temporal feature sequences `(T, D)` into `core.TokenBatch` with 1D temporal adjacency graphs.
- `video_extractor.py` *(Step 5)*: Frozen DINOv2 / trajectory feature extractor for lightweight skill primitive discovery experiments.
