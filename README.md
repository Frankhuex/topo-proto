# TopoProto

**Spatio-Temporal Open-World Prototype Router** — a domain-agnostic online feature clustering and dynamic prototype memory middleware with spatio-temporal topological continuity constraints.

## Architecture

- `core/`: Domain-agnostic open-world prototype router, dynamic multi-prototype memory, topological smoothing, OOD persistence gating, and HITL feedback hooks (zero image/OCR dependencies).
- `adapters/handwriting/`: Primary validation domain — multi-author handwritten relay novel attribution (rotated line detection, sub-line sliding windows, reading-order graph, disentangled handwriting style encoder).
- `adapters/embodied_vla/`: Cross-modal generalization validation — 1D temporal feature streams for embodied / VLA skill primitive discovery without modifying `core/`.
- `app/`: Human-in-the-Loop (HITL) interactive annotation web UI (bound to `127.0.0.1:18600`).
- `utils/`: Shared-server resource guards (`VRAM_FRACTION`, `OMP_NUM_THREADS`, automatic `bf16`/`fp16` detection).
