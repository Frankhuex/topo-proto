# Handwriting Domain Adapter (`adapters/handwriting/`)

Primary validation domain (~80% of FYP work).

## Planned Module Layout
- `schemas.py` *(Step 1)*: `TextLineBox` (rotated 4-point polygons), `TextPatchBox` (sub-line sliding windows), `AuthorSpan` (mutually exclusive aggregated regions), `PageDetectionResult`.
- `graph_builder.py` *(Step 1)*: Reading-order graph builder (intra-line + line-wrap edges) and confidence-weighted bin-voting aggregator.
- `detector.py` *(Step 3)*: Offline rotated text-line detection (PaddleOCR det / Surya) + JSON caching under `data/cache/` + perspective unwarp & sub-line sliding-window slicing.
- `encoder.py` *(Step 3 frozen baseline -> Step 4a trained)*: Disentangled handwriting style encoder (ConvNeXt/ResNet + ArcFace/SupCon trained on CASIA-HWDB with synthetic ruled-line, bleed-through, and morphological augmentations).
