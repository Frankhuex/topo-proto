# TopoProto — FYP Project Context & Architectural Contract

## 1. Project Origin & Core Goal
- **Real-world pain point**: Automated multi-author handwriting attribution and region localization for multi-page scanned high school handwritten relay novels.
- **Functional objective**: Given multi-page scanned handwritten images, automatically localize text regions (including **mid-line author switches**), identify previously seen authors across pages, dynamically create new author labels for unseen writers, and support Human-in-the-Loop (HITL) correction that feeds back into the prototype memory.

## 2. Core Academic Thesis & Strict Decoupling
The system is architected as a **domain-agnostic Spatio-Temporal Open-World Prototype Router** (**1 Domain-Agnostic Core + 2 Domain Adapters**):

1. **`core/` (Domain-Agnostic Middleware Kernel)**
   - **Strict boundary**: Only accepts `TokenBatch(embeddings: Z ∈ R^{N×D}, edges: Graph G)`. **Zero imports** of `PIL`, `cv2`, `torchvision`, or any OCR/image libraries.
   - **Core capabilities**:
     - Cosine similarity routing & open-set novelty detection ($K \to K+1$);
     - **OOD Persistence Gate (`min_novel_run`)**: Prevents isolated low-confidence transition tokens (e.g., mid-line author switches or robot skill transition frames) from spawning ghost classes;
     - Dynamic multi-prototype memory (multiple sub-prototypes per class to handle handwriting/state drift, EMA updates, merge/reassign);
     - Topological continuity smoothing over 1D/2D adjacency graphs $G$;
     - HITL / external feedback correction API.

2. **`adapters/handwriting/` (Primary Validation Domain — 80% effort)**
   - Rotated 4-point polygon text line detection (handling tilted scans) + perspective unwarp;
   - Sub-line overlapping sliding windows (height normalized to `64px`, window width `4×H`, stride `1×H`) to capture mid-line author switches;
   - Reading-order graph construction (intra-line horizontal edges + line-wrap edges);
   - Bin-voting aggregation to merge overlapping window predictions into **mutually exclusive** colored `AuthorSpan` regions;
   - Disentangled handwriting style encoder (Step 3 frozen baseline -> Step 4a CASIA-HWDB + synthetic ruled-line/bleed-through/stroke-width augmentation + ArcFace/SupCon).

3. **`adapters/embodied_vla/` (Cross-Modal Transfer Validation — 20% thesis elevation)**
   - **Zero edits to `core/`**: Feeds 1D temporal feature streams (e.g., frozen DINOv2 on tabletop video or BridgeData/LIBERO trajectory hidden states) directly into `core/` to validate skill primitive segmentation and dynamic codebook expansion.

4. **`app/` (HITL Interactive Web UI)**
   - Bound strictly to `127.0.0.1:18600` (accessed via SSH tunnel); supports region visualization, confirm/merge/reassign feedback into `core/`, and structured `[Author_ID, BBox, Text]` export for downstream MLLMs.

## 3. Hardware & Shared-Server Operational Constraints
- **Primary Dev/Train Server**: Ubuntu 24.04.5 LTS, 1× NVIDIA RTX A4000 (16GB VRAM, Ampere, native `bf16`, Driver 580.196 / CUDA 12.x), 24 logical threads, 62 GiB RAM, `uv` (Python 3.11), direct PyPI/GitHub/HF access.
- **Secondary Cluster**: NTU CCDS TC1 (SLURM `sbatch`, Tesla V100 32GB, Volta — no native `bf16`, must auto-fallback to `fp16`/`fp32`).
- **Mandatory Rules**:
  1. **VRAM Guard**: Call `utils.resource_guard.configure_runtime()` before CUDA init (`VRAM_FRACTION` default `0.75` ≈ 12GB on A4000, configurable via env var).
  2. **No Dual-Framework VRAM Hogging**: Run OCR line detection offline/CPU and cache results to `data/cache/`; call `release_gpu_memory()` after web inference.
  3. **CPU Politeness**: `OMP_NUM_THREADS=4`, `DataLoader` `num_workers=4` (max `6`).
  4. **Security & Isolation**: `chmod 700 ~`; Web UI bound only to `127.0.0.1` on port `18600`.
  5. **Mixed Precision Compatibility**: Always use `get_amp_dtype()` for automatic `bf16` (Ampere+) / `fp16` (Volta) selection.

## 4. Phased Roadmap
- **Step 1 (Current)**: Home permissions, `uv` Python 3.11 + CUDA 12.4 env, decoupled repo skeleton, `resource_guard.py`, minimal `core/` + OOD persistence gate, 1D/2D synthetic tests.
- **Step 2**: Curate 5–10 representative pages of relay novel scans in `data/golden_novel/` (+ lightweight ground truth on 3–5 pages after Step 3 line numbering).
- **Step 3**: Offline rotated line detection & JSON caching -> frozen vision features + `core/` end-to-end **Baseline 1** (visualization + ARI/NMI/$K$-error metrics).
- **Step 4a**: CASIA-HWDB + synthetic ruled-line/bleed-through augmentation -> train disentangled handwriting style encoder & iterate `core/`.
- **Step 4b**: Build HITL interactive Web UI (`127.0.0.1:18600`) with feedback loop and MLLM structured export.
- **Step 5**: Cross-modal validation in `adapters/embodied_vla/` with zero modifications to `core/`.
