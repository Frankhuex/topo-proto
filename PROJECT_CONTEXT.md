# TopoProto — FYP Project Context & Architectural Contract

> **Full Handover Guide & Future Roadmap**: See [`doc/HANDOVER_GUIDE.md`](doc/HANDOVER_GUIDE.md)  
> **Thesis Materials Archive**: [`doc/thesis_materials/methodology_and_findings.md`](doc/thesis_materials/methodology_and_findings.md), [`literature_review.md`](doc/thesis_materials/literature_review.md), [`references.bib`](doc/thesis_materials/references.bib)

> [Step 4e.2 segmentation findings, frozen results and next validation](doc/thesis_materials/step4e2/README.md) (2026-12-24)

## 1. Project Origin & Core Goal
- **Real-world pain point**: Automated multi-author handwriting attribution and region localization for multi-page scanned high school handwritten relay novels (including **mid-line author switches**).
- **Functional objective**: Automatically localize text regions, track known authors across pages, dynamically discover unseen writers ($K \to K+1$), support interactive Human-in-the-Loop (HITL) correction with client-side portable `.topo.zip` project management & reference-prototype reuse, and export structured `[Author_ID, BBox, Text]` JSON for downstream MLLMs.

## 2. Core Academic Thesis & Strict Decoupling ("1 Core + 2 Adapters")
1. **`core/` (Domain-Agnostic Middleware Kernel)**
   - **Strict boundary**: Pure Python stdlib + NumPy ONLY (enforced by AST test). Zero image, OCR, PyTorch, or disk IO imports.
   - **Implemented (v0.2)**:
     - Two-Stage **Segment-then-Route** (`core/segmenter.py`): exact $O(D)$ prefix-sum spherical cosine dispersion DP changepoint segmentation + 70% robust trimmed segment pooling;
     - `DynamicPrototypeMemory` (`core/memory.py`): L2-normalized multi-prototype memory, EMA updates, HITL `merge_classes` / `reassign_embeddings`, plus pure-dict `to_dict()` / `from_dict()` serialization;
     - Legacy v0.1 token-level OOD persistence gate (`min_novel_run`) + confidence-weighted graph smoothing retained for controlled ablation.

2. **`adapters/handwriting/` (Primary Validation Domain — 80% effort)**
   - Offline CPU RapidOCR (PP-OCRv4 DBNet) rotated line detection + JSON cache + perspective unwarp (`H=64`) + overlapping sub-line sliding windows (`W=256, S=64`);
   - Reading-order graph builder + bin-voting mutually exclusive `AuthorSpan` aggregator;
   - **Trained Disentangled Style Encoder** (`ConvNeXt-Tiny + GeM2d + 512-D Sub-Center ArcFace`, trained on official CASIA-HWDB 2.0 with 7-fold notebook augmentations): **Unseen-writer ROC-AUC `0.6262 -> 0.9744`**, **EER `40.15% -> 7.87%`**;
   - Quantitative diarization metrics (`ARI`, `NMI`, `Hungarian Acc`, `DiR`, `K_error`).

3. **`adapters/embodied_vla/` (Cross-Modal Transfer Validation — 20% thesis elevation, Next Step 5)**
   - **Zero edits to `core/`**: Feeds 1D temporal feature streams (e.g., frozen DINOv2 over LIBERO / BridgeData V2 robot trajectories) into `core/` for unsupervised skill primitive segmentation and dynamic codebook expansion.

4. **`app/` (HITL Interactive Web Annotation Studio)**
   - FastAPI + clickable SVG polygon workspace strictly bound to `127.0.0.1:18600` (idle GPU VRAM ~267 MiB);
   - Supports click-to-reassign, author merge, 30-step Undo (`Ctrl+Z`), client-side `.topo.zip` export/load, new project with optional reference-project prototype reuse, MLLM JSON export, and 1-click Ground Truth export.

## 3. Shared-Server & Dual-Platform Constraints (Mandatory)
- **Primary Server**: Ubuntu 24.04.5 LTS, RTX A4000 (16GB, Ampere `bf16`), 24 threads, 62 GiB RAM, `uv` Python 3.11 + `torch 2.6.0+cu124`.
- **Secondary Cluster**: NTU CCDS TC1 (SLURM, Tesla V100 32GB, Volta `fp16` fallback).
- **Hard Rules**: `configure_runtime()` (`VRAM_FRACTION=0.75`, `OMP_NUM_THREADS=4`, `num_workers<=6`), `get_amp_dtype()` auto-detection, offline CPU OCR + idle GPU unload, `chmod 700 ~`, Web UI bound strictly to `127.0.0.1:18600`, private data/checkpoints/outputs excluded via `.gitignore`.

## 4. Current Milestone Status
- **Step 1 (Scaffold & `core/` v0.1)**: ✅ Merged (`main`)
- **Step 2 (6-Page Golden Novel Scans)**: ✅ Ready (`data/golden_novel/`)
- **Step 3 (Training-Free Baseline 1)**: ✅ Merged (`main`)
- **Step 4a (CASIA-HWDB 2.0 Style Encoder + `core/` v0.2 DP Segment-then-Route + Thesis Literature/BibTeX)**: ✅ Merged (`main`)
- **Step 4b (HITL Studio + Undo + `.topo.zip` Projects + Quantitative Ablation Suite)**: 🟡 Ready for PR merge (`feat/step4b-hitl-ui`, 19/19 tests passing)
- **Step 5 (Zero-Edit Embodied/VLA Cross-Modal Transfer)**: ⏳ Next major milestone (details in `doc/HANDOVER_GUIDE.md`)
