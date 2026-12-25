# TopoProto — FYP Project Context & Architectural Contract

> **Full Handover Guide & Future Roadmap**: See [`doc/HANDOVER_GUIDE.md`](doc/HANDOVER_GUIDE.md)  
> **Thesis Materials Archive**: [`doc/thesis_materials/methodology_and_findings.md`](doc/thesis_materials/methodology_and_findings.md), [`literature_review.md`](doc/thesis_materials/literature_review.md), [`references.bib`](doc/thesis_materials/references.bib)

> **Research priority** [Thesis plan and evidence](doc/thesis_materials/THESIS_PLAN.md). Step 6 retains the original embodied/VLA commitment.

> [Step 4e.2 segmentation findings, frozen results and next validation](doc/thesis_materials/step4e2/README.md) (2026-12-24)

## 1. Project Origin & Core Goal
- **Real-world pain point**: Automated multi-author handwriting attribution and region localization for multi-page scanned high school handwritten relay novels (including **mid-line author switches**).
- **Functional objective**: Automatically localize text regions, track known authors across pages, dynamically discover unseen writers ($K \to K+1$), support interactive Human-in-the-Loop (HITL) correction with client-side portable `.topo.zip` project management & reference-prototype reuse, and export structured `[Author_ID, BBox, Text]` JSON for downstream MLLMs.

## 2. Core Academic Thesis & Strict Decoupling ("1 Core + 2 Adapters")
1. **`core/` (Domain-Agnostic Middleware Kernel)**
   - **Strict boundary**: Pure Python stdlib + NumPy ONLY (enforced by AST test). Zero image, OCR, PyTorch, or disk IO imports.
   - **Implemented (v0.2)**:
     - Two-Stage **Segment-then-Route** (`core/segmenter.py`): exact spherical DP with $O(D)$ per interval and $O(N^2D)$ worst-case total cost + 70% robust trimmed segment pooling;
     - `DynamicPrototypeMemory` (`core/memory.py`): L2-normalized multi-prototype memory, EMA updates, HITL `merge_classes` / `reassign_embeddings`, plus pure-dict `to_dict()` / `from_dict()` serialization;
     - Legacy v0.1 token-level OOD persistence gate (`min_novel_run`) + confidence-weighted graph smoothing retained for controlled ablation.

2. **`adapters/handwriting/` (Primary Validation Domain — 80% effort)**
   - Offline CPU RapidOCR (PP-OCRv4 DBNet) rotated line detection + JSON cache + perspective unwarp (`H=64`) + overlapping sub-line sliding windows (`W=256, S=64`);
   - Reading-order graph builder + bin-voting mutually exclusive `AuthorSpan` aggregator;
   - **Trained Disentangled Style Encoder** (`ConvNeXt-Tiny + GeM2d + 512-D Sub-Center ArcFace`, trained on official CASIA-HWDB 2.0 with 7-fold notebook augmentations): **Unseen-writer ROC-AUC `0.6262 -> 0.9744`**, **EER `40.15% -> 8.00%`**;
   - Quantitative diarization metrics (`ARI`, `NMI`, `Hungarian Acc`, `DiR`, `K_error`).

3. **`adapters/embodied_vla/` (Step 6, approximately 20% of the effort)**
   - Temporal adapter and synthetic tests implemented. Real demonstrations, frozen visual and VLA features, phase discovery and cross-episode reuse remain untested. Keep `core/` unchanged and start each domain with its own memory.

4. **`app/` (HITL studio)**
   - Public annotation studio on 32001, independent teaching gallery on 32000. Studio supports writer feedback and replay, attribution experiments, OCR, proofreading, project snapshots and exports.

## 3. Shared-Server & Dual-Platform Constraints (Mandatory)
- **Primary Server**: Ubuntu 24.04.5 LTS, RTX A4000 (16GB, Ampere `bf16`), 24 threads, 62 GiB RAM, `uv` Python 3.11 + `torch 2.6.0+cu124`.
- **Secondary Cluster**: NTU CCDS TC1 (SLURM, Tesla V100 32GB, Volta `fp16` fallback).
- **Hard Rules**: `configure_runtime()` (`VRAM_FRACTION=0.75`, `OMP_NUM_THREADS=4`, `num_workers<=6`), `get_amp_dtype()` auto-detection, offline CPU OCR + idle GPU unload, `chmod 700 ~`, public services restricted to their configured launch ports, private data/checkpoints/outputs excluded via `.gitignore`.

## 4. Current Milestone Status
- **Step 1 (Scaffold & `core/` v0.1)**: ✅ Merged (`main`)
- **Step 2 (6-Page Golden Novel Scans)**: ✅ Ready (`data/golden_novel/`)
- **Step 3 (Training-Free Baseline 1)**: ✅ Merged (`main`)
- **Step 4a (CASIA-HWDB 2.0 Style Encoder + `core/` v0.2 DP Segment-then-Route + Thesis Literature/BibTeX)**: ✅ Merged (`main`)
- **Steps 4b–4f** merged through PR #7, including the standalone experiment workspace.
- **Steps 5.1–5.2** paired short-ink study complete on `feat/step5-encoder`. Keep the production checkpoint.
- **Step 6** next research milestone. Audit real robot trajectories and phase labels before choosing feature sources. Validate boundary detection, unknown phase discovery and recurrence separately.
