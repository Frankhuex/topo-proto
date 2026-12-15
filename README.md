# TopoProto

**Spatio-Temporal Open-World Prototype Router** — a domain-agnostic online feature clustering and dynamic prototype memory middleware with spatio-temporal topological continuity constraints.

---

## Architecture ("1 Domain-Agnostic Core + 2 Domain Adapters")

```text
topo-proto/
├── core/                         # Domain-agnostic kernel (pure stdlib + NumPy, zero image/OCR imports)
│   ├── types.py                  # TokenBatch(Z, G), Prototype, RoutingResult, FeedbackEvent
│   ├── graph.py                  # 1D/2D adjacency, BFS novel-run guard, confidence-weighted smoothing
│   ├── memory.py                 # DynamicPrototypeMemory (multi-prototype drift, EMA, HITL merge/reassign)
│   └── router.py                 # SpatioTemporalPrototypeRouter (OOD persistence gate + routing loop)
├── adapters/
│   ├── handwriting/              # Primary validation domain (80% FYP work)
│   │   ├── schemas.py            # TextLineBox (rotated 4-pt), TextPatchBox, AuthorSpan
│   │   ├── detector.py           # Offline CPU RapidOCR (PP-OCRv4 DBNet) + JSON cache + unwarp + slicer
│   │   ├── graph_builder.py      # Reading-order graph G + bin-voting mutually exclusive span aggregator
│   │   ├── encoder.py            # Baseline 1: Frozen ImageNet ConvNeXt-Tiny / ResNet-50
│   │   ├── dgrl_parser.py        # Official CASIA-HWDB 2.x .dgrl parser with writer IDs
│   │   ├── augmentations.py      # Synthetic ruled/dotted lines, ink/pencil, bleed-through, low-res augs
│   │   ├── style_model.py        # Step 4a: ConvNeXt-Tiny + GeM + Sub-Center ArcFace style encoder
│   │   └── visualizer.py         # Line-numbered detection previews & inverse-mapped AuthorSpan overlays
│   └── embodied_vla/             # Cross-modal generalization validation (20% thesis elevation, zero edits to core/)
│       └── sequence_adapter.py   # 1D temporal feature stream (T, D) -> TokenBatch
├── app/                          # HITL Web UI configuration (loopback-only 127.0.0.1:18600)
├── utils/
│   └── resource_guard.py         # Shared-server VRAM cap (0.75), OMP=4, auto bf16 (A4000) / fp16 (V100)
├── scripts/                      # Runnable Python & Shell entrypoints (see Quickstart below)
├── tests/                        # Automated pytest suite (core decoupling, 1D VLA, 2D handwriting, style net)
└── doc/                          # Design & implementation plans
```

---

## Quickstart & Shell Scripts

### 0. Environment Setup (`uv`, Python 3.11 + PyTorch CUDA 12.4)
```bash
uv sync --extra dev --extra handwriting
uv run pytest -v
```

### 1. Prepare Official CASIA-HWDB 2.0 Dataset (`scripts/01_prepare_hwdb.sh`)
Downloads `HWDB2.0Train.zip` (335 writers) & `HWDB2.0Test.zip` (84 unseen writers) and extracts height-64 text-line PNGs + manifests to `data/casia_hwdb/processed/` (ignored by git):
```bash
bash scripts/01_prepare_hwdb.sh
```

### 2. Train Disentangled Handwriting Style Encoder (`scripts/02_train_style_encoder.sh`)
Trains `ConvNeXt-Tiny + GeM + 512-D Sub-Center ArcFace` with synthetic ruled-line/ink/bleed-through augmentations and evaluates zero-shot unseen-writer ROC-AUC & EER every epoch:
```bash
EPOCHS=10 BATCH_SIZE=64 VRAM_FRACTION=0.75 bash scripts/02_train_style_encoder.sh
```

### 3. Run Training-Free Baseline 1 (`scripts/03_run_baseline1.sh`)
Runs offline CPU line detection + frozen ImageNet `ConvNeXt-Tiny` + `core/` on `data/golden_novel/` and writes visualizations to `outputs/baseline1/`:
```bash
bash scripts/03_run_baseline1.sh
```

### 4. Run Step 4a Trained Style Encoder Inference (`scripts/04_run_step4a_inference.sh`)
Swaps in the trained `checkpoints/convnext_tiny_arcface_best.pt` on the exact same `core/` pipeline and writes outputs to `outputs/step4a/`:
```bash
bash scripts/04_run_step4a_inference.sh
```

---

## Shared-Server & Multi-Platform Safeguards
- **GPU VRAM Cap**: `VRAM_FRACTION=0.75` default (~12 GB on RTX A4000), configurable via environment variable.
- **Mixed Precision Auto-Detection**: Automatically selects `torch.bfloat16` on Ampere+ (RTX A4000) and falls back to `torch.float16` on Volta (NTU CCDS TC1 Tesla V100).
- **No Dual-Framework VRAM Contention**: OCR line detection runs offline on CPU (`rapidocr-onnxruntime`) and caches to `data/cache/`.
- **CPU & Network Safety**: `OMP_NUM_THREADS=4`, `num_workers<=6`, Web UI strictly bound to `127.0.0.1:18600`.
