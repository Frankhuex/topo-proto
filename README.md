# TopoProto

Start with the [thesis plan, evidence and embodied transfer protocol](doc/thesis_materials/THESIS_PLAN.md). Step 6 will test the unchanged core on robot demonstrations and frozen VLA representations. Only synthetic temporal inputs have been tested so far.

See the [Step 4f studio guide](doc/HANDOVER_GUIDE.md#step-4f-作者识别与实验工作台) for segmentation, local reruns and independent experiments.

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
├── app/                          # Step 4b: HITL Interactive Web Annotation Studio (port 32001)
│   ├── config.py                 # Default host/port guard (127.0.0.1:18600)
│   ├── session.py                # Multi-page HITL session, idle GPU VRAM unload, MLLM & GT export
│   ├── server.py                 # FastAPI backend API
│   └── static/index.html         # Interactive clickable SVG polygon annotation UI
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
Downloads `HWDB2.0Train.zip` (336 writers) & `HWDB2.0Test.zip` (83 unseen writers) and extracts height-64 text-line PNGs + manifests to `data/casia_hwdb/processed/` (ignored by git):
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

### 5. Launch Interactive HITL Web Annotation UI (`scripts/05_launch_hitl_ui.sh`)
Starts the FastAPI HITL studio on `0.0.0.0:32001` without authentication, independently of the gallery on port 32000 (unloads GPU VRAM when idle; supports clicking any span to reassign, merging authors, uploading new pages, exporting MLLM `[Author_ID, BBox, Text]` JSON, and saving Ground Truth):
```bash
uv sync --extra dev --extra handwriting --extra ui
bash scripts/05_launch_hitl_ui.sh
```

The home page is a public project library. Anyone with access to the service can view, edit and download saved projects, including scans, names and embeddings. New projects are published on creation. Imported archives stay in an editing session until explicitly published. Press Ctrl+S to save a snapshot. The server keeps the latest five revisions per project in `data/cloud/projects.sqlite3`. Back up this database separately.

Each editor tab works on its own copy. Presence labels are self-selected nicknames. If another visitor saves first, save a copy or reopen the project. Unsaved changes and undo history do not survive a server restart. Run a single app process for session and presence tracking. Ground truth is downloaded to the browser. Verify page IDs against the benchmark images before installing it in the evaluation directory.

### 6. Run Quantitative 3-Way Thesis Ablation (`scripts/06_run_ablation_eval.sh`)
Computes ARI, NMI, Hungarian Accuracy, DiR, and Author-Count $K$ Error across Baseline 1, Step 4a-v1, and Step 4a-v2 using `data/golden_novel/ground_truth.json`:
```bash
bash scripts/06_run_ablation_eval.sh
```

---

## Shared-Server & Multi-Platform Safeguards
- **GPU VRAM Cap**: `VRAM_FRACTION=0.75` default (~12 GB on RTX A4000), configurable via environment variable.
- **Mixed Precision Auto-Detection**: Automatically selects `torch.bfloat16` on Ampere+ (RTX A4000) and falls back to `torch.float16` on Volta (NTU CCDS TC1 Tesla V100).
- **No Dual-Framework VRAM Contention**: OCR line detection runs offline on CPU (`rapidocr-onnxruntime`) and caches to `data/cache/`.
- **CPU & Network Safety**: `OMP_NUM_THREADS=4`, `num_workers<=6`, set `TOPO_PROTO_HOST=127.0.0.1` for local-only studio access.

## Step 4d 正文校对与阅读预览

在工程列表打开「校对」，选择全书缺失区域、本页缺失区域或重新识别本页，点击「OCR 与自动排版」。点原稿文字框定位到对应编辑框。展开「OCR 原文」可对照或恢复机器结果。重跑会替换机器原文，保留手改正文。

选择「接上文」可跨页续写，Enter 可在框内分段。可指定新段落、场景分隔、新章节或忽略此框。用「待核备注」逐条检查疑难处，在「阅读预览」点击正文回到原稿。使用 Ctrl+S 保存到云端。

「下载 BambooPress JSON」仅包含阅读数据。请另存完整工程 ZIP 以保留扫描图片、作者标注、机器原文、人工修改和文字来源。建议先确定作者边界再校对，改动边界后新区域需重新识别并检查。

## Agent 接入

[TopoProto SKILL.md](skills/topoproto/SKILL.md) 可独立提供给支持 HTTP 的 Agent。设置 TOPOPROTO_URL 指向工作台根地址。同机默认使用 http://127.0.0.1:32001。

## Step 4e 可逆作者记忆

在「作者标注」选择区域，点「确认作者」，或逐页核实后点「确认整页作者」。改标也会确认归属。确认作者与正文校对里的文字核对相互独立。分界调整锁定该行的几何标注，改变范围后请再次确认作者。

「重建作者库」默认只重算笔迹、清理闲置的非参考身份。勾选重新识别会从参考原型和确认样本出发重跑未锁定行，可能产生新作者和不同分界。先看预览统计，应用后可 Ctrl+Z 撤销，Ctrl+S 才保存到云端。旧工程在重建前可先下载备份。

若 ZIP 的前两页已由人工完整核实，可用下列命令在本地比较第一页纠偏对第二页的作用。使用已缓存的窗口特征，无需训练或上传原图。

```bash
uv run python -m scripts.evaluate_writer_feedback path/to/verified.topo.zip
```

在「作者标注」右键图片列表中的一页或点 ×，预览后确认删除。默认保留其余标注并重建作者库。可选重跑未锁定行。当前工作区支持 Ctrl+Z 恢复图片、正文与记忆。云端旧版本仍可能包含已删除的图片。

点击作者列表左侧的色块，可选预设、系统取色器或输入 #RRGGBB。颜色在工程内跨页统一，支持恢复自动、撤销及随工程保存。颜色不参与作者识别。

## Step 4e.2 分段实验

将每本已核实的独立工程 ZIP 各一份放入 outputs/4e/ablation/input，运行 `bash scripts/07_run_segmentation_study.sh`。输入须使用同一编码器和 64/256/64 窗口规格。脚本只用缓存特征、窗口几何预测，按工程整书评分。输出目录包含 report.html、scores.csv、summary.csv、leave_one_book_out.csv 和记录归档摘要的 manifest.json。不要混入重复副本。实验不改工作台配置。

## Step 5.1–5.2 短笔迹编码器实验

在仓库根目录运行。先用已有的 HWDB 2.0 train/test 清单与图像训练短笔迹组及配对对照，再用同一协议评测线上、对照、短笔迹三份权重。

```bash
bash scripts/08_train_short_ink.sh
bash scripts/09_benchmark_encoder.sh
```

默认使用 outputs/step5/s42。重新训练请给两条命令指定相同的新 RUN_ID，避免覆盖。训练脚本支持 SEED 和 EPOCHS。完整评测需要本地私人快照 outputs/4e/ablation/input 下四书及 outputs/4e/wzy/v2.zip，不修改 32001 在线权重或任何工程。详见[协议和结果](doc/thesis_materials/step5/README.md)。
