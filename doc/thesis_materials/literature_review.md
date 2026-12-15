# TopoProto — Literature Review, Experimental Protocols & Research Gaps

> Maintained for Chapter 2 (*Related Work*) and Chapter 4 (*Experimental Design*) of the FYP thesis. Covers 4 intersecting domains (2020–2026).

---

## 1. Domain A: Offline Writer Identification & Multi-Writer Document Segmentation

### Representative Literature
| Paper / System | Venue / Year | Core Architecture | Datasets & Protocol | Primary Metrics | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepWriter** (Xing & Qiao) | arXiv / ICDAR | Multi-stream CNN on local handwriting patches; cross-lingual joint training | IAM (English), CASIA-HWDB (Chinese) — **single writer per page** | Top-1 / Top-5 Identification Acc | Assumes whole page belongs to 1 known writer; closed-set classification. |
| **FragNet** (He & Schomaker) | IEEE TIFS 2020 | Feature pyramid + deep fragment pathway on word/patch crops | IAM, CVL, Firemaker, CERUG-EN — word-level retrieval | Top-1 Acc, mAP | Evaluates isolated pre-segmented words; no multi-writer page segmentation or online memory. |
| **GR-RNN** (He et al.) | Pattern Recognition 2021 | Global-context residual pooling + RNN over sequential fragment features | IAM, CVL, CASIA-HWDB — line/page-level writer ID | Top-1 Acc, mAP | Fixed closed-set or offline retrieval; does not detect mid-line writer transitions. |
| **Swin-WI / ResNeSt-50** | ICDAR / 2024 | Swin Transformer + ResNeSt-50 hybrid for multi-script patch style | ICDAR 2011/2013, multi-script benchmarks | Top-1, mAP | Heavy compute; lacks open-world clustering & interactive correction. |
| **Open-Set Sequential Multi-Writer Segmentation** (Asif et al.) | arXiv:2612.04190 (Dec 2026) | Patch/line deep style encoder + offline clustering (AHC/Spectral) for multi-writer pages | Custom open-set Bengali multi-writer corpus | ARI, NMI, Pairwise F1, Diarization Error Rate (DiR) | Offline page-level clustering without sub-line mid-line switching, cross-page online prototype memory, or HITL feedback. |

### Takeaway for Our Experimental Design
- **Standard Verification Protocol**: Train on writer-disjoint split (`HWDB2.0Train`: 336 writers), evaluate Zero-Shot on unseen writers (`HWDB2.0Test`: 83 writers) using **ROC-AUC** and **EER** (already implemented in `scripts/train_style_encoder.py`!).
- **Standard Multi-Writer Page Protocol**: Report **ARI**, **NMI**, **Author-count $K$ error**, and **Diarization Error Rate (DiR)** on real multi-author pages (`golden_novel/`).

---

## 2. Domain B: Online / On-the-Fly Generalized Category Discovery (OCD) & Dynamic Prototype Memory

### Representative Literature
| Paper / System | Venue / Year | Core Mechanism | Datasets & Protocol | Experimental Objective | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PHE** (Prototypical Hash Encoding) | NeurIPS | Dynamic hash centers + category prototypes via Hamming distance | Fine-grained streaming benchmarks (CUB, Stanford Cars, ImageNet) | Instant online known/novel assignment | Hash quantization suffers information loss and **category explosion** (over-splitting 1 class into many pseudo-classes). |
| **DEAN / OCGCD** | ECCV 2024 | Energy-guided contrastive loss + variance feature augmentation | Streaming class emergence & deletion | Continual open-world category discovery | Assumes i.i.d. shuffled image streams; ignores spatial/temporal adjacency. |
| **DURA** | 2025 / 2026 | Dual-stage unknown-aware representation adaptation + dynamic prototype memory | Streaming fine-grained visual discovery | Bridge offline representation with online streaming | Requires test-time encoder updates (costly & risks drift on small noisy patches). |
| **PACO** | 2026 | Tree-structured online decision (`route` / `attach-vs-create`) + online calibration | On-the-fly category discovery streams | Replace static offline thresholds with calibrated prototype decisions | Still operates per-sample without spatio-temporal changepoint segmentation. |
| **TALON** | CVPR 2026 | Test-time adaptive learning + semantic-aware prototype update | Streaming OCD benchmarks | Explicitly mitigate **category explosion** in streaming discovery | Designed for independent image streams; no topological graph $G$ prior or HITL merge/split hooks. |

### Research Gap Addressed by `TopoProto`
Every 2024–2026 OCD method assumes **i.i.d. independent image streams**. In real handwritten pages and robotic video streams, consecutive tokens exhibit strong **spatio-temporal continuity**. Applying i.i.d. OCD directly causes severe **category explosion** (as we empirically observed in Step 4a-v1 on `vx1_p1`!). `TopoProto` solves this via **Two-Stage Segment-then-Route** (exact $O(D)$ spherical DP changepoint segmentation + 70% trimmed robust pooling) before dynamic multi-prototype routing.

---

## 3. Domain C: Unsupervised Skill Segmentation & Discrete Codebooks in Embodied / VLA Robotics

### Representative Literature
| Paper / System | Venue / Year | Core Mechanism | Benchmarks | Experimental Objective | Key Limitation / Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **QueST** | NeurIPS | Self-supervised VQ codebook for reusable temporal skill abstractions | **LIBERO** (lifelong robot manipulation) | Compress continuous trajectories into discrete skill tokens | **Static fixed-size codebook** ($K$ fixed during pretraining); cannot dynamically spawn unseen skills ($K \to K+1$) at test time. |
| **HAMSTER** | 2025 | Hierarchical VLA mapping high-level discrete paths to low-level control | Long-horizon manipulation | Bridge System-2 high-level planning with low-level control | Relies on offline pre-segmented/learned waypoints rather than online open-world discovery. |
| **iFlyBot-VLA** | Late 2025 | Dual-level latent action model + frequency/codebook discrete action tokens | Cross-embodiment manipulation, LIBERO | Unified latent intention + discrete action tokenization | Fixed discrete vocabulary; heavy pretraining required to add new primitives. |
| **RoboSegNet** | CVF 2025 / 2026 | Cross-modal transformer fusing DINO visual streams + proprioception | **LIBERO**, Agibot | Precise frame-level trajectory transition boundary prediction | Supervised boundary predictor; does not build an online expandable prototype memory of discovered skills. |

### Research Gap Addressed by `TopoProto`
Existing VLA skill tokenizers use **fixed-size VQ codebooks** (incapable of online $K \to K+1$ expansion without retraining) or supervised boundary detectors. `TopoProto`'s `core/` transfers **with zero code modifications** onto frozen DINOv2 / kinematic 1D trajectory streams (e.g., LIBERO / BridgeData V2), providing **unsupervised DP skill boundary segmentation + dynamically expandable skill prototypes** in `< 10 ms` on CPU.

---

## 4. Domain D: Human-in-the-Loop (HITL) Attribution & Complementarity with Frontier MLLMs

- **Frontier MLLMs (e.g., GPT-6.3 Astra, 2026)** feature native audio/video perception and 1M-token context windows, enabling impressive qualitative reasoning on 1–2 clean pages.
- **Structural Gaps of Black-Box Cloud MLLMs**:
  1. **Pixel-level localization drift & cross-page ID inconsistency** across 50–100+ page manuscripts;
  2. **Non-editable black-box memory**: corrections via prompt engineering do not deterministically update an auditable prototype bank;
  3. **Latency, cost, and privacy**: seconds-per-page cloud API calls are unsuitable for private manuscripts or 10–50 Hz real-time robotic control.
- **TopoProto's Complementary Role**: Acts as an **explicit, editable, sub-second local "external hippocampus"** (`< 0.1s/page`, `$0` cost, 100% offline privacy) that outputs deterministic `[Author_ID, BBox, Text]` structures for downstream MLLM semantic analysis.

---

## 5. Four Recommended Thesis Experimental Protocols (Directly Actionable)

1. **Protocol 1 — Zero-Shot Unseen-Writer Metric Learning Benchmark (`CASIA-HWDB 2.0`)**:
   - Train on 336 writers, evaluate on 83 completely unseen writers (4,000 balanced pairs).
   - Metrics: **ROC-AUC**, **EER**, **Cosine Separation Margin** (already achieved: `AUC 0.6262 -> 0.9744`, `EER 40.15% -> 7.87%`).
2. **Protocol 2 — Real-World Multi-Writer Page Diarization (`golden_novel/`)**:
   - Evaluate on real scanned relay-novel pages with lightweight human ground truth.
   - Ablations: `Baseline 1 (Frozen)` vs. `Step 4a-v1 (Trained + Token core/)` vs. `Step 4a-v2 (Trained + Segment-then-Route DP core/)`.
   - Metrics: **ARI**, **NMI**, **DiR (Diarization Error Rate)**, **Author-count $K$ error**.
3. **Protocol 3 — HITL Efficiency & Frontier MLLM Comparison**:
   - Measure **HITL correction clicks** required to reach `>98%` attribution accuracy (quantifying annotation effort reduction).
   - Benchmark against a frontier MLLM (e.g., GPT-6.3 Astra) across **BBox precision, cross-page ID consistency, latency, cost, and privacy**.
4. **Protocol 4 — Zero-Edit Cross-Modal VLA Transfer (`adapters/embodied_vla/`)**:
   - Run the **exact unmodified `core/`** on frozen DINOv2 / trajectory streams from **LIBERO** (10–20 multi-stage episodes).
   - Metrics: **Temporal Boundary F1 / IoU**, **Skill Clustering ARI/NMI**, **Unseen Skill Discovery Recall**, and **CPU latency (ms/episode)**.

---

## 6. Core Algorithms, Datasets & Open-Source Packages Used in `TopoProto`

Complete BibTeX entries are maintained in [`references.bib`](./references.bib).

| Component in `TopoProto` | Original Paper / Venue | Official Repository | How We Adapted It |
| :--- | :--- | :--- | :--- |
| **Backbone (`ConvNeXt-Tiny`)** | Liu et al., *A ConvNet for the 2020s*, **CVPR 2022** | `facebookresearch/ConvNeXt` (`torchvision`) | Controlled apples-to-apples backbone across Baseline 1 (frozen) and Step 4a (fine-tuned) on `64×256` strips. |
| **Pooling (`GeM2d`)** | Radenović et al., *Fine-tuning CNN Image Retrieval with No Human Annotation*, **TPAMI 2019** | `filipradenovic/cnnimageretrieval-pytorch` | Replaced global AvgPool with learnable $p=3.0$ GeM pooling so sparse stroke features dominate over 70% blank paper. |
| **Metric Loss (`SubCenterArcFaceHead`)** | Deng et al., *ArcFace* (**CVPR 2019**) & *Sub-center ArcFace* (**ECCV 2020**) | `deepinsight/insightface` | Used $K_{\text{sub}}=2$ sub-centers ($s=30, m=0.35$) to separate 336 writers orthogonally while tolerating intra-writer drift. |
| **Line Detector (`OfflineLineDetector`)** | Liao et al., *DBNet* (**AAAI 2020**) + PaddleOCR PP-OCRv4 | `PaddlePaddle/PaddleOCR` & `RapidAI/RapidOCR` | Runs PP-OCRv4 DBNet strictly on CPU via `onnxruntime` (`det_box_thresh=0.30, det_limit_side_len=1600`) with JSON caching to eliminate GPU VRAM contention. |
| **DP Changepoint (`segment_sequence_dp`)** | Killick et al., *Optimal Detection of Changepoints* (**JASA 2012**); Truong et al. (**Signal Processing 2020**) | `deepcharles/ruptures` (conceptual reference) | Derived an exact $O(D)$ prefix-sum closed form for spherical cosine dispersion $\mathcal{C}(a,b)=(b-a)-\|P[b]-P[a]\|_2$ in pure NumPy. |
| **Training Dataset (`CASIA-HWDB 2.0`)** | Liu et al., *CASIA Online and Offline Chinese Handwriting Databases*, **ICDAR 2011** | `nlpr.ia.ac.cn/databases/handwriting/` | Custom `.dgrl` binary parser preserving writer-disjoint train (336) / unseen test (83) splits + 7-fold notebook augmentations. |
| **Runtime Stack** | PyTorch 2 (**ASPLOS 2024**), NumPy (**Nature 2020**), scikit-learn (**JMLR 2011**), OpenCV, ONNX Runtime | Official PyPI / GitHub | Enforces `VRAM_FRACTION=0.75`, `OMP_NUM_THREADS=4`, and automatic Ampere `bf16` / Volta `fp16` detection. |

