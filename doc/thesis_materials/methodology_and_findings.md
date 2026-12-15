# TopoProto — Thesis Methodology, Formulations & Experimental Findings

> Living paper-material archive maintained alongside code milestones. Sections below can be adapted directly into the FYP thesis (Methodology, Experiments, Ablation Studies, and Error Analysis).

---

## 1. Problem Formulation & Domain-Agnostic Abstraction

Let a continuous spatio-temporal observation stream be represented by a `TokenBatch` $(Z, G)$, where:
- $Z = [z_0, z_1, \dots, z_{N-1}] \in \mathbb{R}^{N \times D}$ denotes L2-normalized token embeddings ($\|z_t\|_2 = 1$);
- $G = (V, E, W)$ denotes the topological adjacency graph encoding local continuity (2D reading-order adjacency across sub-line handwriting windows, or 1D temporal adjacency across embodied/VLA video frames).

Our objective is **Open-World Online Attribution & Discovery**: partition $(Z, G)$ into coherent author/skill segments, assign each segment to an existing class in a dynamic prototype memory $\mathcal{M} = \{c_k\}_{k=0}^{K-1}$, or dynamically expand $K \to K+1$ upon encountering an out-of-distribution (OOD) writer/skill, while supporting deterministic Human-in-the-Loop (HITL) memory editing.

---

## 2. Core Middleware (`core/`): Two-Stage Segment-then-Route

### 2.1 Motivation (Why Token-Level Greedy Routing Fails)
In `core/` v0.1 (`routing_mode="token"`), each noisy local token $z_t$ (e.g., a 3–5 character sliding window with single-window verification EER $\approx 8\%$) is routed independently against a single global novelty threshold $\tau$. Empirical evaluation on real multi-author scans revealed two fundamental failure modes:
1. **Threshold-Fragility Trade-off**: Tightening $\tau$ preserves genuine short turns (e.g., a 1-line cameo writer on `shengwu_p39`), whereas loosening $\tau$ to suppress within-line over-segmentation on domain-shifted pages (`vx1_p1`) swallows the 1-line cameo.
2. **Boundary / Glitch Over-Splitting**: Crossed-out scribbles, dense punctuation, or mixed transition windows straddling an author boundary fall below $\tau$ and fracture coherent paragraphs.

### 2.2 Stage A: Exact Spherical Changepoint Segmentation via Dynamic Programming
Instead of making greedy per-token OOD decisions, we first partition the ordered stream $Z$ into contiguous coherent segments $0 = s_0 < s_1 < \dots < s_M = N$ by minimizing a penalized spherical Potts energy:

$$\min_{0 = s_0 < s_1 < \dots < s_M = N} \sum_{m=0}^{M-1} \Big( \mathcal{C}(s_m, s_{m+1}) + \lambda \Big), \quad \text{s.t. } s_{m+1} - s_m \ge L_{\min}$$

where $\mathcal{C}(a, b)$ is the **intra-segment spherical cosine dispersion** around the segment's unit mean direction $\hat{\mu}_{a:b} = \frac{\sum_{t=a}^{b-1} z_t}{\|\sum_{t=a}^{b-1} z_t\|_2}$. Because $\|z_t\|_2 = 1$, $\mathcal{C}(a, b)$ admits an **exact $O(D)$ closed form** using prefix sums $P[k] = \sum_{t=0}^{k-1} z_t$:

$$\mathcal{C}(a, b) = \sum_{t=a}^{b-1} \left(1 - z_t^\top \hat{\mu}_{a:b}\right) = (b - a) - \|P[b] - P[a]\|_2$$

- **Switch penalty $\lambda$** suppresses noise-induced micro-splits inside homogeneous paragraphs while cleanly firing at genuine writer/skill transitions (including mid-line switches).
- **Minimum segment length $L_{\min}$** prevents isolated 1–2 token boundary/strikethrough glitches from forming spurious segments, while still allowing short 1-line turns ($L \ge 4$ overlapping windows).
- Complexity: $O(N^2 D)$ exact DP runs in **$< 10\text{ ms}$** per page ($N \approx 200, D = 512$) in pure NumPy.

### 2.3 Stage B: Robust Trimmed Segment Pooling & Dynamic Multi-Prototype Routing
For each discovered segment $S_m = [s_m, s_{m+1})$:
1. **Robust Trimmed Mean Pooling**: Compute initial mean $\mu_0 = \text{norm}(\frac{1}{|S_m|}\sum_{t \in S_m} z_t)$, rank tokens by $z_t^\top \mu_0$, and re-average only the top $\rho = 70\%$ most coherent tokens into $\bar{z}_m$. This rejects mixed boundary windows and localized strikethroughs, boosting embedding SNR by $\sim\sqrt{|S_m|}$.
2. **Open-World Routing & Multi-Prototype Memory**: Match $\bar{z}_m$ against $\mathcal{M}$ via cosine similarity. If $\max_k s(\bar{z}_m, c_k) \ge \tau$, assign $S_m$ to $k^*$ and update $c_{k^*}$ via EMA (or spawn a sub-prototype when intra-class similarity falls below $\tau_{\text{sub}}$ to capture style drift). Otherwise, expand $K \to K+1$.

---

## 3. Disentangled Handwriting Style Encoder (`adapters/handwriting/`)

- **Architecture**: ImageNet-pretrained `ConvNeXt-Tiny` (identical backbone to Baseline 1 for strict controlled ablation) + learnable **GeM2d Pooling** ($p=3.0$) + `LayerNorm` + `Dropout(0.2)` + `Linear(768 -> 512)` + `BatchNorm1d` + L2 normalization.
- **Training Objective**: **Sub-Center ArcFace** ($K_{\text{sub}}=2$ sub-centers per writer, scale $s=30.0$, angular margin $m=0.35$) trained on official **CASIA-HWDB 2.0** (`HWDB2.0Train`: 336 writers, 16,304 lines; evaluated zero-shot on `HWDB2.0Test`: 83 **completely unseen** writers, 4,122 lines).
- **Domain-Gap Disentanglement Augmentations**: Online synthesis of solid/dotted notebook ruled lines, random ink intensity (faint pencil to deep gel pen) & blue/black hue shifts, paper tint & lighting gradients, back-page bleed-through, morphological stroke-width jitter, and low-resolution scan downsampling.

---

## 4. Quantitative & Qualitative Ablation Results (Step 3 vs. Step 4a)

### 4.1 Zero-Shot Unseen-Writer Verification (`HWDB2.0Test`, 83 Unseen Writers, 4,000 Pairs)

| Method | Backbone | Unseen ROC-AUC ↑ | Unseen EER ↓ | Same-Writer Cos ↑ | Diff-Writer Cos ↓ | Separation Margin ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (Epoch 0)** | Frozen ImageNet `ConvNeXt-Tiny` | `0.6262` | `40.15%` | `0.9109` | `0.8853` | `+0.0257` |
| **Step 4a (Epoch 14)** | CASIA-HWDB + Aug + Sub-Center ArcFace | **`0.9744`** | **`7.87%`** | **`0.5411`** | **`0.0075`** | **`+0.5335` (20.8×)** |

### 4.2 Qualitative Ablation on Real High-School Relay Novel Scans (`golden_novel/`)

| Pipeline Variant | `shengwu_p36~p40` (Same-Ink Multi-Writer + 1-Line Cameo on `p39`) | `vx1_p1` (High-Res Dotted Paper, 4 Distinct Styles + Strikethrough) |
| :--- | :--- | :--- |
| **Baseline 1** (Frozen + Token `core/`) | Collapses nearly all black-pen writers into 1 class; misses `p39` line 2. | Separates ink contrast (pencil vs. pen) only; lumps bold & fine black pen together. |
| **Step 4a-v1** (Trained + Token `core/`) | `p39` line 2 recovered; sensitive to $\tau$ (`0.38` keeps `p39` cameo but fragments `vx1_p1`; `0.28` swallows `p39` cameo). | Severe within-line rainbow over-segmentation (40 fragmented spans across 24 lines). |
| **Step 4a-v2** (Trained + **Segment-then-Route DP `core/`**) | **Surgically isolates the 1-line cameo on `p39`** while keeping surrounding paragraphs clean (`24–26` spans/page). | **Zero within-line fragmentation (`24` clean spans for `24` lines)**: cleanly separates printed header, pencil (7 lines), bold black pen (5 lines), fine black pen (5 lines), and bottom cursive (4 lines). |

---

## 5. Observed Limitations & Future Work (For Thesis Discussion)
1. **Heavy Strikethrough / Crossed-Out Lines**: On `vx1_p1` line 22 (heavily scribbled out), the dense black bar creates an out-of-distribution visual texture that forms a 1-line outlier segment; solvable via synthetic strikethrough augmentation in training and 1-click HITL merging in Step 4b.
2. **Dataset Scale**: Current encoder used only `HWDB 2.0` (336 writers); scaling to `HWDB 2.0 + 2.1 + 2.2` (~1,020 writers) on NTU CCDS TC1 (V100 32GB) will further reduce single-window EER.
3. **Quantitative Page-Level Benchmark**: Next step adds lightweight human ground-truth annotations on `golden_novel/` to report exact page-level ARI, NMI, and HITL click-reduction metrics (including direct comparison against frontier MLLMs such as GPT-6.3 Astra on accuracy, latency, privacy, and cost).
