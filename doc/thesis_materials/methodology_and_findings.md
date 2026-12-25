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

### Step 4c 人工校正行内作者边界

在透视拉直后的文本行上共享相邻作者区间的端点。交互时将指针投影到选区中轴，按相对位置换算回行内坐标，再通过行四边形的上下边插值绘制结果。移动、切分和局部合并均在同一行内完成，保留区间外端点。真值与结构化导出读取校正后的区间。切分时若创建新作者，优先聚合中心位于右段的已有窗口，极短片段回退至重叠最大的窗口，可能混入相邻笔迹。正式评测前需人工复核。人工操作计数包括边界编辑，不包括图片或作者改名。

## 手写接龙正文重建初试（2026-12-23）

将作者区间对应的多边形矫正到 48 像素高，用 RapidOCR 在 CPU 上逐区识别。按页序、行号和区间起点排序，同一行的不同作者片段保留独立归属。按页估计左右边界与中位行高，结合缩进、行距、上一行余白及句末标点推断段落。人工指定的连接方式优先于规则。作者切换与段落切换可以独立发生。

《道夫》6 页共 131 个区域，自动版生成 73 段，视觉校对副本生成 71 段并标记 6 处场景分隔。两版保留相同的机器原文。尚有 17 个区域需要复核，这次试用仅验证流程，不能据此估计识别准确率或断段准确率。

## 可逆样本记忆与跨页纠偏试验（2026-12-24）

工作台按页序重放当前归属的区域。取完全位于区域内的窗口，按稳健聚合保留比例 0.75 计算一个代表向量。没有完整窗口的短段只保留身份。以参考库为初始条件，有可用确认样本或参考原型的作者只接受人工贡献；其他作者使用自动样本。每次从头重放，撤回某段时该段在旧作者下的贡献随之消失。参考库本身没有可追溯的历史窗口。推理过程在临时记忆中仍可在线更新。

用《数学with参考》v3 前两页 25、24 个区域作为用户核实的真值。归档 SHA-256 为 95838383818707fce2267f9baadf7e6ecc178b4f086e9a59c2347e6e9aeec9e5。运行 scripts.evaluate_writer_feedback，仅保留原始参考工程《测试》的两位作者、检测框与缓存特征。清空当前工程的记忆与手工覆盖后重新预测，后两页不参与。每 16 像素采样，以匈牙利匹配对齐身份后评分。两页连续自动推理共 2331 点，准确率 58.04%，ARI 0.3754。

| 第一页处理策略 | 第二页准确率 | 第二页 ARI | 第二页预测人数 / 真值 |
|---|---:|---:|---:|
| 原始在线推理 | 65.93% | 0.5342 | 3 / 4 |
| 按自动标注重建 | 65.93% | 0.5342 | 3 / 4 |
| 旧式追加错误区域的正确样本 | 65.93% | 0.5342 | 3 / 4 |
| 追加整页正确样本，保留旧贡献 | 65.93% | 0.5342 | 3 / 4 |
| 按整页确认归属重建 | 72.03% | 0.5650 | 3 / 4 |

第二页留出 1180 个采样点，单独匹配身份。追加式对照按阅读顺序模拟，不复现用户点击顺序。该结果衡量已检测区域的作者聚类，无法衡量直接认出姓名、漏检或 OCR。只有一个留出页，同一行采样点相关，不能据此断言普遍提升。需要在独立书籍与不同作者组合上重复实验。

## Step 4e.2 四书分段消融初试（2026-12-24）

冻结数学2 v7、生物节选 v3、薇茜 v2、道夫 v2。16 页，2877 个已有窗口，372 个归属区域，4 个背景印刷区域参与路由但不计手写归属分。共 14900 个采样点。数学2 第 2 页有相邻同作者区域，不能计为换人。每本书清空记忆，依次处理各页，禁用人工覆盖、已存原型及工程个性化参数。沿用项目缓存的训练后 512 维特征。每 16 像素采样，整书一次匈牙利匹配，四书等权。行内换人按同一行内 64 像素容差一对一匹配。只评价已检测行，不评价 OCR、漏检或人名预测。

主扫描 159 组。阈值为 0.40、0.52、0.64。S0 使用现有图平滑和未知类门控。其余 13 种分段设置各配多原型、归一化累积单中心、1-NN 或阈值内 3-NN 多数票（平票取最近）。S2 扫描全局惩罚 0.25、0.55、1.1、1.65、3.3。S5 在每个候选切点按两侧是否换行选择惩罚，行内 2.2，跨行扫描 0、0.25、0.55、1.1、1.65，最短段仍为 4。S3 每行单独运行 DP，短行可独立成段。S1 多原型预测与原始路由器逐区域核对。另补测 11 组行内最短段长与惩罚组合。共 680 次按书评测。

| 策略（默认多原型、阈值 0.52） | 数学2 | 生物节选 | 薇茜 | 道夫 | 平均 | 行内命中 / 误切 |
|---|---:|---:|---:|---:|---:|---:|
| S0 逐窗口 | 62.92 | 90.31 | 84.77 | 78.96 | 79.24 | 3 / 144 |
| S1 全局 2.2 | 79.57 | 99.63 | 95.52 | 70.84 | 86.39 | 2 / 2 |
| S2 全局 1.1 | 91.47 | 99.23 | 82.87 | 56.94 | 82.63 | 2 / 11 |
| S3 行级 2.2 | 97.99 | 90.84 | 87.57 | 65.45 | 85.46 | 0 / 0 |
| S4 整行 | 97.99 | 90.84 | 87.57 | 65.45 | 85.46 | 0 / 0 |
| S5 跨行 1.1 | 95.59 | 98.46 | 90.15 | 68.50 | 88.17 | 0 / 0 |

全局 3.3、阈值 0.64 的多原型、单中心及 1-NN 在四书上均达到 93.95%，但数学2 只有 76.19%。固定全局 2.2、阈值 0.52，切换单中心后从 86.39% 到 90.82%，增益仅来自道夫。按三书宏平均选主扫描配置，同分取枚举首项，余书验证的四折均值 80.25%。四书均参与开发，作者也有重合，留书检验仅说明参数敏感性，不能当作未见作者泛化结果。

四处真切换均在生物节选，所在行分别有 6、8、6、10 个窗口。行级最短段长 4 使两处无法切开。改为最短 2、惩罚 0.25 后命中 3 处却误切 53 处。仅减小段长而保持 2.2 时仍未命中。新增样本应独立留出，分开统计短侧长度、作者对及误切率。

## Step 5.1–5.2 Paired short-ink intervention

[Protocol, snapshot identifiers and results](step5/README.md). The same 336 training writers, 15-epoch schedule and seeded sampling streams are used twice. The intervention occasionally replaces the unaugmented patch with a contiguous, native-scale fragment on a background canvas. Both groups receive the original appearance perturbations. The deployed checkpoint remains a separate historical reference. New manuscript defects are evaluated individually and disabled during this comparison.

Use three separate endpoints. First measure nearest-neighbor retrieval with controlled query width. Second measure natural short queries against known authors in the same book, reporting signature counts and the number of eligible samples. Third measure cold-start attribution with unchanged global segmentation. The first two endpoints assume a labeled gallery. The last must discover identities online. All manuscript features are recomputed from the frozen scans. Neither validation writers used for checkpoint selection nor previously explored manuscripts constitute a new blind test.

In the first paired run (seed 42), 64-pixel retrieval rose from 210/664 to 246/664 (+5.42 percentage points, conditional paired writer bootstrap interval +1.51 to +9.64). Retrieval under the original augmentation pipeline fell by 4.07 points. Natural short queries improved from 38/52 to 41/52, but the eight-signature subset fell from 5/8 to 4/8. The four-book macro attribution score moved from 86.56% to 86.84%, concealing opposite shifts for Dove (+17.73 points) and VX (−14.44 points). Both trained models missed both annotated within-line changes in the challenge book. Keep the production encoder and isolate segmentation errors before scaling up.
