# TopoProto 项目全量交接文档与开发规范（Handover Guide）

> **更新日期** 2026-12-25
> **仓库地址** `git@github.com:Frankhuex/topo-proto.git`，Step 5 分支 `feat/step5-encoder` 基于 main 的 df20aca（#7）。
> **本地路径**：主仓库 `/home/frank/fyp/topo-proto`；独立教学与可视化展厅（非 Git 追踪）`/home/frank/fyp/core-playground`

---

> 当前实验进度见 [Step 4e.2 结论、数据快照与下一轮验证](thesis_materials/step4e2/README.md)。保留全局 DP 默认值，新手稿独立留出。

## 1. 项目背景与核心学术立意

- **真实应用起点**：解决高中多人手写接龙小说扫描件的自动化作者归因与区域定位痛点——输入多页手写图，自动识别每页包含几位作者、各自在哪些区域（支持**行内半路换人**），跨页追踪旧作者、动态发现新作者（$K \to K+1$），并提供人机协同（HITL）交互纠偏与结构化导出。
- **核心学术抽象**：**TopoProto — 领域无关的时空开放世界原型路由与动态记忆中间件**（*Spatio-Temporal Open-World Prototype Router / Dynamic Expandable Concept Bottleneck*）。
- **最高架构铁律（1 个领域无关内核 + 2 个领域适配器）**：
  1. **`core/`（领域无关中间件内核）**：严格仅依赖 Python 标准库 + NumPy，只接收 `TokenBatch(Z ∈ R^{N×D}, Graph G)`，**严禁导入任何 `PIL`/`cv2`/`torch`/`torchvision`/`paddleocr` 等图像或 OCR 库**（由 `tests/test_core_router.py` 的 AST 静态测试强制守卫）。
  2. **`adapters/handwriting/`（主验证域，占 80% 工作量）**：旋转文本行检测、透视拉直、行内重叠滑动窗口、阅读顺序建图、解耦笔迹风格编码器、互斥计票聚合器与 `app/` HITL 交互标注工具。
  3. **`adapters/embodied_vla/`（跨模态迁移验证，占 20% 论文拔高）**：**一行不改 `core/` 代码**，仅替换前端输入为 1D 具身/VLA 特征流（如 DINOv2 + LIBERO/BridgeData 轨迹），验证技能原语切分与动态码本扩容的通用性。

---

## 2. 服务器硬件配置与工程红线（必须严格遵守）

### 2.1 双平台硬件环境
| 平台 | 角色 | 硬件规格 | 混合精度 |
| :--- | :--- | :--- | :--- |
| **当前私人共用 Linux 服务器** | 主力开发、训练与交互演示 | Ubuntu 24.04.5 LTS, 1× **RTX A4000 (16GB, Ampere)**, Driver 580.196, 24 逻辑线程, 62 GiB RAM, 1TB NVMe (~809GB 可用) | 原生 `torch.bfloat16` |
| **NTU CCDS TC1 集群** | 备用大规模并发消融/大显存 | SLURM `sbatch`, **Tesla V100 (32GB, Volta)** | 自动回退 `torch.float16` |

### 2.2 不可违背的 6 条安全与多用户礼貌规范
1. **GPU 显存硬上限**：所有训练/推理入口在 CUDA 初始化前**必须**调用 `utils.resource_guard.configure_runtime()`，默认 `VRAM_FRACTION=0.75`（约 12GB，支持环境变量覆盖）。
2. **混合精度自动兼容**：统一调用 `utils.resource_guard.get_amp_dtype()`，严禁硬编码 `bfloat16`（保障 V100 兼容）。
3. **杜绝双框架常驻抢显存**：OCR 文本行检测（`rapidocr-onnxruntime`）一律在 **CPU** 离线运行并缓存到 `data/cache/`；Web 服务编码完必须调用 `encoder.unload()` / `release_gpu_memory()`（当前 HITL 空闲显存实测仅 **~267 MiB / 16376 MiB**）。
4. **CPU 礼貌限流**：`OMP_NUM_THREADS=4`，PyTorch `DataLoader` 默认 `num_workers=4`（硬上限 `<= 6`）。
5. **目录与网络隔离**：个人主目录保持 `chmod 700 ~`。展厅独立运行在 32000，主项目启动脚本显式开放 32001，无鉴权。两个服务不做反向代理。
6. **Git 与隐私隔离**：
   - 使用 `uv` 管理 Python 3.11 环境（无 conda），提交代码须保持 `pyproject.toml` 与 `uv.lock` 同步；
   - SSH 推送走 `~/.ssh/frank_gh`（已配置在本地仓库 `core.sshCommand`）；
   - **严禁**将 `data/`（私人扫描图、CASIA-HWDB 数据集）、`checkpoints/`（`.pt` 权重）、`outputs/` 提交进 Git；
   - 每个里程碑开独立 `feat/*` 分支开发 → 通过 `uv run pytest -v` → 推送并由用户于 GitHub 网页审核合入 `main`。

---

## 3. 迄今已完成工作全量清单（Step 1 → Step 4b）

### 3.1 里程碑完成表
| 阶段 | 状态 | 分支 / PR | 核心产出与关键验证结果 |
| :--- | :---: | :--- | :--- |
| **Step 1：骨架与护栏** | ✅ 已合入 `main` | PR #1 (`aa9bba4`) | `uv` Python 3.11.18 + `torch 2.6.0+cu124`；`utils/resource_guard.py`；领域无关 `core/` v0.1（余弦匹配 + OOD 连续性防幽灵门槛 `min_novel_run` + 图拓扑平滑 + 多原型记忆库）；1D VLA 与 2D 手写合成单测。 |
| **Step 2：黄金测试集** | ✅ 已就位 | 本地 `data/golden_novel/` | 放入 6 张真实高中接龙小说扫描图：`shengwu_p36 ~ p40`（连续 5 页，460~760px 宽）与 `vx1_p1`（2380×3364 高清，含铅笔/粗黑笔/细黑笔/草书 4 种笔迹与点状横格线、涂改行）。 |
| **Step 3：Baseline 1** | ✅ 已合入 `main` | PR #2 (`d6ed9dc`) | 纯 CPU RapidOCR PP-OCRv4 DBNet 旋转文本行检测 + JSON 缓存 + 透视拉直（`H=64`）+ 重叠滑窗（`W=256, S=64`）+ 冻结 ImageNet `ConvNeXt-Tiny` + 步长计票互斥 `AuthorSpan` 原图逆映射渲染。 |
| **Step 4a：解耦风格编码器 & `core/` v0.2** | ✅ 已合入 `main` | PR #3 (`a52fe2f`, `e2b44d1`) | ① 修复 `shengwu_p39` 第 2 行漏检（`det_box_thresh=0.30, det_limit_side_len=1600`，22→24 行）；<br>② 下载并解析官方 **CASIA-HWDB 2.0**（336 训练作者 16,304 行 / 83 未见零样本测试作者 4,122 行）；<br>③ 实现 7 重现实笔记本解耦数据增强（横格/点状线、铅笔-水笔墨水深度、纸底光照、透墨、形态学笔画粗细、低清降采样、微旋转）；<br>④ 在 A4000 训练 `ConvNeXt-Tiny + GeM2d + 512-D Sub-Center ArcFace (K=2)`（15 Epochs，4m22s），零样本未见作者 **ROC-AUC `0.6262 → 0.9744`**、**EER `40.15% → 7.87%`**、**余弦分离间隔 `0.0257 → +0.5335`（20.8×）**；<br>⑤ 将 `core/` 升级为 **Two-Stage `Segment-then-Route`（前缀和 $O(D)$ 球面余弦方差精确 DP 变点切分 + 70% 截尾鲁棒段池化）**：`vx1_p1` 从 40 块彩虹碎片降为 24 块干净整段（4 种笔迹精准分离），同时完整保住 `shengwu_p39` 单行作者 `"什么道夫计划..."`。 |
| **论文文献与引用库** | ✅ 已合入 `main` | `f06171b`, `4a00524` | 沉淀 2020–2026 四大领域文献调研（ICDAR / CVPR 2026 TALON / PACO / DURA / ECCV 2024 DEAN / NeurIPS QueST / CVF RoboSegNet / arXiv:2612.04190）、4 大 Research Gaps、4 套标准实验协议与完整 `references.bib`。 |
| **Step 4b：HITL 标注工作台 & 量化评测** | 🟡 待合入 PR | `feat/step4b-hitl-ui` (`f61aef2` → `a84cfb7`) | ① FastAPI + 原生点击式 SVG 多边形标注工作台（`0.0.0.0:32001`），支持点击任意彩框改标/新建作者、一键合并作者、自定义中文昵称、实时 `<50ms` 调参重路由、上传新页；<br>② 30 步 **Undo 撤销栈 + `Ctrl+Z`**；<br>③ **客户端便携式 `.topo.zip` 工程管理**（导出含 `project.json + embeddings.npz + images/*`；加载零 GPU 秒开；新建项目支持上传参考 `.zip` 复用老作者原型与昵称，或空库冷启动）；<br>④ 导出 MLLM 结构化 `[Author_ID, BBox, Text]` JSON（可选 CPU OCR 识别）与 1 键保存评测真值 `ground_truth.json`；<br>⑤ 实现标准多作者评测指标 `adapters/handwriting/metrics.py`（ARI / NMI / Hungarian Acc / DiR / $K$ 误差）与三代消融评测脚本 `scripts/evaluate_ablation.py`；<br>⑥ **19/19 单元测试全绿**。 |

### 3.2 关键文件与脚本速查表
| 路径 | 作用与运行方式 |
| :--- | :--- |
| `core/{types,graph,memory,segmenter,router}.py` | 领域无关内核（纯 NumPy；`DynamicPrototypeMemory` 含 `to_dict`/`from_dict`） |
| `adapters/handwriting/{schemas,detector,graph_builder,encoder,dgrl_parser,augmentations,style_model,visualizer,metrics}.py` | 手写域完整前后端与评测指标 |
| `adapters/embodied_vla/sequence_adapter.py` | VLA 1D 时序流适配器（Step 5 扩展落位） |
| `app/{config,session,server}.py` & `app/static/index.html` | Step 4b HITL 交互标注工作台 |
| `doc/thesis_materials/{methodology_and_findings.md,literature_review.md,references.bib}` | 论文公式、消融表、文献综述与 BibTeX 引用库 |
| `scripts/01_prepare_hwdb.sh` | 断点续传下载并解包官方 CASIA-HWDB 2.0 |
| `scripts/02_train_style_encoder.sh` | 训练 `ConvNeXt-Tiny + GeM + Sub-Center ArcFace`（支持 `EPOCHS`/`BATCH_SIZE`/`VRAM_FRACTION`） |
| `scripts/03_run_baseline1.sh` | 运行免训练 Baseline 1 输出至 `outputs/baseline1/` |
| `scripts/04_run_step4a_inference.sh` | 运行微调编码器 + `Segment-then-Route` 输出至 `outputs/step4a/` |
| `scripts/05_launch_hitl_ui.sh` | 在 `0.0.0.0:32001` 启动 HITL 交互标注工作台 |
| `scripts/06_run_ablation_eval.sh` | 基于 `data/golden_novel/ground_truth.json` 跑三代量化消融表 |
| `/home/frank/fyp/core-playground/server.py` | **仓库外** 32000 端口综合展示与教学网关（`/` 入门 PPT、`/baseline1`、`/step4a` 含实时监控、`/course2` 进阶算法课、`/literature` 文献报告） |

---

## 4. 已知局限与踩坑备忘录（接手必看）

1. **双页拼图手稿尚未支持**：`detector.py` 目前按整图 `y` 坐标排序，若直接传入左右双页合拍横图，会出现 `左1→右1→左2→右2` 的之字形乱序并打爆 DP 切分。**解法**：在 `detector.py` 入口增加 `split_double_page()`（宽高比 `>1.15` 且中缝投影谷值切分为 `_L` / `_R` 两页依次送入流水线）。
2. **重度涂黑划掉行离群**：如 `vx1_p1` 第 22 行大面积横线涂黑，在训练集（CASIA-HWDB 2.0 干净抄写）中从未出现，容易被单独切成 1 行新类（当前可用 HITL 1 次点击改标，或后续在 `augmentations.py` 加随机黑线涂改增强根治）。
3. **低清扫描图**：`shengwu_p36~p38` 宽度仅 `~460px`，笔画细节较糊；若有高清原图直接覆盖 `data/golden_novel/` 并 `--force-redetect` 即可。
4. **工程持久化**。工作台支持公开工程库和本地 .topo.zip。线上数据保存在当前服务器的 data/cloud/，不提交到 Git。

---

## 5. 未来待办路线图（按优先级排序）

### P0 Step 4b 收尾与黄金集量化消融表（预计 0.5 小时）
1. 在 GitHub 审核并合入 `feat/step4b-hitl-ui` PR，本地 `git checkout main && git pull`。
2. 在工作台校对 6 张黄金图后下载评测真值。先核对页面标识和评测输入完全一致，才可放入 data/golden_novel/ground_truth.json。非黄金集工程的真值需独立保管。
3. 运行 `bash scripts/06_run_ablation_eval.sh`，产出正式的 **Baseline 1 vs. Step 4a-v1 vs. Step 4a-v2** 论文量化对比表（ARI / NMI / Hungarian Acc / DiR / $K$ 误差 / HITL 点击省力比），并将数据回填至 `doc/thesis_materials/methodology_and_findings.md` 与 32000 端口展厅。

### P1 Step 5：具身 VLA 跨模态迁移验证（核心论文拔高，占 20%，预计 1~2 天）
- **核心硬约束**：**一行不改 `core/` 代码！**
- **推荐轻量实验方案**（开新分支 `feat/step5-vla-transfer`）：
  1. 抽取轻量开源机器人操作多阶段轨迹视频（如 **LIBERO** 或 **BridgeData V2** 10~20 条多子技能操作视频，含“伸手 → 抓取 → 搬运 → 放入/倾倒”等阶段边界）；
  2. 在 `adapters/embodied_vla/video_extractor.py` 中用**冻结 DINOv2**（或开源本体运动学特征）按 1~2 Hz 抽帧提取 1D 特征流 `(T, D)`，调用已有 `build_temporal_batch()` 送入同一个 `SpatioTemporalPrototypeRouter(routing_mode="segment")`；
  3. 评测并记录：**时序边界检测 F1 / IoU**、**技能聚类 ARI / NMI**、**未知新技能发现召回率**、以及 **CPU 实时推理延迟（ms/episode，证明可嵌入 10~50 Hz 具身控制环路）**；
  4. 将 DINOv2 / LIBERO 论文引用追加至 `doc/thesis_materials/references.bib`，并在 32000 端口追加 `/vla` 成果展示页。

### P2 论文冲高分加餐（按时间充裕度选做）
1. **双页手稿中缝自动拆分**：在 `adapters/handwriting/detector.py` 与 工作台上传栏增加双页自动/勾选拆分（`_L` / `_R`）。
2. **前沿 MLLM 同台对比实验（Protocol 3）**：挑选 3~5 页黄金图测试前沿云端 MLLM（如 GPT-6.3 Astra），从 **BBox 定位精度、跨页全局 ID 一致性、延迟（<0.1s 本地 vs 数秒云端）、成本/隐私、HITL 确定性编辑** 5 个维度做成论文对比表，凸显 `TopoProto` 作为“外挂海马体 / MLLM 身份感知前置中间件”的不可替代性。
3. **编码器二期强化（可用学校 NTU TC1 V100 32GB 跑）**：在 `augmentations.py` 加入随机黑线涂改划掉增强（Random Strikethrough），并合并 `HWDB 2.0 + 2.1 + 2.2`（扩至 ~1,020 位作者），进一步把零样本 EER 从 `7.87%` 压低至 `< 4%`。

---

## 6. 后续开发与接手规范（给下一位开发者 / AI 助手）

1. **动工前先核对环境与单测**：
   ```bash
   cd /home/frank/fyp/topo-proto
   git status && uv run pytest -v
   ```
2. **严守 `core/` 领域无关红线**：任何改动不得在 `core/` 中引入视觉、OCR、PyTorch 或文件 IO 依赖，提交前 `test_core_has_no_vision_or_ocr_imports` 必须通过。
3. **分支与 PR 流程**：每个新特性从最新 `main` 切出 `feat/<name>` 分支，跑通全量 `pytest` 后再 `commit & push`，并在回复中提供清晰的 PR Title、Description 与 GitHub PR 链接供用户网页审核。
4. **可视化成果同步上墙（32000 端口）**：凡涉及图片、曲线、多模态对比等 CLI 难以直观展示的结果，均在仓库外 `/home/frank/fyp/core-playground/` **追加新页面**（绝不删除已有站点），并更新全站顶栏导航。
5. **论文素材与引用随代码同步维护**：
   - 每新增算法模块、实验结果或失败分析 → 同步更新 `doc/thesis_materials/methodology_and_findings.md`；
   - 每引入新论文、数据集或开源库 → 同步更新 `doc/thesis_materials/references.bib`、`literature_review.md` 与 `README.md`；
   - 新增可运行流程 → 配套编号清晰的 `scripts/0X_*.sh` 并在 `README.md` 登记。
6. **快速重启 32000 与 32001 服务命令**：
   ```bash
   # 1. 启动主项目 HITL 工作台 (0.0.0.0:32001)
   cd /home/frank/fyp/topo-proto && bash scripts/05_launch_hitl_ui.sh &
   # 2. 启动 32000 端口教学展厅
   /home/frank/fyp/topo-proto/.venv/bin/python /home/frank/fyp/core-playground/server.py &
   ```

## 7. Step 4c 工作台增量（2026-12-23）

- 在 Step 4b 上完成 4c.1、4c.2、4c.3 和 4c.6。前端入口为 `app/static/index.html`，交互与样式分别位于 `studio.js`、`studio.css`，均通过相对路径加载资源。产品文案不使用间隔号。
- 双击图片名或按 F2 改名，回车保存，Esc 取消。上传使用独立存储键。旧工程未指定显示名时回退到原页面名，评测继续使用稳定的页面标识。
- 选中文字框后可切分并指定右段作者，或选择左、右边界拖动调整。方向键微调，Enter 确认，Esc 取消。局部合并可保留任一侧作者。全局合并单独放在作者栏。Ctrl+Z 撤销，Ctrl+S 下载工程。
- 行内编辑以拉直后的行坐标为准。工程 v1 增加可选的 display_name 和 edited_lines，已编辑行在后续页联动重算时保留。工作台已改用下方按范围重跑的接口。旧版 /api/reroute 仍为全局重置接口。4c.5 双页拆分未实施。

- 识别设置默认仅重跑当前图片，支持当前及后续、全部图片。默认锁定人工改标或调过边界的整行。取消保留仅清除范围内的手工修正。重跑使用缓存特征，整个操作支持一次撤销。工程包含可选的页级 routing_params，恢复默认参数仅回填工程默认值，需点击重新识别生效。
- 图片使用内容版本地址和浏览器私有缓存，最多预解码下一张。切页仍请求最新标注，避免展示过期的作者与边界。

## 8. 公开工程库与访客提示

- 入口为主项目 `http://服务器IP:32001/`，无需登录。新建并公开或手动保存到云端后，所有能访问该入口的人都能打开、修改、下载完整工程，包括原图、作者姓名和特征。导入本地工程需另行确认公开保存。没有自动保存，离开前请按 Ctrl+S。
- 服务端使用 `data/cloud/projects.sqlite3` 持久化完整工程包，每个工程保留最近 5 个版本。需要独立备份时下载工程包或使用 SQLite 备份。旧版本可以从列表下载后重新导入。工程库不随 Git 同步。
- 每个编辑标签页独立打开一个工作副本，不实时合并内容。多人同时修改时，旧版本提交会被拒绝，使用导出菜单另存副本。离开编辑页、重启或会话过期会清除未保存的修改与撤销栈。
- 名单按编辑会话统计，昵称由浏览器本地保存。每 10 秒刷新，超过 55 秒无心跳视为离线。重名访问者会出现短标记。使用单个应用进程维护在线状态与编辑副本。
- 公开工作台下载评测真值到访客本地，不再写入共享黄金集目录。历史黄金集文件仍需人工核对。

## Step 4d 初版交接（2026-12-23）

在 feat/step4c-studio 上接入正文校对、规则排版和 BambooPress 导出。app/manuscript.py 负责识别、排版与来源映射。GET /api/manuscript 返回工作区校对数据，POST 同路径批量更新，POST /api/manuscript/ocr 识别缺失区域或指定页。仍需保存云端工程才会建立新版本。

工程 ZIP 中 proofreading.json 保存机器原文及校对记录，source_map.json 将正文映射回区域，books/<id>.json 用于阅读。区域键依赖页 ID、图像摘要、行号和区间，调整边界后旧记录不会自动套到新区间。链接的 start/end 是段内对应 segment 的 Unicode 码点偏移，左闭右开。

《道夫》v2 为自动结果，《道夫（视觉校对版）》v1 为独立副本。原始备份位于本机 outputs/4d/original.zip。请勿重跑该目录的制备脚本，以免覆盖工程或重复创建副本。后续优先核实副本中 17 条待核备注。

## Step 4e 可逆作者记忆（2026-12-24）

- 分支 feat/reversible-memory，基于 main 8283767。app/writer_memory.py 在工作台层复用已有窗口向量和 core 的多原型更新。每次改标、确认、合并、重跑或分界变更从当前区域重放，避免重复累计。整页上传也支持撤销。未改变 core 或训练权重。
- project.json 的 writer_samples 记录页、行、区间、作者、确认状态、窗口索引及参与状态。样本指向原有 embeddings.npz。旧版 ZIP 可直接打开，没有历史贡献明细时仅能从现状重建。参考工程的 seed_memory 是已有汇总，无法按原工程的单个窗口撤销。
- POST /api/pages/{page_id}/confirm 的 span_idx 留空代表整页，value=false 取消确认。POST /api/memory/rebuild 默认 preview=true，reroute=false。两者均需工作区。手动确认锁定整行，调整分界会使受影响区域的原有确认失效。OCR 关联依赖坐标。重建后只有保存工程才写入云端。
- 《数学with参考》v3 前两页由用户确认可作真值。冻结副本和指标放在本机 outputs/4e/，不入 Git。不要用第 3、4 页当已核实真值。旧版黄金集路径仍存在跨书错配，未改写。

### 单页删除
重建时先在临时副本排除目标页，重新收集有效窗口并清理无归属的非参考身份。可选重跑会保护手动锁定行。没有可用参考或确认样本时从空库开始。撤销栈保留原页对象，临时图文件随工作区释放。新写入的正文记录包含 page_id，旧记录按当前来源键匹配。旧版已失去区域对应关系且没有页标识的记录无法可靠地归到某页。删除不清除云端历史版本。

### 工程级作者颜色
app/author_colors.py 为新作者在 Lab 空间按最大化最小距离选色，首对优先蓝橙。自动颜色与白底的对比度至少 3.5:1。project.json 的 author_colors 和 custom_colors 保存分配结果与自定义标记，旧工程首次打开时自动分配。POST /api/authors/color 接收 author_id 和 #RRGGBB，color 为 null 时恢复自动。颜色跟随工程和参考库，合并保留目标颜色。

## Step 4e.2 分段实验
scripts/07_run_segmentation_study.sh 运行离线评测，outputs/4e/ablation/input 是四本开发集的冻结快照。详情见论文素材。新标手稿放在独立目录，用 --root 指向含 input 的目录，保留本次结果。工作台默认值未改。

## Step 4f 作者识别与实验工作台

- 4f.1 至 4f.3 在识别设置选择全局 DP、行级 DP、整行、拓扑 DP 或逐窗。场景预设只改分段参数。全局默认保持原算法。拓扑模式使用独立跨行代价。匹配可选多原型、均值中心、近邻票数、相似度距离倒数加权。后三者以已有原型和本轮新段为样本。默认逐窗保留图平滑，自定义匹配或固定名单下逐窗直接分类。冻结只对本次预测有效，后续确认和重建可重新学习。
- 4f.4 至 4f.5 选择文字框修改整行类型。印刷、透墨、其他噪声保留原标注，排除学习及正文输出。框选覆盖文字段中心即命中整行，多行一起重跑。默认保护人工行。局部参数不覆盖整页配置。
- 4f.6 至 4f.7 从顶部进入独立的算法实验工作台。首次进入复制标注页参数，后续在实验内独立调节。左栏设置识别和评分范围，中间同步缩放平移，右栏查看指标、定位错误、回填参数。左图可选择同一图片的历史预测，与右图对照。窄屏切换配置、对照和结果。空库独立预测，或用导入的参考库加目标外已确认笔迹。需自行核实外来参考库与测试页不重叠。默认仅已确认段参与评分，选择使用全部标注前请核对整个选定范围。按拉直行每 16 像素采样，范围内统一匈牙利匹配，行内分界只计完整核对行，容差 64 像素。没有真值时不报告准确率。红框表示该段至少一个采样点出错。最多保留最近 12 次结果，离开工程前导出 CSV 或含预测和真值坐标的 JSON。两者均不包含原图。
- 4f.8 实验可选双尺度。要求工程编码器名称与部署权重一致。取居中半宽窗口重新编码，单位化后与原特征等权相加再单位化。短行只取有效宽度。最多缓存 12 页，原工程特征不变。导入参考原型保持原尺度。尚需独立留出集评估，不能据此宣称准确率提升。
- 回归运行 python -m pytest -q。新增测试见 tests/test_step4f.py。真实手稿、实验导出和服务器日志继续留在版本库外。

## Step 5.1–5.2 编码器验证与短笔迹增强

- 先读[冻结协议和实测结果](thesis_materials/step5/README.md)。训练脚本 08 和评测脚本 09 已在根目录 README 登记。默认输出 outputs/step5/s42，复跑使用新的 RUN_ID。不要覆盖生产权重，也不要用实验权重与旧工程缓存的特征混建作者库。
- 当前控制变量是短笔迹增强。新实现的划线、异源透墨、相邻行侵入、断墨、轻微形变、页码扰动仅作本轮压力测试。后续启用 --defect-prob 时需单独对照及独立输出路径。
- 真实手稿仅在评测阶段使用。保留五书快照，署名区域行号仅对无只因 v2 有效。跨书作者按显示名对齐，需核实同名与别名。独立新书继续留出。原线上模型与服务 32001 保持原样。
- s42 已完成两组各 15 轮及三份权重评测。64 像素检索提升 5.42 个百分点，署名命中从对照的 5/8 降至 4/8。保留线上模型。下一步核查无只因第 56 页第 4 行极短标注并做真值边界归因对照。32000 的 /step5 提供仅含汇总数据的交互页。
