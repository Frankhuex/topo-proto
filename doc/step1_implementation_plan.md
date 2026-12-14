# Step 1 实施计划：环境搭建、资源护栏与解耦项目骨架

## 1. 目标概述

完成 FYP 项目的第一阶段基础设施建设，确保项目从第一天起严格遵循 **“1 个领域无关内核 + 2 个领域适配器”** 的解耦架构，并满足多人共用服务器与学校 V100 集群的双平台工程规范：

1. 检查并加固个人主目录权限（`chmod 700 ~`）。
2. 使用 `uv` 创建 Python 3.11 虚拟环境，安装支持 CUDA 12.x 的 PyTorch 及基础科学计算/测试依赖。
3. 搭建完整的解耦目录骨架：`core/`、`adapters/handwriting/`、`adapters/embodied_vla/`、`app/`、`utils/`、`tests/`、`doc/`、`data/`、`outputs/`。
4. 实现通用硬件与资源护栏 `utils/resource_guard.py`（默认 `VRAM_FRACTION=0.75`，支持环境变量覆盖与 `bf16`/`fp16` 自动回退）。
5. 实现 `core/` 的严格数据协议与最简可用基线（余弦匹配 + **带最小连续长度门槛的 OOD 动态扩充**以防止换人/换状态交界处产生“幽灵新类” + 1-hop 图拓扑平滑 + HITL 纠偏接口），并通过 1D 时序（模拟 VLA）与 2D 空间（模拟手写行内换人）合成单测验证领域无关性。
6. 在 `adapters/handwriting/` 中落盘支持**斜框多边形检测、行内重叠滑动窗口切片、阅读顺序建图、以及重叠窗口计票合并为互斥区域框**的数据结构与骨架。
7. 将项目背景、架构规范、资源约束与微调后的 5 阶段路线图持久化为 `PROJECT_CONTEXT.md`。

---

## 2. 关键工程与算法决策

1. **显存默认上限**：`utils/resource_guard.py` 默认将 `VRAM_FRACTION` 设为 `0.75`（RTX A4000 上约 12GB），可通过环境变量 `VRAM_FRACTION` 动态调节（设为 `1.0` 则不限制）。
2. **行内任意位置换人（Sub-line Sliding Window）**：`adapters/handwriting/` 不假设“每行只有一位作者”，而是将检测到的斜文本行（4 点多边形）透视拉直为统一高度（如 `64px`）后，按行高比例（如 `4×行高` 窗宽、`1×行高` 步长）做重叠滑动窗口切片；最终输出时按步长小格加权计票，**合并还原为完全互斥、互不重叠的彩色区域框**。
3. **防交界处“幽灵新作者”（OOD Persistence Gate）**：`core/` 规定孤立的单个低置信度过渡窗口不得直接触发 `K -> K+1` 新建类别，必须满足连续多个相邻且彼此相似的异常窗口（`min_novel_run >= 2`）才允许扩容，孤立过渡点由图平滑归并到邻近已知类。该机制同时适用于手写行内换人与 VLA 机械臂动作过渡帧。
4. **依赖分层安装**：Step 1 仅在主依赖中安装 PyTorch (CUDA 12.4)、NumPy、SciPy、Scikit-learn、Pillow、Pytest 等核心包；OCR 检测库（PaddleOCR / Surya）与 Web UI 库（Gradio / FastAPI）作为 `pyproject.toml` 中的可选分组（`[handwriting]`、`[ui]`），留到 Step 3 / Step 4b 按需安装。
5. **权限加固**：执行时检查 `~` 目录权限，若不是 `700` 则执行 `chmod 700 ~`。

---

## 3. 解耦架构总览

```mermaid
flowchart LR
    subgraph HW["adapters/handwriting/ (80%)"]
        A1["Line Detector\n(Step 3, Rotated 4-pt Polygon)"] --> A2["Unwarp + Sub-line Sliding Window\n(Fixed H=64, W=4H, Stride=1H)"]
        A2 --> A3["Style Encoder\n(Step 3 Frozen / Step 4a Fine-tuned)"]
        A2 --> A4["Reading-Order Graph Builder\n(Intra-line + Line-wrap Edges)"]
        A5["Bin-Voting Aggregator\n(Merge to Mutually Exclusive Boxes)"]
    end

    subgraph VLA["adapters/embodied_vla/ (20%)"]
        B1["Video / Trajectory Stream\n(Step 5, DINOv2 / LIBERO)"] --> B2["1D Temporal Graph Builder"]
    end

    subgraph CORE["core/ (Domain-Agnostic Middleware)"]
        C1["TokenBatch\n(Z ∈ R^NxD, Graph G)"] --> C2["SpatioTemporalPrototypeRouter"]
        C2 --> C3["DynamicPrototypeMemory\n(Multi-Prototype + OOD Persistence Gate)"]
        C2 --> C4["Topological Smoother\n(1D / 2D Graph Prior)"]
        C5["HITL Feedback API\n(Confirm / Reassign / Merge)"] --> C3
    end

    subgraph APP["app/ (Step 4b)"]
        D1["Web UI\n(127.0.0.1:18600)"]
    end

    A3 --> C1
    A4 --> C1
    B1 --> C1
    B2 --> C1
    C2 --> A5
    A5 --> D1
    D1 --> C5
```

---

## 4. 模块与文件清单

### 4.1 项目配置与文档
- `PROJECT_CONTEXT.md`：持久化项目背景、架构规范、双平台硬件约束与 5 阶段路线图。
- `pyproject.toml`：`uv` 管理的 Python 3.11 环境，含 PyTorch CUDA 12.4 源与分阶段可选依赖组。
- `.gitignore`：忽略 `.venv/`、`data/`、`outputs/`、`checkpoints/`、缓存文件。

### 4.2 共用服务器与双平台资源护栏 (`utils/`)
- `utils/resource_guard.py`：
  - `configure_runtime(vram_fraction=None, omp_threads=4, device_index=0)`：限制 `OMP_NUM_THREADS=4` 与 `VRAM_FRACTION`（默认 `0.75`）。
  - `get_amp_dtype(device="cuda")`：自动探测 `bf16`（A4000 / Ampere+）与 `fp16`（TC1 V100 / Volta）回退。
  - `get_dataloader_kwargs(num_workers=None)`：默认 `num_workers=4`（硬上限 `<= 6`）。
  - `release_gpu_memory()`：`gc.collect()` + `torch.cuda.empty_cache()`。

### 4.3 领域无关中间件内核 (`core/`)
严禁导入 `PIL`、`cv2`、`torchvision` 或任何 OCR/图像库，仅依赖标准库与 `numpy`：
- `core/types.py`：`TokenBatch`、`Prototype`、`RoutingResult`、`FeedbackEvent`。
- `core/graph.py`：`build_chain_graph`、`find_connected_novel_runs`、`smooth_assignments`。
- `core/memory.py`：`DynamicPrototypeMemory`（L2 归一化、余弦检索、单类多原型、EMA 更新、HITL `merge_classes` / `reassign_embedding`）。
- `core/router.py`：`SpatioTemporalPrototypeRouter`（匹配 & OOD 候选标记 → `min_novel_run` 连续性门槛过滤 → 图拓扑平滑 → 记忆库更新 + 人工反馈接口）。

### 4.4 领域适配器与 Web 应用骨架 (`adapters/`, `app/`)
- `adapters/handwriting/schemas.py`：`TextLineBox`（支持倾斜 4 点多边形）、`TextPatchBox`、`AuthorSpan`。
- `adapters/handwriting/graph_builder.py`：`build_reading_order_graph`（行内横向 + 换行首尾衔接）、`aggregate_overlapping_patches`（重叠窗口加权计票合并为互斥 `AuthorSpan`）。
- `adapters/embodied_vla/sequence_adapter.py`：1D 特征流 `(T, D)` 封装为带 1D 时序图的 `TokenBatch`，零改动接入 `core/`。
- `app/config.py`：默认仅绑定 `127.0.0.1:18600`。

### 4.5 数据与输出占位目录
- `data/golden_novel/`、`data/cache/`、`outputs/`（含 `.gitkeep`）。

---

## 5. 验收与测试计划

### 自动化测试 (`uv run pytest -v`)
- `tests/test_resource_guard.py`：验证 `OMP_NUM_THREADS=4`、`VRAM_FRACTION=0.75`、PyTorch CUDA 可用及 A4000 自动识别 `bf16`。
- `tests/test_core_router.py`：
  1. 静态解耦守卫测试：确保 `core/` 不含任何视觉/OCR 依赖。
  2. 1D 时序合成测试（模拟 VLA 技能原语流）：验证交界处混合过渡帧不产生幽灵新类，准确发现 3 个状态。
  3. 2D 行内换人合成测试（模拟手写重叠滑窗 + 计票合并 + HITL 合并）：验证行内精准切分、输出完全互斥的 `AuthorSpan`、以及人工合并反馈生效。

### 手动核验
1. 核对主目录权限为 `700`：`stat -c "%a %n" ~`
2. 核对 PyTorch 与 GPU 状态：`uv run python -c "import torch; from utils.resource_guard import configure_runtime, get_amp_dtype; cfg = configure_runtime(); print(cfg, torch.cuda.get_device_name(0), get_amp_dtype())"`
