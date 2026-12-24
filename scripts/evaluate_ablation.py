"""Quantitative 3-way ablation benchmark on real golden_novel/ ground truth.

Compares:
  1. Baseline 1: Frozen ImageNet ConvNeXt-Tiny + Token-level core/ (v0.1)
  2. Step 4a-v1: CASIA-HWDB Trained ConvNeXt-Tiny + Token-level core/ (v0.1)
  3. Step 4a-v2: CASIA-HWDB Trained ConvNeXt-Tiny + Segment-then-Route DP core/ (v0.2)

Requires a ground truth JSON exported via the HITL UI (`data/golden_novel/ground_truth.json`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adapters.handwriting.metrics import evaluate_spans_against_gt
from adapters.handwriting.schemas import AuthorSpan
from app.session import HITLSession


def load_ground_truth(gt_path: Path) -> tuple[list[str], list[AuthorSpan], int]:
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    spans = [
        AuthorSpan(
            page_id=str(s["page_id"]),
            line_idx=int(s["line_idx"]),
            x_start=float(s["x_start"]),
            x_end=float(s["x_end"]),
            author_id=int(s["author_id"]),
            confidence=1.0,
        )
        for s in data["spans"]
    ]
    return list(data.get("pages", [])), spans, int(data.get("hitl_clicks_used", 0))


def collect_session_spans(sess: HITLSession) -> list[AuthorSpan]:
    out: list[AuthorSpan] = []
    for pid in sess.page_order:
        out.extend(sess.pages[pid].spans)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run quantitative thesis ablation benchmark.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/golden_novel"))
    parser.add_argument("--gt-path", type=Path, default=Path("data/golden_novel/ground_truth.json"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/convnext_tiny_arcface_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()

    if not args.gt_path.exists():
        raise SystemExit(
            f"Ground truth file not found at {args.gt_path}.\n"
            "Tip: Open the HITL Web UI, make quick corrections on the golden pages, "
            "and click '保存为评测真值 (GT)' to generate it automatically!"
        )

    _gt_pages, gt_spans, hitl_clicks = load_ground_truth(args.gt_path)
    results: list[dict[str, Any]] = []

    # 1. Baseline 1: Frozen ConvNeXt-Tiny + Token-level core/
    print("[1/3] Evaluating Baseline 1 (Frozen ConvNeXt-Tiny + Token-level core/)...")
    s_b1 = HITLSession(
        checkpoint_path=None,
        routing_mode="token",
        novelty_threshold=0.72,
    )
    s_b1.load_directory(args.input_dir)
    m_b1 = evaluate_spans_against_gt(collect_session_spans(s_b1), gt_spans)
    results.append({"variant": "Baseline 1 (Frozen + Token core/)", **m_b1})

    # 2. Step 4a-v1: Trained ConvNeXt-Tiny + Token-level core/
    print("[2/3] Evaluating Step 4a-v1 (Trained ArcFace + Token-level core/)...")
    s_v1 = HITLSession(
        checkpoint_path=args.checkpoint,
        routing_mode="token",
        novelty_threshold=0.28,
    )
    s_v1.load_directory(args.input_dir)
    m_v1 = evaluate_spans_against_gt(collect_session_spans(s_v1), gt_spans)
    results.append({"variant": "Step 4a-v1 (Trained + Token core/)", **m_v1})

    # 3. Step 4a-v2: Trained ConvNeXt-Tiny + Two-Stage Segment-then-Route DP core/
    print("[3/3] Evaluating Step 4a-v2 (Trained ArcFace + Segment-then-Route DP core/)...")
    s_v1.reroute_all(
        routing_mode="segment",
        novelty_threshold=0.52,
        switch_penalty=2.2,
        min_segment_len=4,
        reset_feedback=True,
    )
    m_v2 = evaluate_spans_against_gt(collect_session_spans(s_v1), gt_spans)
    results.append({"variant": "Step 4a-v2 (Trained + Segment-then-Route DP)", **m_v2})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "ablation_results.json").write_text(
        json.dumps({"hitl_clicks_for_gt": hitl_clicks, "results": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Quantitative Multi-Writer Diarization Ablation Results",
        "",
        f"Ground truth: `{args.gt_path}` (HITL clicks used during annotation: `{hitl_clicks}`)",
        "",
        "| Pipeline Variant | ARI ↑ | NMI ↑ | Hungarian Acc ↑ | DiR ↓ | $K_{\\text{pred}} / K_{\\text{true}}$ | $K$ Error ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['variant']} | `{r['ari']:.4f}` | `{r['nmi']:.4f}` | "
            f"`{r['hungarian_acc']:.4f}` | `{r['dir']:.4f}` | "
            f"`{r['k_pred']} / {r['k_true']}` | `{r['k_error']}` |"
        )
    md = "\n".join(lines) + "\n"
    (args.out_dir / "ablation_table.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
