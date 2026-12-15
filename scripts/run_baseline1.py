"""End-to-end training-free Baseline 1 runner for multi-page handwriting scans.

Pipeline:
  1. Offline CPU rotated text-line detection (RapidOCR DBNet) + JSON cache
  2. Perspective unwarp (H=64) + overlapping sub-line sliding windows (W=256, S=64)
  3. Frozen pretrained vision features (ConvNeXt-Tiny / ResNet-50) on GPU (bf16/fp16)
  4. Domain-agnostic core/ SpatioTemporalPrototypeRouter (cross-page open-set tracking)
  5. Confidence-weighted bin voting -> mutually exclusive AuthorSpans + visualizations
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from adapters.handwriting.detector import (
    OfflineLineDetector,
    load_image_rgb,
    slice_line_into_patches,
    unwarp_line_polygon,
)
from adapters.handwriting.encoder import FrozenStyleEncoder
from adapters.handwriting.style_model import TrainedStyleEncoder
from adapters.handwriting.graph_builder import (
    aggregate_overlapping_patches,
    build_reading_order_graph,
)
from adapters.handwriting.schemas import TextPatchBox
from adapters.handwriting.visualizer import draw_author_spans, draw_detection_preview
from core import DynamicPrototypeMemory, SpatioTemporalPrototypeRouter, TokenBatch
from utils.resource_guard import configure_runtime

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TopoProto Baseline 1 (training-free).")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/golden_novel"),
        help="Directory containing scanned relay-novel pages.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache"),
        help="Directory for cached offline OCR line detection JSONs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/baseline1"),
        help="Directory to write detection previews, author visualizations, and summary.",
    )
    parser.add_argument(
        "--backbone",
        choices=["convnext_tiny", "resnet50"],
        default="convnext_tiny",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained DisentangledStyleNet checkpoint (.pt). If omitted, uses frozen ImageNet backbone.",
    )
    parser.add_argument("--target-height", type=int, default=64)
    parser.add_argument("--window-width", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--novelty-threshold", type=float, default=0.72)
    parser.add_argument("--min-novel-run", type=int, default=3)
    parser.add_argument("--novel-cohesion-threshold", type=float, default=0.75)
    parser.add_argument("--smooth-alpha", type=float, default=0.55)
    parser.add_argument(
        "--routing-mode",
        choices=["token", "segment"],
        default="token",
        help="Routing strategy: 'token' (v0.1) or 'segment' (v0.2 DP Segment-then-Route).",
    )
    parser.add_argument("--switch-penalty", type=float, default=1.6)
    parser.add_argument("--min-segment-len", type=int, default=3)
    parser.add_argument("--force-redetect", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_paths = sorted(
        p for p in args.input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_paths:
        raise SystemExit(f"No images found in {args.input_dir}")

    # Stage 1: Offline CPU line detection (runs before GPU model init)
    detector = OfflineLineDetector()
    det_results = {}
    images_rgb = {}
    det_preview_dir = args.output_dir / "det_previews"

    print(f"[Stage 1] Running/loading offline CPU line detection for {len(image_paths)} pages...")
    for path in image_paths:
        det_res = detector.detect_page(
            path, cache_dir=args.cache_dir, force_refresh=args.force_redetect
        )
        img_rgb = load_image_rgb(path)
        det_results[path.stem] = det_res
        images_rgb[path.stem] = img_rgb
        draw_detection_preview(img_rgb, det_res, det_preview_dir / f"{path.stem}_det.png")
        print(f"  - {path.name}: {len(det_res.lines)} lines detected")

    # Release CPU OCR engine before GPU stage
    del detector

    # Stage 2: Unwarp lines & slice into overlapping sub-line patches
    page_patches: dict[str, list[TextPatchBox]] = {}
    page_crops: dict[str, list[Any]] = {}
    page_line_widths: dict[str, dict[int, float]] = {}

    for path in image_paths:
        pid = path.stem
        img_rgb = images_rgb[pid]
        det_res = det_results[pid]
        patches_all: list[TextPatchBox] = []
        crops_all = []
        lw_map: dict[int, float] = {}

        for line in det_res.lines:
            strip = unwarp_line_polygon(
                img_rgb, line.polygon, target_height=args.target_height
            )
            lw_map[line.line_idx] = float(strip.shape[1])
            p_boxes, p_crops = slice_line_into_patches(
                strip,
                page_id=pid,
                line_idx=line.line_idx,
                window_width=args.window_width,
                stride=args.stride,
            )
            patches_all.extend(p_boxes)
            crops_all.extend(p_crops)

        page_patches[pid] = patches_all
        page_crops[pid] = crops_all
        page_line_widths[pid] = lw_map

    # Stage 3: GPU runtime guard + style feature extraction (frozen or trained)
    cfg = configure_runtime()
    encoder_label = f"trained:{args.checkpoint.name}" if args.checkpoint else f"frozen:{args.backbone}"
    print(
        f"[Stage 2] GPU Runtime: {cfg.device} ({cfg.gpu_name}), "
        f"vram_fraction={cfg.vram_fraction}, amp={cfg.amp_dtype}, encoder={encoder_label}"
    )
    if args.checkpoint is not None:
        encoder = TrainedStyleEncoder(checkpoint_path=args.checkpoint, device=cfg.device)
    else:
        encoder = FrozenStyleEncoder(backbone=args.backbone, device=cfg.device)
    page_embeddings = {}
    for path in image_paths:
        pid = path.stem
        embs = encoder.encode(page_crops[pid])
        page_embeddings[pid] = embs
        print(f"  - {path.name}: {len(page_patches[pid])} patches -> embeddings {embs.shape}")
    encoder.unload()

    # Stage 4: Domain-agnostic core/ online routing across pages
    router = SpatioTemporalPrototypeRouter(
        novelty_threshold=args.novelty_threshold,
        min_novel_run=args.min_novel_run,
        novel_cohesion_threshold=args.novel_cohesion_threshold,
        smooth_alpha=args.smooth_alpha,
        smooth_iters=2,
        routing_mode=args.routing_mode,
        switch_penalty=args.switch_penalty,
        min_segment_len=args.min_segment_len,
        memory=DynamicPrototypeMemory(
            ema_decay=0.9,
            sub_prototype_threshold=0.80,
            max_prototypes_per_class=4,
        ),
    )

    viz_dir = args.output_dir / "author_viz"
    summary: dict[str, Any] = {
        "backbone": encoder_label,
        "routing_mode": args.routing_mode,
        "params": {
            "target_height": args.target_height,
            "window_width": args.window_width,
            "stride": args.stride,
            "novelty_threshold": args.novelty_threshold,
            "min_novel_run": args.min_novel_run,
            "novel_cohesion_threshold": args.novel_cohesion_threshold,
            "smooth_alpha": args.smooth_alpha,
            "switch_penalty": args.switch_penalty,
            "min_segment_len": args.min_segment_len,
        },
        "pages": [],
    }

    print("[Stage 3] Routing pages sequentially through core/ SpatioTemporalPrototypeRouter...")
    for path in image_paths:
        pid = path.stem
        patches = page_patches[pid]
        embs = page_embeddings[pid]
        if not patches:
            continue

        edges, weights = build_reading_order_graph(patches)
        res = router.route(TokenBatch(embs, edges, weights))
        spans = aggregate_overlapping_patches(
            patches, res.labels, res.confidences, stride=float(args.stride)
        )
        draw_author_spans(
            images_rgb[pid],
            det_results[pid],
            spans,
            page_line_widths[pid],
            viz_dir / f"{pid}_authors.png",
        )

        unique_authors = sorted({sp.author_id for sp in spans})
        print(
            f"  - {path.name}: {len(spans)} mutually-exclusive spans, "
            f"authors={unique_authors} (global K={res.num_classes})"
        )
        summary["pages"].append(
            {
                "page_id": pid,
                "num_lines": len(det_results[pid].lines),
                "num_patches": len(patches),
                "num_spans": len(spans),
                "authors_on_page": unique_authors,
                "global_num_classes": res.num_classes,
            }
        )

    summary["total_discovered_authors"] = router.memory.num_classes
    summary_path = args.output_dir / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Done] Outputs written to {args.output_dir} (total discovered authors K={router.memory.num_classes})")


if __name__ == "__main__":
    main()
