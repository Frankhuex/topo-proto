"""Unit tests for the domain-agnostic core/ kernel and both domain adapters."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from adapters.embodied_vla import build_temporal_batch
from adapters.handwriting import (
    TextPatchBox,
    aggregate_overlapping_patches,
    build_reading_order_graph,
)
from core import FeedbackEvent, SpatioTemporalPrototypeRouter, TokenBatch

FORBIDDEN_CORE_IMPORTS = {
    "PIL",
    "cv2",
    "torch",
    "torchvision",
    "paddleocr",
    "surya",
    "gradio",
    "fastapi",
}


def _make_unit_basis(dim: int = 32, seed: int = 42) -> np.ndarray:
    """Create orthonormal prototype vectors for clean synthetic testing."""
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(dim, dim)).astype(np.float32)
    q, _ = np.linalg.qr(mat)
    return q.astype(np.float32)


def _jitter(vec: np.ndarray, rng: np.random.Generator, scale: float = 0.05) -> np.ndarray:
    noisy = vec + rng.normal(scale=scale, size=vec.shape).astype(np.float32)
    return noisy / np.linalg.norm(noisy)


def test_core_has_no_vision_or_ocr_imports() -> None:
    """Static decoupling guard: core/ must remain 100% domain-agnostic."""
    core_dir = Path(__file__).resolve().parent.parent / "core"
    py_files = list(core_dir.glob("*.py"))
    assert len(py_files) >= 4

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in FORBIDDEN_CORE_IMPORTS, (
                        f"Forbidden import '{root}' found in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in FORBIDDEN_CORE_IMPORTS, (
                    f"Forbidden import '{root}' found in {path.name}"
                )


def test_1d_vla_temporal_stream_and_transition_guard() -> None:
    """Simulate a 1D VLA trajectory stream (Skill A -> transition -> Skill B -> Skill C).

    Verifies:
      1. Zero modifications to core/ via adapters.embodied_vla.build_temporal_batch.
      2. Mixed transition frame (50% A + 50% B) does NOT spawn a ghost 4th class.
      3. All 3 genuine skills are discovered and cleanly separated.
    """
    rng = np.random.default_rng(0)
    basis = _make_unit_basis(dim=32, seed=0)
    skill_a, skill_b, skill_c = basis[0], basis[1], basis[2]

    # Single-frame mixed transition between A and B (cosine ~0.707 to A/B; make it
    # deliberately low-sim hybrid with noise so it triggers candidate OOD)
    transition = 0.45 * skill_a + 0.45 * skill_b + 0.77 * basis[10]
    transition = transition / np.linalg.norm(transition)

    frames = (
        [_jitter(skill_a, rng) for _ in range(5)]
        + [transition]
        + [_jitter(skill_b, rng) for _ in range(5)]
        + [_jitter(skill_c, rng) for _ in range(5)]
    )
    features = np.stack(frames, axis=0)

    batch = build_temporal_batch(features, window=1)
    router = SpatioTemporalPrototypeRouter(
        novelty_threshold=0.60,
        min_novel_run=2,
        novel_cohesion_threshold=0.70,
        smooth_alpha=0.5,
        smooth_iters=2,
    )
    res = router.route(batch)

    assert res.num_classes == 3, f"Expected 3 skills (no ghost class), got {res.num_classes}"
    # Pure A frames share one label, pure B another, pure C a third
    label_a = set(res.labels[:5].tolist())
    label_b = set(res.labels[6:11].tolist())
    label_c = set(res.labels[11:16].tolist())
    assert len(label_a) == 1
    assert len(label_b) == 1
    assert len(label_c) == 1
    assert len(label_a | label_b | label_c) == 3
    # Transition frame at index 5 must be absorbed into A or B (not a ghost class)
    assert int(res.labels[5]) in (label_a | label_b)


def test_2d_handwriting_midline_switch_aggregation_and_hitl_merge() -> None:
    """Simulate mid-line author switch with overlapping sliding windows + Page 2 OOD + HITL."""
    rng = np.random.default_rng(7)
    basis = _make_unit_basis(dim=32, seed=7)
    author_0, author_1, author_2 = basis[0], basis[1], basis[2]

    # Page 1, Line 0: width=640, window=256, stride=64 -> 7 overlapping windows
    # Windows 0,1,2: Author 0 | Window 3: mixed boundary | Windows 4,5,6: Author 1
    stride = 64.0
    window = 256.0
    line_width = 640.0
    patches_p1: list[TextPatchBox] = []
    for idx, x_start in enumerate(range(0, int(line_width - window) + 1, int(stride))):
        patches_p1.append(
            TextPatchBox(
                page_id="page_01",
                line_idx=0,
                patch_idx=idx,
                x_start=float(x_start),
                x_end=float(x_start + window),
                line_width=line_width,
            )
        )

    mixed_boundary = 0.45 * author_0 + 0.45 * author_1 + 0.77 * basis[12]
    mixed_boundary = mixed_boundary / np.linalg.norm(mixed_boundary)

    embs_p1 = np.stack(
        [_jitter(author_0, rng) for _ in range(3)]
        + [mixed_boundary]
        + [_jitter(author_1, rng) for _ in range(3)],
        axis=0,
    )

    edges_p1, weights_p1 = build_reading_order_graph(patches_p1)
    router = SpatioTemporalPrototypeRouter(
        novelty_threshold=0.60,
        min_novel_run=2,
        novel_cohesion_threshold=0.70,
    )
    res_p1 = router.route(TokenBatch(embs_p1, edges_p1, weights_p1))

    assert res_p1.num_classes == 2
    spans = aggregate_overlapping_patches(
        patches_p1, res_p1.labels, res_p1.confidences, stride=stride
    )
    # Must produce exactly 2 mutually exclusive spans covering [0, 640]
    assert len(spans) == 2
    assert spans[0].x_start == 0.0
    assert spans[-1].x_end == line_width
    assert spans[0].x_end == spans[1].x_start  # Mutually exclusive, contiguous
    assert spans[0].author_id != spans[1].author_id

    # Page 2: Author 0 returns on line 0, brand-new Author 2 appears on line 1
    patches_p2 = [
        TextPatchBox("page_02", 0, i, i * 64.0, i * 64.0 + 256.0, 448.0)
        for i in range(4)
    ] + [
        TextPatchBox("page_02", 1, i, i * 64.0, i * 64.0 + 256.0, 448.0)
        for i in range(4)
    ]
    embs_p2 = np.stack(
        [_jitter(author_0, rng) for _ in range(4)]
        + [_jitter(author_2, rng) for _ in range(4)],
        axis=0,
    )
    edges_p2, weights_p2 = build_reading_order_graph(patches_p2)
    res_p2 = router.route(TokenBatch(embs_p2, edges_p2, weights_p2))

    assert res_p2.num_classes == 3
    a0_id = spans[0].author_id
    assert np.all(res_p2.labels[:4] == a0_id)
    new_author_id = int(res_p2.labels[4])
    assert np.all(res_p2.labels[4:] == new_author_id)
    assert new_author_id not in {spans[0].author_id, spans[1].author_id}

    # HITL Feedback: merge newly discovered author into author_0
    router.apply_feedback(
        FeedbackEvent(
            action="merge",
            source_class_id=new_author_id,
            target_class_id=a0_id,
            note="Merged duplicate style of same writer",
        )
    )
    assert router.memory.num_classes == 2


def test_segment_then_route_preserves_short_cameo_and_absorbs_glitch() -> None:
    """Verify v0.2 Two-Stage Segment-then-Route DP on both glitch absorption & short turns."""
    rng = np.random.default_rng(19)
    basis = _make_unit_basis(dim=32, seed=19)
    writer_a, writer_b, glitch = basis[0], basis[1], basis[15]

    # 10 tokens of A (with 1 crossed-out glitch in the middle at idx 4),
    # followed by a 4-token 1-line cameo of B, followed by 8 tokens of A.
    seq = (
        [_jitter(writer_a, rng, scale=0.06) for _ in range(4)]
        + [glitch]
        + [_jitter(writer_a, rng, scale=0.06) for _ in range(5)]
        + [_jitter(writer_b, rng, scale=0.06) for _ in range(4)]
        + [_jitter(writer_a, rng, scale=0.06) for _ in range(8)]
    )
    batch = build_temporal_batch(np.stack(seq, axis=0), window=1)

    router = SpatioTemporalPrototypeRouter(
        routing_mode="segment",
        novelty_threshold=0.55,
        switch_penalty=1.4,
        min_segment_len=3,
    )
    res = router.route(batch)

    assert res.num_classes == 2
    # Glitch at idx 4 must be absorbed into writer_a (no ghost class)
    a_id = int(res.labels[0])
    b_id = int(res.labels[11])
    assert a_id != b_id
    assert np.all(res.labels[:10] == a_id)
    assert np.all(res.labels[10:14] == b_id)
    assert np.all(res.labels[14:] == a_id)

