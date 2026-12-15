"""Spatio-Temporal Open-World Prototype Router."""

from __future__ import annotations

from typing import Literal

import numpy as np

from core.graph import find_connected_novel_runs, smooth_assignments
from core.memory import DynamicPrototypeMemory, l2_normalize
from core.segmenter import robust_segment_embedding, segment_sequence_dp
from core.types import FeedbackEvent, RoutingResult, TokenBatch


class SpatioTemporalPrototypeRouter:
    """Domain-agnostic open-world router with topological continuity & HITL.

    Supports two routing modes for controlled ablation studies:
      - `routing_mode="token"` (v0.1): per-token OOD persistence gate + graph smoothing.
      - `routing_mode="segment"` (v0.2, recommended): Two-Stage Segment-then-Route
        using exact spherical DP changepoint segmentation + robust trimmed segment
        pooling before open-world prototype matching/expansion.
    """

    def __init__(
        self,
        novelty_threshold: float = 0.55,
        min_novel_run: int = 2,
        novel_cohesion_threshold: float = 0.65,
        smooth_alpha: float = 0.5,
        smooth_iters: int = 2,
        routing_mode: Literal["token", "segment"] = "token",
        switch_penalty: float = 1.6,
        min_segment_len: int = 3,
        trim_keep_ratio: float = 0.70,
        memory: DynamicPrototypeMemory | None = None,
    ) -> None:
        self.novelty_threshold = float(novelty_threshold)
        self.min_novel_run = max(1, int(min_novel_run))
        self.novel_cohesion_threshold = float(novel_cohesion_threshold)
        self.smooth_alpha = float(smooth_alpha)
        self.smooth_iters = int(smooth_iters)
        self.routing_mode = routing_mode
        self.switch_penalty = float(switch_penalty)
        self.min_segment_len = max(1, int(min_segment_len))
        self.trim_keep_ratio = float(trim_keep_ratio)
        self.memory = memory if memory is not None else DynamicPrototypeMemory()

    def route(
        self,
        batch: TokenBatch,
        update_memory: bool = True,
    ) -> RoutingResult:
        """Route a TokenBatch, expanding prototypes for persistent novel runs."""
        n = batch.num_tokens
        if n == 0:
            return RoutingResult(
                labels=np.zeros((0,), dtype=np.int64),
                confidences=np.zeros((0,), dtype=np.float32),
                is_novel=np.zeros((0,), dtype=bool),
                num_classes=self.memory.num_classes,
            )

        if self.routing_mode == "segment":
            return self._route_segment_then_route(batch, update_memory=update_memory)
        return self._route_token_level(batch, update_memory=update_memory)

    def _route_segment_then_route(
        self,
        batch: TokenBatch,
        update_memory: bool = True,
    ) -> RoutingResult:
        """Two-Stage Segment-then-Route: DP changepoint segmentation -> segment routing."""
        n = batch.num_tokens
        norm_embs = l2_normalize(batch.embeddings)

        segments = segment_sequence_dp(
            norm_embs,
            switch_penalty=self.switch_penalty,
            min_segment_len=self.min_segment_len,
        )

        labels = np.full((n,), -1, dtype=np.int64)
        confidences = np.zeros((n,), dtype=np.float32)
        is_novel = np.zeros((n,), dtype=bool)

        for start, end in segments:
            seg_embs = norm_embs[start:end]
            seg_proto = robust_segment_embedding(
                seg_embs, keep_ratio=self.trim_keep_ratio
            )
            best_cids, best_sims = self.memory.match(seg_proto)
            cid = int(best_cids[0])
            sim = float(best_sims[0])

            if cid >= 0 and sim >= self.novelty_threshold:
                labels[start:end] = cid
                confidences[start:end] = np.clip(seg_embs @ seg_proto, 0.0, 1.0)
                if update_memory:
                    self.memory.update_class(cid, seg_proto)
            else:
                if update_memory:
                    new_cid = self.memory.create_class(seg_proto)
                else:
                    new_cid = self.memory.num_classes
                labels[start:end] = new_cid
                confidences[start:end] = np.clip(seg_embs @ seg_proto, 0.0, 1.0)
                is_novel[start:end] = True

        return RoutingResult(
            labels=labels,
            confidences=confidences,
            is_novel=is_novel,
            num_classes=self.memory.num_classes,
        )

    def _route_token_level(
        self,
        batch: TokenBatch,
        update_memory: bool = True,
    ) -> RoutingResult:
        """v0.1 per-token OOD persistence gate + graph label smoothing."""
        n = batch.num_tokens

        norm_embs = l2_normalize(batch.embeddings)
        raw_labels, raw_sims = self.memory.match(norm_embs)

        novel_mask = (raw_labels < 0) | (raw_sims < self.novelty_threshold)
        is_novel = np.zeros((n,), dtype=bool)
        initialized_indices: set[int] = set()

        if np.any(novel_mask):
            components = find_connected_novel_runs(
                novel_mask=novel_mask,
                norm_embeddings=norm_embs,
                edges=batch.edges,
                sim_threshold=self.novel_cohesion_threshold,
            )

            # Edge case: completely cold memory with no run meeting min_novel_run
            force_largest_if_empty = self.memory.num_classes == 0 and all(
                len(c) < self.min_novel_run for c in components
            )
            largest_comp = max(components, key=len) if force_largest_if_empty else None

            for comp in components:
                comp_embs = norm_embs[comp]
                comp_centroid = l2_normalize(comp_embs.mean(axis=0))

                # Re-check against memory in case an earlier component in this same
                # batch already spawned the class for this author/state.
                re_cid, re_sim = self.memory.match(comp_centroid)
                if int(re_cid[0]) >= 0 and float(re_sim[0]) >= self.novelty_threshold:
                    cid = int(re_cid[0])
                    raw_labels[comp] = cid
                    raw_sims[comp] = float(re_sim[0])
                    continue

                allow_spawn = len(comp) >= self.min_novel_run or comp is largest_comp
                if allow_spawn:
                    if update_memory:
                        cid = self.memory.create_class(comp_embs)
                    else:
                        cid = self.memory.num_classes
                    raw_labels[comp] = cid
                    # Confidence relative to the newly formed centroid
                    raw_sims[comp] = np.clip(comp_embs @ comp_centroid, 0.0, 1.0)
                    is_novel[comp] = True
                    initialized_indices.update(comp)
                else:
                    # OOD Persistence Gate: isolated transition/mixed token.
                    # Do NOT spawn a ghost class; leave for topological smoothing.
                    raw_labels[comp] = -1
                    raw_sims[comp] = 0.0

        # Topological smoothing over graph G
        labels, confidences = smooth_assignments(
            labels=raw_labels,
            confidences=raw_sims,
            edges=batch.edges,
            edge_weights=batch.edge_weights,
            alpha=self.smooth_alpha,
            num_iters=self.smooth_iters,
        )

        # Fallback for any still-unassigned disconnected singleton tokens
        unassigned = np.where(labels < 0)[0]
        if len(unassigned) > 0:
            fb_cids, fb_sims = self.memory.match(norm_embs[unassigned])
            labels[unassigned] = fb_cids
            confidences[unassigned] = np.clip(fb_sims, 0.0, 1.0)

        # Incrementally update prototypes for confident non-initializer tokens
        if update_memory:
            for idx in range(n):
                if idx in initialized_indices:
                    continue
                cid = int(labels[idx])
                if cid >= 0 and float(confidences[idx]) >= self.novelty_threshold:
                    self.memory.update_class(cid, norm_embs[idx])

        return RoutingResult(
            labels=labels,
            confidences=confidences.astype(np.float32),
            is_novel=is_novel,
            num_classes=self.memory.num_classes,
        )

    def apply_feedback(self, event: FeedbackEvent) -> None:
        """Apply HITL / external feedback directly into DynamicPrototypeMemory."""
        if event.action == "merge":
            if event.source_class_id is None or event.target_class_id is None:
                raise ValueError("merge requires source_class_id and target_class_id")
            self.memory.merge_classes(event.source_class_id, event.target_class_id)
        elif event.action in ("reassign", "confirm"):
            if event.target_class_id is None or event.embeddings is None:
                raise ValueError(
                    f"{event.action} requires target_class_id and embeddings"
                )
            self.memory.reassign_embeddings(event.embeddings, event.target_class_id)
        else:
            raise ValueError(f"Unsupported feedback action: {event.action}")
