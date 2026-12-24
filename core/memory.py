"""Dynamic multi-prototype memory supporting open-set expansion and HITL updates."""

from __future__ import annotations

from typing import Any

import numpy as np

from core.types import Prototype


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Unit L2-normalize a 1D vector or 2D batch of vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


class DynamicPrototypeMemory:
    """Stores one or more unit prototypes per discovered class ID."""

    def __init__(
        self,
        ema_decay: float = 0.9,
        sub_prototype_threshold: float = 0.72,
        max_prototypes_per_class: int = 4,
    ) -> None:
        self.ema_decay = float(ema_decay)
        self.sub_prototype_threshold = float(sub_prototype_threshold)
        self.max_prototypes_per_class = int(max_prototypes_per_class)

        self._prototypes: dict[int, list[Prototype]] = {}
        self._next_class_id: int = 0
        self._next_proto_seq: int = 0

    @property
    def class_ids(self) -> list[int]:
        return sorted(self._prototypes.keys())

    @property
    def num_classes(self) -> int:
        return len(self._prototypes)

    def get_prototypes(self, class_id: int) -> list[Prototype]:
        return list(self._prototypes.get(class_id, []))

    def _new_proto_id(self, class_id: int) -> str:
        pid = f"c{class_id}_p{self._next_proto_seq}"
        self._next_proto_seq += 1
        return pid

    def match(self, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Match L2-normalized embeddings (N, D) against all stored prototypes.

        Returns:
            (best_class_ids, best_cosine_similarities) each of shape (N,).
            If memory is empty, returns (-1, -1.0).
        """
        embs = l2_normalize(embeddings)
        if embs.ndim == 1:
            embs = embs[None, :]
        n = embs.shape[0]

        if not self._prototypes:
            return (
                np.full((n,), -1, dtype=np.int64),
                np.full((n,), -1.0, dtype=np.float32),
            )

        proto_vecs: list[np.ndarray] = []
        proto_classes: list[int] = []
        for cid in self.class_ids:
            for proto in self._prototypes[cid]:
                proto_vecs.append(proto.vector)
                proto_classes.append(cid)

        mat = np.stack(proto_vecs, axis=0)  # (P, D)
        sims = embs @ mat.T  # (N, P)
        best_idx = np.argmax(sims, axis=1)
        best_sims = sims[np.arange(n), best_idx].astype(np.float32)
        best_cids = np.asarray(
            [proto_classes[int(idx)] for idx in best_idx], dtype=np.int64
        )
        return best_cids, best_sims

    def create_class(self, embeddings: np.ndarray) -> int:
        """Create a new class from one or more embeddings (K->K+1)."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        normed = l2_normalize(arr)
        centroid = l2_normalize(normed.mean(axis=0))

        cid = self._next_class_id
        self._next_class_id += 1
        proto = Prototype(
            prototype_id=self._new_proto_id(cid),
            class_id=cid,
            vector=centroid,
            count=int(len(normed)),
        )
        self._prototypes[cid] = [proto]
        return cid

    def update_class(self, class_id: int, embedding: np.ndarray) -> None:
        """Incrementally update an existing class with a new observation.

        Spawns an additional sub-prototype when similarity falls below
        `sub_prototype_threshold` (capturing style/state drift) up to
        `max_prototypes_per_class`.
        """
        vec = l2_normalize(embedding)
        if class_id not in self._prototypes:
            self._prototypes[class_id] = [
                Prototype(
                    prototype_id=self._new_proto_id(class_id),
                    class_id=class_id,
                    vector=vec,
                    count=1,
                )
            ]
            self._next_class_id = max(self._next_class_id, class_id + 1)
            return

        protos = self._prototypes[class_id]
        sims = [float(np.dot(vec, p.vector)) for p in protos]
        best_i = int(np.argmax(sims))
        best_sim = sims[best_i]

        if (
            best_sim < self.sub_prototype_threshold
            and len(protos) < self.max_prototypes_per_class
        ):
            protos.append(
                Prototype(
                    prototype_id=self._new_proto_id(class_id),
                    class_id=class_id,
                    vector=vec,
                    count=1,
                )
            )
            return

        target = protos[best_i]
        updated = self.ema_decay * target.vector + (1.0 - self.ema_decay) * vec
        target.vector = l2_normalize(updated)
        target.count += 1

    def merge_classes(self, source_class_id: int, target_class_id: int) -> None:
        """HITL operation: merge `source_class_id` into `target_class_id`."""
        if source_class_id == target_class_id:
            return
        if source_class_id not in self._prototypes:
            raise KeyError(f"source_class_id {source_class_id} not found")
        if target_class_id not in self._prototypes:
            raise KeyError(f"target_class_id {target_class_id} not found")

        src_protos = self._prototypes.pop(source_class_id)
        dst_protos = self._prototypes[target_class_id]

        for p in src_protos:
            if len(dst_protos) < self.max_prototypes_per_class:
                dst_protos.append(
                    Prototype(
                        prototype_id=self._new_proto_id(target_class_id),
                        class_id=target_class_id,
                        vector=p.vector.copy(),
                        count=p.count,
                    )
                )
            else:
                # Fold into closest existing destination prototype weighted by count
                sims = [float(np.dot(p.vector, d.vector)) for d in dst_protos]
                best_i = int(np.argmax(sims))
                d = dst_protos[best_i]
                total = d.count + p.count
                d.vector = l2_normalize(
                    (d.count * d.vector + p.count * p.vector) / float(total)
                )
                d.count = total

    def reassign_embeddings(
        self,
        embeddings: np.ndarray,
        target_class_id: int,
    ) -> None:
        """HITL operation: reinforce `target_class_id` with corrected tokens."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        for vec in arr:
            self.update_class(target_class_id, vec)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full multi-prototype memory bank to a JSON-safe dict."""
        return {
            "ema_decay": self.ema_decay,
            "sub_prototype_threshold": self.sub_prototype_threshold,
            "max_prototypes_per_class": self.max_prototypes_per_class,
            "next_class_id": self._next_class_id,
            "next_proto_seq": self._next_proto_seq,
            "classes": {
                str(cid): [
                    {
                        "prototype_id": p.prototype_id,
                        "class_id": p.class_id,
                        "vector": [float(v) for v in p.vector.tolist()],
                        "count": int(p.count),
                    }
                    for p in self._prototypes[cid]
                ]
                for cid in self.class_ids
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DynamicPrototypeMemory:
        """Reconstruct a DynamicPrototypeMemory from a serialized dict."""
        mem = cls(
            ema_decay=float(data.get("ema_decay", 0.9)),
            sub_prototype_threshold=float(data.get("sub_prototype_threshold", 0.72)),
            max_prototypes_per_class=int(data.get("max_prototypes_per_class", 4)),
        )
        mem._next_class_id = int(data.get("next_class_id", 0))
        mem._next_proto_seq = int(data.get("next_proto_seq", 0))
        for cid_str, plist in data.get("classes", {}).items():
            cid = int(cid_str)
            mem._prototypes[cid] = [
                Prototype(
                    prototype_id=str(item["prototype_id"]),
                    class_id=int(item["class_id"]),
                    vector=l2_normalize(np.asarray(item["vector"], dtype=np.float32)),
                    count=int(item.get("count", 1)),
                )
                for item in plist
            ]
            mem._next_class_id = max(mem._next_class_id, cid + 1)
        return mem
