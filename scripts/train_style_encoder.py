"""Train the disentangled handwriting style encoder on CASIA-HWDB 2.0.

Enforces shared-server resource guards (VRAM_FRACTION=0.75, OMP_NUM_THREADS=4,
num_workers<=4) and automatic bf16 (RTX A4000) / fp16 (TC1 V100) mixed precision.
Evaluates Zero-Shot Unseen Writer Verification (ROC-AUC & EER) on HWDB2.0Test.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from adapters.handwriting.augmentations import HandwritingStyleAugment, short_ink_patch
from adapters.handwriting.encoder import IMAGENET_MEAN, IMAGENET_STD
from adapters.handwriting.manuscript_noise import DEFECTS, perturb
from adapters.handwriting.style_model import DisentangledStyleNet, SubCenterArcFaceHead
from utils.resource_guard import (
    configure_runtime,
    get_dataloader_kwargs,
    release_gpu_memory,
)


def _crop_or_pad(gray: np.ndarray, window_width: int, rng: np.random.Generator | None) -> np.ndarray:
    h, w = gray.shape[:2]
    if w >= window_width:
        x0 = int(rng.integers(0, w - window_width + 1)) if rng is not None else (w - window_width) // 2
        return gray[:, x0 : x0 + window_width]
    bg = int(np.median(gray))
    canvas = np.full((h, window_width), bg, dtype=np.uint8)
    canvas[:, :w] = gray
    return canvas


class HWDBLinePatchDataset(Dataset):
    """Loads height-normalized CASIA-HWDB2 line PNGs and yields (3, 64, 256) crops."""

    def __init__(
        self,
        split_dir: Path,
        window_width: int = 256,
        train: bool = True,
        writer_to_idx: dict[str, int] | None = None,
        short_prob: float = 0.0,
        defect_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.split_dir = split_dir
        self.window_width = int(window_width)
        self.train = bool(train)
        self.seed = seed
        self.epoch = torch.zeros(1, dtype=torch.long).share_memory_()
        if not 0 <= short_prob <= 1:
            raise ValueError("short_prob must be in [0, 1]")
        self.short_prob = short_prob
        if not 0 <= defect_prob <= 1:
            raise ValueError("defect_prob must be in [0, 1]")
        self.defect_prob = defect_prob
        self.augment = HandwritingStyleAugment() if train else None

        manifest = split_dir / "manifest.jsonl"
        records = [
            json.loads(line)
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if writer_to_idx is None:
            writers = sorted({r["writer_id"] for r in records})
            self.writer_to_idx = {w: i for i, w in enumerate(writers)}
        else:
            self.writer_to_idx = writer_to_idx

        self.samples: list[tuple[Path, int]] = [
            (split_dir / r["path"], self.writer_to_idx[r["writer_id"]])
            for r in records
            if r["writer_id"] in self.writer_to_idx
        ]
        self.donors = defaultdict(list)
        if self.train and self.defect_prob:
            for path, writer in self.samples:
                self.donors[writer].append(path)
            if len(self.donors) < 2:
                raise ValueError("Donors require two or more training writers")
        self._mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self._std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    @property
    def num_writers(self) -> int:
        return len(self.writer_to_idx)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable training input: {img_path}")

        # Separate streams keep both the original crop and paper effects paired.
        key = (self.seed, int(self.epoch[0]), idx)
        rng = np.random.default_rng(key) if self.train else None
        patch = _crop_or_pad(gray, self.window_width, rng)

        if self.augment is not None:
            if self.short_prob:
                short_rng = np.random.default_rng((*key, 1))
                if short_rng.random() < self.short_prob:
                    patch = short_ink_patch(patch, short_rng)
            rgb = self.augment(patch, rng=rng)
            if self.defect_prob:
                noise_rng = np.random.default_rng((*key, 2))
                if noise_rng.random() < self.defect_prob:
                    kind = str(noise_rng.choice(DEFECTS))
                    donor = None
                    if kind in ("bleed", "neighbor"):
                        other = noise_rng.choice([w for w in self.donors if w != label])
                        paths = self.donors[other]
                        path = paths[noise_rng.integers(len(paths))]
                        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                        if image is None:
                            raise ValueError(f"Unreadable donor: {path}")
                        donor = _crop_or_pad(image, self.window_width, noise_rng)
                    rgb = perturb(rgb, kind, noise_rng, donor)
        else:
            rgb = cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB)

        arr = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        arr = (arr - self._mean) / self._std
        return torch.from_numpy(arr), label


@torch.inference_mode()
def evaluate_unseen_writers(
    model: DisentangledStyleNet,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_pairs: int = 4000,
) -> dict[str, float]:
    """Zero-shot verification on unseen writers (ROC-AUC, EER, cosine margin)."""
    model.eval()
    all_embs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    use_amp = device.type == "cuda" and amp_dtype in (torch.bfloat16, torch.float16)

    for imgs, labels in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                embs = model(imgs)
        else:
            embs = model(imgs)
        all_embs.append(embs.float().cpu().numpy())
        all_labels.append(labels.numpy())

    embs_np = np.concatenate(all_embs, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)

    by_writer: dict[int, list[int]] = defaultdict(list)
    for idx, lab in enumerate(labels_np.tolist()):
        by_writer[lab].append(idx)
    valid_writers = [w for w, idxs in by_writer.items() if len(idxs) >= 2]

    rng = np.random.default_rng(42)
    pos_sims: list[float] = []
    neg_sims: list[float] = []

    half = num_pairs // 2
    for _ in range(half):
        w = valid_writers[int(rng.integers(0, len(valid_writers)))]
        i, j = rng.choice(by_writer[w], size=2, replace=False)
        pos_sims.append(float(np.dot(embs_np[i], embs_np[j])))

        w1, w2 = rng.choice(valid_writers, size=2, replace=False)
        i1 = int(rng.choice(by_writer[w1]))
        i2 = int(rng.choice(by_writer[w2]))
        neg_sims.append(float(np.dot(embs_np[i1], embs_np[i2])))

    y_true = np.array([1] * len(pos_sims) + [0] * len(neg_sims), dtype=np.int32)
    y_score = np.array(pos_sims + neg_sims, dtype=np.float32)

    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))

    pos_mean = float(np.mean(pos_sims))
    neg_mean = float(np.mean(neg_sims))
    return {
        "roc_auc": round(auc, 4),
        "eer": round(eer, 4),
        "pos_cos_mean": round(pos_mean, 4),
        "neg_cos_mean": round(neg_mean, 4),
        "cos_margin": round(pos_mean - neg_mean, 4),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train disentangled handwriting style encoder.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/casia_hwdb/processed"))
    parser.add_argument("--ckpt-out", type=Path, default=Path("checkpoints/convnext_tiny_arcface_best.pt"))
    parser.add_argument("--log-out", type=Path, default=Path("outputs/step4a/train_history.json"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--embedding-dim", type=int, default=512)
    parser.add_argument("--window-width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short-prob", type=float, default=0)
    parser.add_argument("--defect-prob", type=float, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.short_prob or args.defect_prob) and (
        args.ckpt_out.resolve()
        == Path("checkpoints/convnext_tiny_arcface_best.pt").resolve()
        or args.log_out.resolve() == Path("outputs/step4a/train_history.json").resolve()
    ):
        raise ValueError(
            "Set separate --ckpt-out and --log-out for experimental training"
        )
    cfg = configure_runtime()
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    device = torch.device(cfg.device)
    print(
        f"[Runtime] device={cfg.device} ({cfg.gpu_name}), "
        f"vram_fraction={cfg.vram_fraction}, amp={cfg.amp_dtype}, omp={cfg.omp_threads}"
    )

    train_ds = HWDBLinePatchDataset(
        args.data_dir / "train",
        window_width=args.window_width,
        train=True,
        short_prob=args.short_prob,
        defect_prob=args.defect_prob,
        seed=args.seed,
    )
    val_ds = HWDBLinePatchDataset(args.data_dir / "test", window_width=args.window_width, train=False)
    if train_ds.writer_to_idx.keys() & val_ds.writer_to_idx.keys():
        raise ValueError("Training and validation writers overlap")
    print(
        f"[Data] train: {len(train_ds)} lines ({train_ds.num_writers} writers) | "
        f"unseen val: {len(val_ds)} lines ({val_ds.num_writers} writers)"
    )

    dl_kwargs = get_dataloader_kwargs()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kwargs)

    model = DisentangledStyleNet(embedding_dim=args.embedding_dim, pretrained=True).to(device)
    arcface = SubCenterArcFaceHead(
        in_features=args.embedding_dim,
        num_classes=train_ds.num_writers,
        sub_centers=2,
        scale=30.0,
        margin=0.35,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.features.parameters(), "lr": args.lr * 0.3},
            {"params": model.gem.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.lr},
            {"params": arcface.parameters(), "lr": args.lr * 2.0},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    use_amp = device.type == "cuda" and cfg.amp_dtype in (torch.bfloat16, torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp_dtype is torch.float16))

    # Epoch 0 baseline (before fine-tuning)
    init_metrics = evaluate_unseen_writers(model, val_loader, device, cfg.amp_dtype)
    print(f"[Epoch 00 / Pre-train] unseen val: {init_metrics}")

    history: list[dict[str, float | int]] = [{"epoch": 0, "train_loss": 0.0, **init_metrics}]
    best_auc = init_metrics["roc_auc"]
    args.ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    args.log_out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_ds.epoch[0] = epoch
        t0 = time.time()
        model.train()
        arcface.train()
        running_loss = 0.0
        steps = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=cfg.amp_dtype):
                    embs = model(imgs)
                    loss = arcface(embs, labels)
            else:
                embs = model(imgs)
                loss = arcface(embs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(steps, 1)
        val_metrics = evaluate_unseen_writers(model, val_loader, device, cfg.amp_dtype)
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "elapsed_sec": round(elapsed, 1),
            **val_metrics,
        }
        history.append(record)
        print(
            f"[Epoch {epoch:02d}/{args.epochs:02d}] loss={avg_loss:.4f} "
            f"auc={val_metrics['roc_auc']:.4f} eer={val_metrics['eer']:.4f} "
            f"margin={val_metrics['cos_margin']:.4f} ({elapsed:.1f}s)"
        )

        if val_metrics["roc_auc"] >= best_auc:
            best_auc = val_metrics["roc_auc"]
            torch.save(
                {
                    "epoch": epoch,
                    "embedding_dim": args.embedding_dim,
                    "backbone": "convnext_tiny",
                    "metrics": val_metrics,
                    "training": {
                        k: str(v) if isinstance(v, Path) else v
                        for k, v in vars(args).items()
                    },
                    "model_state_dict": model.state_dict(),
                },
                args.ckpt_out,
            )

        args.log_out.write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[Done] Best unseen-writer ROC-AUC={best_auc:.4f} saved to {args.ckpt_out}")
    release_gpu_memory()


if __name__ == "__main__":
    main()
