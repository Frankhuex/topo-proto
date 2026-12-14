"""Shared-server hardware & multi-platform resource guards.

Enforces polite GPU VRAM fraction limits, CPU thread caps, and automatic
bf16/fp16 mixed-precision selection across RTX A4000 (Ampere) and
NTU CCDS TC1 Tesla V100 (Volta) nodes.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass

import torch

DEFAULT_VRAM_FRACTION: float = 0.75
DEFAULT_OMP_THREADS: int = 4
DEFAULT_NUM_WORKERS: int = 4
MAX_NUM_WORKERS: int = 6


@dataclass(frozen=True)
class RuntimeConfig:
    """Snapshot of the active hardware & resource guard configuration."""

    device: str
    cuda_available: bool
    vram_fraction: float | None
    omp_threads: int
    amp_dtype: torch.dtype
    gpu_name: str | None = None


def get_amp_dtype(device: str | torch.device = "cuda") -> torch.dtype:
    """Select the safest fast mixed-precision dtype for the target device.

    - Ampere+ GPUs (compute capability >= 8.0, e.g., RTX A4000): torch.bfloat16
    - Volta/Turing GPUs (compute capability >= 7.0, e.g., TC1 V100): torch.float16
    - Older GPUs or CPU: torch.float32
    """
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return torch.float32

    index = dev.index if dev.index is not None else 0
    major, _ = torch.cuda.get_device_capability(index)
    if major >= 8:
        return torch.bfloat16
    if major >= 7:
        return torch.float16
    return torch.float32


def configure_runtime(
    vram_fraction: float | None = None,
    omp_threads: int | None = None,
    device_index: int = 0,
) -> RuntimeConfig:
    """Configure CPU thread caps and CUDA per-process VRAM fraction.

    Must be called before allocating any CUDA tensors.
    """
    threads = omp_threads if omp_threads is not None else int(
        os.getenv("OMP_NUM_THREADS", str(DEFAULT_OMP_THREADS))
    )
    threads = max(1, min(threads, 8))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)

    if vram_fraction is None:
        raw_frac = os.getenv("VRAM_FRACTION", str(DEFAULT_VRAM_FRACTION))
        frac = float(raw_frac)
    else:
        frac = float(vram_fraction)

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"vram_fraction must be in (0.0, 1.0], got {frac}")

    cuda_ok = torch.cuda.is_available()
    applied_frac: float | None = None
    gpu_name: str | None = None

    if cuda_ok:
        device_str = f"cuda:{device_index}"
        gpu_name = torch.cuda.get_device_name(device_index)
        if frac < 1.0:
            torch.cuda.set_per_process_memory_fraction(frac, device=device_index)
            applied_frac = frac
        else:
            applied_frac = 1.0
        amp_dtype = get_amp_dtype(device_str)
    else:
        device_str = "cpu"
        amp_dtype = torch.float32

    return RuntimeConfig(
        device=device_str,
        cuda_available=cuda_ok,
        vram_fraction=applied_frac,
        omp_threads=threads,
        amp_dtype=amp_dtype,
        gpu_name=gpu_name,
    )


def get_dataloader_kwargs(
    num_workers: int | None = None,
    pin_memory: bool | None = None,
) -> dict[str, object]:
    """Return polite PyTorch DataLoader defaults capped for shared servers."""
    workers = DEFAULT_NUM_WORKERS if num_workers is None else int(num_workers)
    workers = max(0, min(workers, MAX_NUM_WORKERS))
    pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
    return {
        "num_workers": workers,
        "pin_memory": pin,
        "persistent_workers": workers > 0,
    }


def release_gpu_memory() -> None:
    """Aggressively reclaim unused CPU/GPU memory between pipeline stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
