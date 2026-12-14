"""Tests for shared-server resource guard and Web UI bind safety."""

from __future__ import annotations

import os

import pytest
import torch

from app.config import DEFAULT_HOST, DEFAULT_PORT, load_app_config
from utils.resource_guard import (
    DEFAULT_VRAM_FRACTION,
    MAX_NUM_WORKERS,
    configure_runtime,
    get_amp_dtype,
    get_dataloader_kwargs,
    release_gpu_memory,
)


def test_configure_runtime_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VRAM_FRACTION", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)

    cfg = configure_runtime()
    assert cfg.omp_threads == 4
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert cfg.cuda_available is True
    assert cfg.vram_fraction == pytest.approx(DEFAULT_VRAM_FRACTION)
    assert cfg.gpu_name is not None

    # RTX A4000 is Ampere (cc >= 8.0), so AMP dtype should be bfloat16
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8:
        assert cfg.amp_dtype is torch.bfloat16
        assert get_amp_dtype("cuda") is torch.bfloat16
    elif major >= 7:
        assert cfg.amp_dtype is torch.float16

    release_gpu_memory()


def test_configure_runtime_invalid_fraction() -> None:
    with pytest.raises(ValueError):
        configure_runtime(vram_fraction=0.0)
    with pytest.raises(ValueError):
        configure_runtime(vram_fraction=1.5)


def test_dataloader_worker_cap() -> None:
    kwargs = get_dataloader_kwargs(num_workers=16)
    assert kwargs["num_workers"] == MAX_NUM_WORKERS
    kwargs_default = get_dataloader_kwargs()
    assert kwargs_default["num_workers"] == 4


def test_app_config_loopback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TOPO_PROTO_HOST", raising=False)
    monkeypatch.delenv("TOPO_PROTO_PORT", raising=False)
    cfg = load_app_config()
    assert cfg.host == DEFAULT_HOST == "127.0.0.1"
    assert cfg.port == DEFAULT_PORT == 18600

    monkeypatch.setenv("TOPO_PROTO_HOST", "0.0.0.0")
    with pytest.raises(ValueError):
        load_app_config()
