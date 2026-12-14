"""Shared utilities for TopoProto."""

from utils.resource_guard import (
    RuntimeConfig,
    configure_runtime,
    get_amp_dtype,
    get_dataloader_kwargs,
    release_gpu_memory,
)

__all__ = [
    "RuntimeConfig",
    "configure_runtime",
    "get_amp_dtype",
    "get_dataloader_kwargs",
    "release_gpu_memory",
]
