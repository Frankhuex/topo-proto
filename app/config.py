"""Security-first configuration for the local HITL Web UI.

Shared-server constraint: bind ONLY to 127.0.0.1 on an uncommon port (18600)
and access from a local machine via SSH port forwarding.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 18600


@dataclass(frozen=True)
class AppConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT


def load_app_config(allow_external: bool = False) -> AppConfig:
    """Load Web UI bind settings while guarding against accidental 0.0.0.0 binds."""
    host = os.getenv("TOPO_PROTO_HOST", DEFAULT_HOST)
    port = int(os.getenv("TOPO_PROTO_PORT", str(DEFAULT_PORT)))
    if not allow_external and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"Refusing to bind Web UI to non-loopback host '{host}' on a shared server. "
            "Use SSH port forwarding to 127.0.0.1 instead."
        )
    return AppConfig(host=host, port=port)
