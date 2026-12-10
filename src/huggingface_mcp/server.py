"""huggingface-mcp entrypoint: settings, wiring, and stdio startup.

Settings are read from the environment exactly once here; helper modules never
touch ``os.environ``. ``token`` is excluded from ``repr`` so a leaked
representation can never expose it.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

from huggingface_mcp import __version__
from huggingface_mcp import runtime
from huggingface_mcp.client import create_client

# Importing the helper modules registers their tools on the shared MCP server.
from huggingface_mcp.helpers import collections as _collections  # noqa: F401
from huggingface_mcp.helpers import datasets as _datasets  # noqa: F401
from huggingface_mcp.helpers import files as _files  # noqa: F401
from huggingface_mcp.helpers import models as _models  # noqa: F401
from huggingface_mcp.helpers import repos as _repos  # noqa: F401
from huggingface_mcp.helpers import spaces as _spaces  # noqa: F401
from huggingface_mcp.helpers import users as _users  # noqa: F401
from huggingface_mcp.helpers import viewer as _viewer  # noqa: F401

_DEFAULT_ENDPOINT = "https://huggingface.co"
_DEFAULT_DATASETS_SERVER = "https://datasets-server.huggingface.co"
_DEFAULT_MAX_ITEMS = 100
_DEFAULT_MAX_FILE_BYTES = 65536

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Settings:
    token: str = field(repr=False)
    endpoint: str
    datasets_server: str
    max_items: int
    max_file_bytes: int


def _env_url(name: str, raw: str | None, default: str) -> str:
    """Validate an http(s) URL and strip its trailing slash."""
    value = (raw or "").strip() or default
    if not value.startswith(("http://", "https://")):
        raise RuntimeError(
            f"Invalid {name}: {raw!r} (expected an http:// or https:// URL)"
        )
    value = value.rstrip("/")
    if not value.partition("://")[2]:
        raise RuntimeError(
            f"Invalid {name}: {raw!r} (expected an http:// or https:// URL)"
        )
    return value


def _env_int(name: str, raw: str | None, default: int) -> int:
    """Parse an integer environment variable that must be at least 1."""
    value = (raw or "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        raise RuntimeError(
            f"Invalid {name}: {raw!r} (expected an integer >= 1)"
        ) from None
    if parsed < 1:
        raise RuntimeError(f"{name} must be >= 1: {parsed!r}")
    return parsed


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Load and validate settings from a mapping (defaults to ``os.environ``)."""
    env = os.environ if env is None else env
    return Settings(
        token=env.get("HF_TOKEN", "").strip(),
        endpoint=_env_url("HF_ENDPOINT", env.get("HF_ENDPOINT"), _DEFAULT_ENDPOINT),
        datasets_server=_env_url(
            "HF_DATASETS_SERVER",
            env.get("HF_DATASETS_SERVER"),
            _DEFAULT_DATASETS_SERVER,
        ),
        max_items=_env_int("HF_MAX_ITEMS", env.get("HF_MAX_ITEMS"), _DEFAULT_MAX_ITEMS),
        max_file_bytes=_env_int(
            "HF_MAX_FILE_BYTES", env.get("HF_MAX_FILE_BYTES"), _DEFAULT_MAX_FILE_BYTES
        ),
    )


class _CorrelationFilter(logging.Filter):
    """Give records from third-party libraries a correlation ID."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "correlation_id"):
            record.correlation_id = runtime.get_correlation_id() or "init"
        return True


def main() -> None:
    """Wire the client and run the stdio MCP server."""
    settings = load_settings()

    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(_CorrelationFilter())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s [%(correlation_id)s] %(message)s",
        handlers=[handler],
    )

    runtime.set_client(create_client(settings))
    logger.info(
        "server_start",
        extra={"correlation_id": "init", "version": __version__},
    )
    runtime.mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
