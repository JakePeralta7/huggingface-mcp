"""Environment-backed settings for huggingface-mcp.

Settings are read from the environment exactly once by ``load_settings``;
helper modules never touch ``os.environ``. ``token`` is excluded from ``repr``
so a leaked representation can never expose it.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

_DEFAULT_ENDPOINT = "https://huggingface.co"
_DEFAULT_DATASETS_SERVER = "https://datasets-server.huggingface.co"
_DEFAULT_MAX_ITEMS = 100
_DEFAULT_MAX_FILE_BYTES = 65536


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
        raise RuntimeError(f"Invalid {name}: {raw!r} (expected an http:// or https:// URL)")
    value = value.rstrip("/")
    if not value.partition("://")[2]:
        raise RuntimeError(f"Invalid {name}: {raw!r} (expected an http:// or https:// URL)")
    return value


def _env_int(name: str, raw: str | None, default: int) -> int:
    """Parse an integer environment variable that must be at least 1."""
    value = (raw or "").strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        raise RuntimeError(f"Invalid {name}: {raw!r} (expected an integer >= 1)") from None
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
