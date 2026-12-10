"""Test adapters for the Hub client seam (no network, no real SDK calls)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from huggingface_mcp.client import ClientHandle
from huggingface_mcp.server import Settings


def make_settings(**overrides: Any) -> Settings:
    """Build settings with test defaults; pass e.g. ``max_items=2``."""
    values: dict[str, Any] = {
        "token": "",
        "endpoint": "https://huggingface.co",
        "datasets_server": "https://datasets-server.huggingface.co",
        "max_items": 100,
        "max_file_bytes": 65536,
    }
    values.update(overrides)
    return Settings(**values)


@dataclass
class FakeApi:
    """Stand-in for ``HfApi``; later tasks add recorded methods here."""


@dataclass
class FakeFs:
    """Stand-in for ``HfFileSystem``; later tasks add recorded methods here."""


@dataclass
class FakeHttp:
    """Stand-in for the dataset-viewer HTTP session."""

    responses: list[Any] = field(default_factory=list)


def make_handle(**overrides: Any) -> ClientHandle:
    """Build a client handle backed by fakes; overrides apply to settings."""
    return ClientHandle(
        api=FakeApi(),
        fs=FakeFs(),
        http=FakeHttp(),
        settings=make_settings(**overrides),
    )
