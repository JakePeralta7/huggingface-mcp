"""Test adapters for the Hub client seam (no network, no real SDK calls)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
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
class FakeHfApi:
    """Stand-in for ``HfApi``: records calls and replays canned responses.

    ``responses`` is keyed by method name: list methods expect an iterable of
    info objects, info methods a single info object.
    """

    responses: dict[str, Any] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def _record(self, method: str, **kwargs: Any) -> Any:
        self.calls.append((method, kwargs))
        if method not in self.responses:
            raise AssertionError(
                f"Unexpected call to {method}; configure responses[{method!r}]"
            )
        return self.responses[method]

    def list_models(self, **kwargs: Any) -> Any:
        return iter(self._record("list_models", **kwargs))

    def list_datasets(self, **kwargs: Any) -> Any:
        return iter(self._record("list_datasets", **kwargs))

    def list_spaces(self, **kwargs: Any) -> Any:
        return iter(self._record("list_spaces", **kwargs))

    def model_info(self, repo_id: str, **kwargs: Any) -> Any:
        return self._record("model_info", repo_id=repo_id, **kwargs)

    def dataset_info(self, repo_id: str, **kwargs: Any) -> Any:
        return self._record("dataset_info", repo_id=repo_id, **kwargs)

    def space_info(self, repo_id: str, **kwargs: Any) -> Any:
        return self._record("space_info", repo_id=repo_id, **kwargs)


@dataclass
class FakeFs:
    """Stand-in for ``HfFileSystem``; later tasks add recorded methods here."""


@dataclass
class FakeHttp:
    """Stand-in for the dataset-viewer HTTP session."""

    responses: list[Any] = field(default_factory=list)


_INFO_DEFAULTS: dict[str, Any] = {
    "id": "owner/repo",
    "author": "owner",
    "sha": "0123456789abcdef",
    "created_at": datetime(2024, 1, 2, 3, 4, 5),
    "last_modified": datetime(2024, 6, 7, 8, 9, 10),
    "downloads": 123,
    "likes": 7,
    "private": False,
    "gated": False,
    "tags": ["text-generation", "pytorch"],
    "siblings": [SimpleNamespace(rfilename="config.json")],
    "card_data": None,
    "pipeline_tag": "text-generation",
    "library_name": "transformers",
    "sdk": "gradio",
    "runtime": None,
}


def make_info(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in Hub info object; defaults cover every mapped field."""
    values = dict(_INFO_DEFAULTS)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_handle(
    *,
    api: Any = None,
    fs: Any = None,
    http: Any = None,
    **settings_overrides: Any,
) -> ClientHandle:
    """Build a client handle backed by fakes; keyword args override settings."""
    return ClientHandle(
        api=FakeHfApi() if api is None else api,
        fs=FakeFs() if fs is None else fs,
        http=FakeHttp() if http is None else http,
        settings=make_settings(**settings_overrides),
    )
