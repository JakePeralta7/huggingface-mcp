"""Test adapters for the Hub client seam (no network, no real SDK calls)."""

from __future__ import annotations

import io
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

    def list_repo_tree(self, repo_id: str, **kwargs: Any) -> Any:
        return iter(self._record("list_repo_tree", repo_id=repo_id, **kwargs))

    def get_paths_info(self, repo_id: str, paths: Any = None, **kwargs: Any) -> Any:
        return self._record("get_paths_info", repo_id=repo_id, paths=paths, **kwargs)

    def list_repo_commits(self, repo_id: str, **kwargs: Any) -> Any:
        return self._record("list_repo_commits", repo_id=repo_id, **kwargs)

    def list_repo_refs(self, repo_id: str, **kwargs: Any) -> Any:
        return self._record("list_repo_refs", repo_id=repo_id, **kwargs)

    def whoami(self, **kwargs: Any) -> Any:
        return self._record("whoami", **kwargs)

    def get_user_overview(self, username: str, **kwargs: Any) -> Any:
        return self._record("get_user_overview", username=username, **kwargs)

    def list_organization_members(self, organization: str, **kwargs: Any) -> Any:
        return iter(
            self._record(
                "list_organization_members", organization=organization, **kwargs
            )
        )

    def list_collections(self, **kwargs: Any) -> Any:
        return iter(self._record("list_collections", **kwargs))

    def get_collection(self, collection_slug: str, **kwargs: Any) -> Any:
        return self._record(
            "get_collection", collection_slug=collection_slug, **kwargs
        )


@dataclass
class FakeFs:
    """Stand-in for ``HfFileSystem`` backed by an in-memory uri -> bytes map."""

    files: dict[str, bytes] = field(default_factory=dict)
    opens: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)

    def open(self, path: str, mode: str = "rb", **kwargs: Any) -> io.BytesIO:
        self.opens.append((path, mode, dict(kwargs)))
        if path not in self.files:
            raise FileNotFoundError(path)
        return io.BytesIO(self.files[path])


@dataclass
class FakeHttpResponse:
    """Stand-in for a dataset-viewer HTTP response."""

    status_code: int = 200
    payload: Any = None

    def json(self) -> Any:
        return self.payload


@dataclass
class FakeHttp:
    """Stand-in for the dataset-viewer HTTP session."""

    responses: list[Any] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)

    def get(
        self,
        url: str,
        *,
        params: Any = None,
        headers: Any = None,
        timeout: Any = None,
        **kwargs: Any,
    ) -> Any:
        self.calls.append(
            {
                "url": url,
                "params": params,
                "headers": headers,
                "timeout": timeout,
                **kwargs,
            }
        )
        if not self.responses:
            raise AssertionError("Unexpected HTTP get; configure responses")
        response = self.responses.pop(0)
        if isinstance(response, dict):
            return FakeHttpResponse(status_code=200, payload=response)
        return response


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


@dataclass
class RepoFile:
    """Stand-in ``RepoFile`` tree entry (class name matters to the mapper)."""

    path: str = "config.json"
    size: int | None = 42
    lfs: Any = None


@dataclass
class RepoFolder:
    """Stand-in ``RepoFolder`` tree entry (class name matters to the mapper)."""

    path: str = "data"


_COMMIT_DEFAULTS: dict[str, Any] = {
    "commit_id": "0123456789abcdef0123456789abcdef01234567",
    "title": "Initial commit",
    "message": "Initial commit\n\nDetails here.",
    "authors": ["owner"],
    "created_at": datetime(2024, 1, 2, 3, 4, 5),
}


def make_commit(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in ``GitCommitInfo``."""
    values = dict(_COMMIT_DEFAULTS)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_ref(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in ``GitRefInfo``."""
    values: dict[str, Any] = {
        "name": "main",
        "ref": "refs/heads/main",
        "target_commit": "0123456789abcdef",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


_USER_DEFAULTS: dict[str, Any] = {
    "username": "owner",
    "fullname": "Owner User",
    "avatar_url": "https://huggingface.co/avatars/owner.png",
    "details": "An example user.",
    "is_following": None,
    "is_pro": True,
    "num_models": 10,
    "num_datasets": 3,
    "num_spaces": 2,
    "num_discussions": 4,
    "num_papers": 0,
    "num_upvotes": 5,
    "num_likes": 6,
    "num_following": 7,
    "num_followers": 8,
    "orgs": [SimpleNamespace(name="example-org")],
}


def make_user(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in Hub ``User``."""
    values = dict(_USER_DEFAULTS)
    values.update(overrides)
    return SimpleNamespace(**values)


def make_collection_item(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in ``CollectionItem``."""
    values: dict[str, Any] = {
        "item_id": "owner/repo",
        "item_type": "model",
        "note": "A note",
        "position": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


_COLLECTION_DEFAULTS: dict[str, Any] = {
    "slug": "owner/my-collection",
    "title": "My Collection",
    "owner": "owner",
    "items": [make_collection_item()],
    "last_updated": datetime(2024, 6, 7, 8, 9, 10),
    "description": "Overview text",
    "position": 0,
    "private": False,
    "theme": "green",
    "upvotes": 3,
}


def make_collection(**overrides: Any) -> SimpleNamespace:
    """Build a stand-in Hub ``Collection``."""
    values = dict(_COLLECTION_DEFAULTS)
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
