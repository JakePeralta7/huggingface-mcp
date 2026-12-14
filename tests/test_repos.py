from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import validate_path, validate_repo_type
from huggingface_mcp.helpers.repos import (
    do_list_repo_commits,
    do_list_repo_files,
    do_list_repo_refs,
    list_repo_files,
    list_repo_refs,
)
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import RepoFile, RepoFolder, make_commit, make_handle, make_ref


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_validate_repo_type_accepts_kinds() -> None:
    assert validate_repo_type("model") == "model"
    assert validate_repo_type("dataset") == "dataset"
    assert validate_repo_type("space") == "space"


@pytest.mark.parametrize("repo_type", ["", "MODEL", "paper", "models"])
def test_validate_repo_type_rejects(repo_type: str) -> None:
    with pytest.raises(ValueError, match="^repo_type:"):
        validate_repo_type(repo_type)


@pytest.mark.parametrize(
    "path", ["config.json", "data/train.csv", "a/b/c/d.txt", "file-name_1.json"]
)
def test_validate_path_accepts(path: str) -> None:
    assert validate_path(path) == path


def test_validate_path_allows_none() -> None:
    assert validate_path(None) is None


@pytest.mark.parametrize(
    "path",
    [
        "",
        "/config.json",
        "../config.json",
        "a/../b",
        "./config.json",
        "a/./b",
        "a//b",
        "a/",
        "hf://owner/repo/config.json",
        "a\\b.json",
        "a\x00b",
        "a" * 1025,
    ],
)
def test_validate_path_rejects(path: str) -> None:
    with pytest.raises(ValueError, match="^path:"):
        validate_path(path)


# ---------------------------------------------------------------------------
# list_repo_files
# ---------------------------------------------------------------------------


def test_list_repo_files_maps_entries(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_tree"] = [
        RepoFile(path="config.json", size=42, lfs=object()),
        RepoFolder(path="data"),
        RepoFile(path="model.safetensors", size=None, lfs=None),
    ]

    result = do_list_repo_files(handle, "owner/repo")

    assert result["items"] == [
        {"path": "config.json", "type": "file", "size": 42, "lfs": True},
        {"path": "data", "type": "folder", "size": None, "lfs": False},
        {"path": "model.safetensors", "type": "file", "size": None, "lfs": False},
    ]
    assert result["returned_count"] == 3
    assert result["has_more"] is False
    assert result["request_id"]


def test_list_repo_files_forwards_arguments(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_tree"] = []

    do_list_repo_files(
        handle,
        "owner/repo",
        repo_type="dataset",
        revision="refs/pr/1",
        path="data",
        recursive=True,
    )

    assert handle.api.calls[-1] == (
        "list_repo_tree",
        {
            "repo_id": "owner/repo",
            "path_in_repo": "data",
            "recursive": True,
            "repo_type": "dataset",
            "revision": "refs/pr/1",
        },
    )


def test_list_repo_files_defaults(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_tree"] = []

    do_list_repo_files(handle, "owner/repo")

    assert handle.api.calls[-1] == (
        "list_repo_tree",
        {
            "repo_id": "owner/repo",
            "path_in_repo": None,
            "recursive": False,
            "repo_type": "model",
        },
    )


def test_list_repo_files_paginates_locally(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_tree"] = [
        RepoFile(path=f"file{index}.txt", size=index) for index in range(5)
    ]

    result = do_list_repo_files(handle, "owner/repo", limit=2, offset=2)

    assert [item["path"] for item in result["items"]] == ["file2.txt", "file3.txt"]
    assert result["has_more"] is True
    assert result["next_offset"] == 4


def test_list_repo_files_limit_is_clamped(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_repo_tree"] = [
        RepoFile(path=f"file{index}.txt", size=index) for index in range(5)
    ]

    result = do_list_repo_files(handle, "owner/repo", limit=50)

    assert len(result["items"]) == 2
    assert result["has_more"] is True


def test_list_repo_files_rejects_traversal(wired) -> None:
    handle = wired()

    with pytest.raises(Exception) as caught:
        do_list_repo_files(handle, "owner/repo", path="../secret.txt")

    assert "INVALID_INPUT" in str(caught.value)


def test_list_repo_files_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["list_repo_tree"] = [RepoFile()]

    result = list_repo_files("owner/repo", limit=5)

    assert result["items"][0]["path"] == "config.json"
    assert handle.api.calls[-1][0] == "list_repo_tree"


# ---------------------------------------------------------------------------
# list_repo_commits
# ---------------------------------------------------------------------------


def test_list_repo_commits_maps_and_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_commits"] = [
        make_commit(commit_id=f"commit{index}", message=f"message {index}") for index in range(5)
    ]

    result = do_list_repo_commits(handle, "owner/repo", limit=2, offset=2)

    assert [item["commit_id"] for item in result["items"]] == ["commit2", "commit3"]
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    first = result["items"][0]
    assert first["title"] == "Initial commit"
    assert first["authors"] == ["owner"]
    assert first["created_at"] == "2024-01-02T03:04:05"
    assert handle.api.calls[-1] == (
        "list_repo_commits",
        {"repo_id": "owner/repo", "repo_type": "model"},
    )


def test_list_repo_commits_truncates_long_messages(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_commits"] = [make_commit(message="x" * 5000, title="y" * 5000)]

    result = do_list_repo_commits(handle, "owner/repo")

    assert len(result["items"][0]["message"]) == 2000
    assert len(result["items"][0]["title"]) == 2000


def test_list_repo_commits_forwards_revision(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_commits"] = []

    do_list_repo_commits(handle, "owner/repo", repo_type="space", revision="main")

    assert handle.api.calls[-1] == (
        "list_repo_commits",
        {"repo_id": "owner/repo", "repo_type": "space", "revision": "main"},
    )


# ---------------------------------------------------------------------------
# list_repo_refs
# ---------------------------------------------------------------------------


def test_list_repo_refs_maps_refs(wired) -> None:
    handle = wired()
    branch = make_ref()
    tag = make_ref(name="v1.0.0", ref="refs/tags/v1.0.0")
    handle.api.responses["list_repo_refs"] = SimpleNamespace(
        branches=[branch], tags=[tag], pull_requests=None, converts=[]
    )

    result = do_list_repo_refs(handle, "owner/repo")

    assert result["branches"] == [
        {"name": "main", "ref": "refs/heads/main", "target_commit": "0123456789abcdef"}
    ]
    assert result["tags"][0]["name"] == "v1.0.0"
    assert result["pull_requests"] == []
    assert result["has_more"] is False
    assert result["next_offset"] is None
    assert result["request_id"]
    assert handle.api.calls[-1] == (
        "list_repo_refs",
        {
            "repo_id": "owner/repo",
            "repo_type": "model",
            "include_pull_requests": False,
        },
    )


def test_list_repo_refs_includes_pull_requests(wired) -> None:
    handle = wired()
    pull = make_ref(name="1", ref="refs/pr/1")
    handle.api.responses["list_repo_refs"] = SimpleNamespace(
        branches=[], tags=[], pull_requests=[pull], converts=[]
    )

    result = do_list_repo_refs(handle, "owner/repo", include_pull_requests=True)

    assert result["pull_requests"][0]["ref"] == "refs/pr/1"
    assert handle.api.calls[-1][1]["include_pull_requests"] is True


def _refs_response(branches: int, tags: int, pull_requests: int) -> SimpleNamespace:
    return SimpleNamespace(
        branches=[make_ref(name=f"branch{index}") for index in range(branches)],
        tags=[make_ref(name=f"tag{index}", ref=f"refs/tags/tag{index}") for index in range(tags)],
        pull_requests=[
            make_ref(name=f"pr{index}", ref=f"refs/pr/{index}") for index in range(pull_requests)
        ],
        converts=[],
    )


def test_list_repo_refs_paginates_each_list(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_refs"] = _refs_response(5, 5, 5)

    result = do_list_repo_refs(handle, "owner/repo", include_pull_requests=True, limit=2, offset=2)

    assert [ref["name"] for ref in result["branches"]] == ["branch2", "branch3"]
    assert [ref["name"] for ref in result["tags"]] == ["tag2", "tag3"]
    assert [ref["name"] for ref in result["pull_requests"]] == ["pr2", "pr3"]
    assert result["has_more"] is True
    assert result["next_offset"] == 4


def test_list_repo_refs_last_page_has_no_more(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_refs"] = _refs_response(5, 5, 5)

    result = do_list_repo_refs(handle, "owner/repo", limit=2, offset=4)

    assert [ref["name"] for ref in result["branches"]] == ["branch4"]
    assert [ref["name"] for ref in result["tags"]] == ["tag4"]
    assert result["has_more"] is False
    assert result["next_offset"] is None


def test_list_repo_refs_has_more_when_only_one_list_extends(wired) -> None:
    handle = wired()
    handle.api.responses["list_repo_refs"] = _refs_response(1, 5, 0)

    result = do_list_repo_refs(handle, "owner/repo", limit=2, offset=0)

    assert [ref["name"] for ref in result["branches"]] == ["branch0"]
    assert [ref["name"] for ref in result["tags"]] == ["tag0", "tag1"]
    assert result["pull_requests"] == []
    assert result["has_more"] is True
    assert result["next_offset"] == 2


def test_list_repo_refs_limit_is_clamped_to_max_items(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_repo_refs"] = _refs_response(5, 5, 5)

    result = do_list_repo_refs(handle, "owner/repo", limit=50)

    assert len(result["branches"]) == 2
    assert len(result["tags"]) == 2
    assert len(result["pull_requests"]) == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 2


@pytest.mark.parametrize(("limit", "offset"), [(0, 0), (-1, 0), (1, -1), (True, 0), (1, False)])
def test_list_repo_refs_rejects_invalid_paging(wired, limit: Any, offset: Any) -> None:
    handle = wired()
    handle.api.responses["list_repo_refs"] = _refs_response(1, 1, 1)

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_list_repo_refs(handle, "owner/repo", limit=limit, offset=offset)

    assert caught.value.code == "INVALID_INPUT"
    assert handle.api.calls == []


def test_list_repo_refs_tool_delegates_paging(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["list_repo_refs"] = _refs_response(5, 5, 5)

    result = list_repo_refs("owner/repo", limit=2, offset=4)

    assert [ref["name"] for ref in result["branches"]] == ["branch4"]
    assert result["has_more"] is False
    assert result["next_offset"] is None
