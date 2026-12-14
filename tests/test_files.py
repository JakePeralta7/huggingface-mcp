from __future__ import annotations

from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import validate_max_bytes
from huggingface_mcp.helpers.files import do_read_repo_file, read_repo_file
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import FakeFs, RepoFile, make_handle, make_info


@pytest.fixture
def wired():
    def wire(**settings: Any):
        files = settings.pop("files", {})
        api_files = settings.pop("api_files", None)
        handle = make_handle(fs=FakeFs(files=dict(files)), **settings)
        if api_files is not None:
            handle.api.responses["get_paths_info"] = api_files
        return handle

    yield wire
    runtime.set_client(None)


def _wire_file(wired, uri: str, data: bytes, size: int | None = None, **settings: Any):
    path_size = len(data) if size is None else size
    return wired(
        files={uri: data},
        api_files=[RepoFile(path="config.json", size=path_size)],
        **settings,
    )


# ---------------------------------------------------------------------------
# validate_max_bytes
# ---------------------------------------------------------------------------


def test_validate_max_bytes_defaults_and_clamps() -> None:
    assert validate_max_bytes(None, 65536) == 65536
    assert validate_max_bytes(10, 65536) == 10
    assert validate_max_bytes(10**9, 65536) == 65536


@pytest.mark.parametrize("value", [0, -1, True, "10"])
def test_validate_max_bytes_rejects(value: Any) -> None:
    with pytest.raises(ValueError, match="^max_bytes:"):
        validate_max_bytes(value, 65536)


# ---------------------------------------------------------------------------
# read_repo_file
# ---------------------------------------------------------------------------


def test_read_repo_file_reads_text(wired) -> None:
    uri = "hf://owner/repo/config.json"
    handle = _wire_file(wired, uri, b'{"key": "value"}')

    result = do_read_repo_file(handle, "owner/repo", "config.json")

    assert result["text"] == '{"key": "value"}'
    assert result["size"] == 16
    assert result["returned_bytes"] == 16
    assert result["truncated"] is False
    assert result["is_binary"] is False
    assert result["repo_id"] == "owner/repo"
    assert result["repo_type"] == "model"
    assert result["path"] == "config.json"
    assert result["revision"] is None
    assert result["request_id"]
    assert handle.fs.opens == [(uri, "rb", {})]
    assert handle.api.calls[-1] == (
        "get_paths_info",
        {
            "repo_id": "owner/repo",
            "paths": ["config.json"],
            "repo_type": "model",
        },
    )


@pytest.mark.parametrize(
    ("repo_type", "method", "ownerless", "canonical", "uri"),
    [
        (
            "model",
            "model_info",
            "bert-base-uncased",
            "google-bert/bert-base-uncased",
            "hf://google-bert/bert-base-uncased/config.json",
        ),
        (
            "dataset",
            "dataset_info",
            "squad",
            "rajpurkar/squad",
            "hf://datasets/rajpurkar/squad/config.json",
        ),
        (
            "space",
            "space_info",
            "my-space",
            "owner/my-space",
            "hf://spaces/owner/my-space/config.json",
        ),
    ],
)
def test_read_repo_file_ownerless_id_uses_canonical_uri(
    wired, repo_type: str, method: str, ownerless: str, canonical: str, uri: str
) -> None:
    handle = _wire_file(wired, uri, b'{"key": "value"}')
    handle.api.responses[method] = make_info(id=canonical)

    result = do_read_repo_file(handle, ownerless, "config.json", repo_type=repo_type)

    assert result["repo_id"] == ownerless
    assert result["text"] == '{"key": "value"}'
    assert handle.fs.opens == [(uri, "rb", {})]
    assert (method, {"repo_id": ownerless}) in handle.api.calls


@pytest.mark.parametrize("canonical", [None, ""])
def test_read_repo_file_ownerless_fallback_when_info_has_no_id(wired, canonical: Any) -> None:
    uri = "hf://bert-base-uncased/config.json"
    handle = _wire_file(wired, uri, b"{}")
    handle.api.responses["model_info"] = make_info(id=canonical)

    result = do_read_repo_file(handle, "bert-base-uncased", "config.json")

    assert result["repo_id"] == "bert-base-uncased"
    assert result["text"] == "{}"
    assert handle.fs.opens == [(uri, "rb", {})]
    assert ("model_info", {"repo_id": "bert-base-uncased"}) in handle.api.calls


def test_read_repo_file_ownerful_id_skips_canonicalization(wired) -> None:
    uri = "hf://owner/repo/config.json"
    handle = _wire_file(wired, uri, b"{}")

    result = do_read_repo_file(handle, "owner/repo", "config.json")

    assert result["repo_id"] == "owner/repo"
    assert [method for method, _kwargs in handle.api.calls] == ["get_paths_info"]


def test_read_repo_file_missing_file_maps_to_not_found(wired) -> None:
    handle = wired(files={}, api_files=[RepoFile(path="config.json", size=2)])

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_read_repo_file(handle, "owner/repo", "config.json")

    assert caught.value.code == "NOT_FOUND"


def test_read_repo_file_forwards_revision(wired) -> None:
    uri = "hf://owner/repo/README.md"
    handle = _wire_file(wired, uri, b"hello")

    result = do_read_repo_file(handle, "owner/repo", "README.md", revision="refs/pr/1")

    assert result["revision"] == "refs/pr/1"
    assert handle.fs.opens == [(uri, "rb", {"revision": "refs/pr/1"})]
    assert handle.api.calls[-1][1]["revision"] == "refs/pr/1"


def test_read_repo_file_dataset_and_space_uris(wired) -> None:
    dataset_uri = "hf://datasets/owner/repo/data.csv"
    handle = _wire_file(wired, dataset_uri, b"a,b\n1,2\n")

    result = do_read_repo_file(handle, "owner/repo", "data.csv", repo_type="dataset")

    assert result["repo_type"] == "dataset"
    assert result["text"] == "a,b\n1,2\n"

    space_uri = "hf://spaces/owner/repo/app.py"
    handle = _wire_file(wired, space_uri, b"print('hi')\n")

    result = do_read_repo_file(handle, "owner/repo", "app.py", repo_type="space")

    assert result["repo_type"] == "space"
    assert handle.fs.opens[-1][0] == space_uri


def test_read_repo_file_truncates_to_settings_cap(wired) -> None:
    uri = "hf://owner/repo/big.txt"
    handle = _wire_file(wired, uri, b"hello world", max_file_bytes=4)

    result = do_read_repo_file(handle, "owner/repo", "big.txt")

    assert result["text"] == "hell"
    assert result["returned_bytes"] == 4
    assert result["truncated"] is True
    assert result["size"] == 11


def test_read_repo_file_truncates_to_max_bytes_and_clamps(wired) -> None:
    uri = "hf://owner/repo/big.txt"
    handle = _wire_file(wired, uri, b"hello world", max_file_bytes=4)

    assert do_read_repo_file(handle, "owner/repo", "big.txt", max_bytes=2)["text"] == "he"
    clamped = do_read_repo_file(handle, "owner/repo", "big.txt", max_bytes=9999)
    assert clamped["text"] == "hell"
    assert clamped["truncated"] is True
    assert handle.fs.opens  # recorded reads


def test_read_repo_file_detects_binary(wired) -> None:
    uri = "hf://owner/repo/model.bin"
    handle = _wire_file(wired, uri, b"ab\x00cd")

    result = do_read_repo_file(handle, "owner/repo", "model.bin")

    assert result["is_binary"] is True
    assert result["text"] == ""
    assert result["returned_bytes"] == 5


def test_read_repo_file_replaces_invalid_utf8(wired) -> None:
    uri = "hf://owner/repo/note.txt"
    handle = _wire_file(wired, uri, b"caf\xff")

    result = do_read_repo_file(handle, "owner/repo", "note.txt")

    assert result["is_binary"] is False
    assert "\ufffd" in result["text"]


def test_read_repo_file_exact_cap_is_not_truncated(wired) -> None:
    uri = "hf://owner/repo/exact.txt"
    handle = _wire_file(wired, uri, b"1234", max_file_bytes=4)

    result = do_read_repo_file(handle, "owner/repo", "exact.txt")

    assert result["truncated"] is False
    assert result["text"] == "1234"


@pytest.mark.parametrize(
    "path",
    [
        "../secret.txt",
        "a/../../secret.txt",
        "/etc/passwd",
        "a//b.txt",
        "a/./b.txt",
        "hf://owner/repo/config.json",
        "..\\secret.txt",
        "a\x00b",
    ],
)
def test_read_repo_file_rejects_traversal(wired, path: str) -> None:
    handle = _wire_file(wired, "hf://owner/repo/config.json", b"{}")

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_read_repo_file(handle, "owner/repo", path)

    assert caught.value.code == "INVALID_INPUT"
    assert handle.fs.opens == []


@pytest.mark.parametrize("max_bytes", [0, -5, True])
def test_read_repo_file_rejects_bad_max_bytes(wired, max_bytes: Any) -> None:
    handle = _wire_file(wired, "hf://owner/repo/config.json", b"{}")

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_read_repo_file(handle, "owner/repo", "config.json", max_bytes=max_bytes)

    assert caught.value.code == "INVALID_INPUT"


def test_read_repo_file_rejects_bad_repo_type(wired) -> None:
    handle = _wire_file(wired, "hf://owner/repo/config.json", b"{}")

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_read_repo_file(handle, "owner/repo", "config.json", repo_type="paper")

    assert caught.value.code == "INVALID_INPUT"


def test_read_repo_file_tool_delegates(wired) -> None:
    uri = "hf://owner/repo/config.json"
    handle = _wire_file(wired, uri, b"{}")
    runtime.set_client(handle)

    result = read_repo_file("owner/repo", "config.json")

    assert result["text"] == "{}"
