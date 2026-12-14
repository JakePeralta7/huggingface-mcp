from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.helpers.spaces import do_get_space, do_search_spaces, get_space, search_spaces
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import make_handle, make_info


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


def test_search_spaces_maps_summaries(wired) -> None:
    handle = wired()
    handle.api.responses["list_spaces"] = [
        make_info(id="owner/space", downloads=None),
        make_info(id="other/space", sdk="docker", downloads=None, likes=float("nan")),
    ]

    result = do_search_spaces(handle, limit=10)

    assert [item["id"] for item in result["items"]] == ["owner/space", "other/space"]
    assert result["returned_count"] == 2
    assert result["has_more"] is False
    assert result["next_offset"] is None
    assert result["request_id"]
    first = result["items"][0]
    assert first["sdk"] == "gradio"
    assert first["created_at"] == "2024-01-02T03:04:05"
    assert first["url"] == "https://huggingface.co/spaces/owner/space"
    assert first["downloads"] is None
    assert result["items"][1]["likes"] is None


def test_search_spaces_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_spaces"] = [
        make_info(id=f"owner/space{index}") for index in range(5)
    ]

    result = do_search_spaces(handle, limit=2, offset=2)

    assert [item["id"] for item in result["items"]] == [
        "owner/space2",
        "owner/space3",
    ]
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert handle.api.calls[-1] == ("list_spaces", {"limit": 5})


def test_search_spaces_limit_is_clamped_to_max_items(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_spaces"] = [
        make_info(id=f"owner/space{index}") for index in range(5)
    ]

    result = do_search_spaces(handle, limit=50)

    assert len(result["items"]) == 2
    assert result["has_more"] is True
    assert handle.api.calls[-1] == ("list_spaces", {"limit": 3})


def test_search_spaces_forwards_filters(wired) -> None:
    handle = wired()
    handle.api.responses["list_spaces"] = []

    do_search_spaces(
        handle,
        query="image",
        author="owner",
        filter=["gradio"],
        sort="likes",
        direction="desc",
        limit=5,
    )

    assert handle.api.calls[-1] == (
        "list_spaces",
        {
            "search": "image",
            "author": "owner",
            "filter": ["gradio"],
            "sort": "likes",
            "limit": 6,
        },
    )


def test_search_spaces_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["list_spaces"] = [make_info(id="owner/space")]

    result = search_spaces(query="image", limit=5)

    assert result["items"][0]["id"] == "owner/space"
    assert handle.api.calls[-1] == ("list_spaces", {"search": "image", "limit": 6})


def test_get_space_maps_runtime(wired) -> None:
    handle = wired()
    handle.api.responses["space_info"] = make_info(
        runtime=SimpleNamespace(stage="RUNNING", hardware="cpu-basic"),
        card_data={"sdk": "gradio"},
        siblings=[object(), object(), object()],
    )

    result = do_get_space(handle, "owner/space")

    assert handle.api.calls[-1] == ("space_info", {"repo_id": "owner/space"})
    assert result["stage"] == "RUNNING"
    assert result["hardware"] == "cpu-basic"
    assert result["card_data"] == {"sdk": "gradio"}
    assert result["files_count"] == 3
    assert result["request_id"]


def test_get_space_absent_runtime_and_card_data(wired) -> None:
    handle = wired()
    handle.api.responses["space_info"] = make_info(runtime=None, card_data=None)

    result = do_get_space(handle, "owner/space")

    assert result["stage"] is None
    assert result["hardware"] is None
    assert result["card_data"] == {}


def test_get_space_forwards_revision(wired) -> None:
    handle = wired()
    handle.api.responses["space_info"] = make_info()

    do_get_space(handle, "owner/space", "refs/pr/2")

    assert handle.api.calls[-1] == (
        "space_info",
        {"repo_id": "owner/space", "revision": "refs/pr/2"},
    )


def test_get_space_rejects_invalid_repo_id(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_space(handle, "bad repo id")

    assert caught.value.code == "INVALID_INPUT"


def test_get_space_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["space_info"] = make_info(id="owner/space")

    result = get_space("owner/space")

    assert result["id"] == "owner/space"
    assert handle.api.calls[-1] == ("space_info", {"repo_id": "owner/space"})
