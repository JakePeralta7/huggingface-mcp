from __future__ import annotations

from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import validate_collection_slug
from huggingface_mcp.helpers.collections import (
    do_get_collection,
    do_list_collections,
    get_collection,
)
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import make_collection, make_collection_item, make_handle


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


# ---------------------------------------------------------------------------
# validate_collection_slug
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "slug", ["owner/my-collection", "my-org/collection_1", "a/b", "owner/coll.1"]
)
def test_validate_collection_slug_accepts(slug: str) -> None:
    assert validate_collection_slug(slug) == slug


@pytest.mark.parametrize(
    "slug",
    [
        "",
        "owner",
        "owner/",
        "/collection",
        "a/b/c",
        "owner/../collection",
        "bad owner/collection",
        "owner/bad slug",
        "owner/..",
        "owner/trailing.",
        "owner/-leading",
    ],
)
def test_validate_collection_slug_rejects(slug: str) -> None:
    with pytest.raises(ValueError, match="^slug:"):
        validate_collection_slug(slug)


# ---------------------------------------------------------------------------
# list_collections
# ---------------------------------------------------------------------------


def test_list_collections_maps_summaries(wired) -> None:
    handle = wired()
    handle.api.responses["list_collections"] = [
        make_collection(
            slug="owner/first",
            title="First",
            items=[make_collection_item(), make_collection_item(position=1)],
        ),
        make_collection(slug="owner/second", title="Second", items=[]),
    ]

    result = do_list_collections(handle, limit=10)

    assert result["items"] == [
        {"slug": "owner/first", "title": "First", "owner": "owner", "items_count": 2},
        {"slug": "owner/second", "title": "Second", "owner": "owner", "items_count": 0},
    ]
    assert result["returned_count"] == 2
    assert result["has_more"] is False
    assert result["request_id"]
    assert handle.api.calls[-1] == ("list_collections", {"limit": 11})


def test_list_collections_forwards_owner_and_item(wired) -> None:
    handle = wired()
    handle.api.responses["list_collections"] = []

    do_list_collections(handle, owner="owner", item="model:owner/repo", limit=5)

    assert handle.api.calls[-1] == (
        "list_collections",
        {"owner": "owner", "item": "model:owner/repo", "limit": 6},
    )


def test_list_collections_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_collections"] = [
        make_collection(slug=f"owner/coll{index}") for index in range(5)
    ]

    result = do_list_collections(handle, limit=2, offset=2)

    assert [item["slug"] for item in result["items"]] == ["owner/coll2", "owner/coll3"]
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert handle.api.calls[-1] == ("list_collections", {"limit": 5})


def test_list_collections_limit_is_clamped(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_collections"] = [
        make_collection(slug=f"owner/coll{index}") for index in range(5)
    ]

    result = do_list_collections(handle, limit=50)

    assert len(result["items"]) == 2
    assert handle.api.calls[-1] == ("list_collections", {"limit": 3})


def test_list_collections_rejects_invalid_owner(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_list_collections(handle, owner="bad owner")

    assert caught.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# get_collection
# ---------------------------------------------------------------------------


def test_get_collection_maps_details(wired) -> None:
    handle = wired()
    handle.api.responses["get_collection"] = make_collection(
        items=[
            make_collection_item(),
            make_collection_item(
                item_id="owner/dataset", item_type="dataset", note=None, position=1
            ),
        ]
    )

    result = do_get_collection(handle, "owner/my-collection")

    assert result["slug"] == "owner/my-collection"
    assert result["title"] == "My Collection"
    assert result["owner"] == "owner"
    assert result["overview"] == "Overview text"
    assert result["last_modified"] == "2024-06-07T08:09:10"
    assert result["upvotes"] == 3
    assert result["items"] == [
        {"item_id": "owner/repo", "item_type": "model", "note": "A note", "position": 0},
        {"item_id": "owner/dataset", "item_type": "dataset", "note": None, "position": 1},
    ]
    assert result["request_id"]
    assert handle.api.calls[-1] == (
        "get_collection",
        {"collection_slug": "owner/my-collection"},
    )


def test_get_collection_rejects_invalid_slug(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_collection(handle, "not-a-slug")

    assert caught.value.code == "INVALID_INPUT"


def test_get_collection_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["get_collection"] = make_collection()

    assert get_collection("owner/my-collection")["slug"] == "owner/my-collection"
