from __future__ import annotations

from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.helpers.datasets import (
    do_get_dataset,
    do_search_datasets,
    get_dataset,
    search_datasets,
)
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import make_handle, make_info


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


def test_search_datasets_maps_summaries(wired) -> None:
    handle = wired()
    handle.api.responses["list_datasets"] = [
        make_info(id="owner/dataset"),
        make_info(id="other/dataset", likes=float("nan")),
    ]

    result = do_search_datasets(handle, limit=10)

    assert [item["id"] for item in result["items"]] == [
        "owner/dataset",
        "other/dataset",
    ]
    assert result["returned_count"] == 2
    assert result["has_more"] is False
    assert result["next_offset"] is None
    assert result["request_id"]
    first = result["items"][0]
    assert first["created_at"] == "2024-01-02T03:04:05"
    assert first["url"] == "https://huggingface.co/datasets/owner/dataset"
    assert "pipeline_tag" not in first
    assert "sdk" not in first
    assert result["items"][1]["likes"] is None


def test_search_datasets_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_datasets"] = [
        make_info(id=f"owner/data{index}") for index in range(4)
    ]

    result = do_search_datasets(handle, limit=2, offset=1)

    assert [item["id"] for item in result["items"]] == [
        "owner/data1",
        "owner/data2",
    ]
    assert result["has_more"] is True
    assert result["next_offset"] == 3
    assert handle.api.calls[-1] == ("list_datasets", {"limit": 4})


def test_search_datasets_limit_is_clamped_to_max_items(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_datasets"] = [
        make_info(id=f"owner/data{index}") for index in range(5)
    ]

    result = do_search_datasets(handle, limit=50)

    assert len(result["items"]) == 2
    assert result["has_more"] is True
    assert handle.api.calls[-1] == ("list_datasets", {"limit": 3})


def test_search_datasets_forwards_filters(wired) -> None:
    handle = wired()
    handle.api.responses["list_datasets"] = []

    do_search_datasets(
        handle,
        query="glue",
        author="nyu-mll",
        filter=["text-classification"],
        sort="likes",
        direction="asc",
        limit=5,
        offset=5,
    )

    assert handle.api.calls[-1] == (
        "list_datasets",
        {
            "search": "glue",
            "author": "nyu-mll",
            "filter": ["text-classification"],
            "sort": "likes",
            "limit": 11,
        },
    )


def test_search_datasets_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["list_datasets"] = [make_info(id="owner/dataset")]

    result = search_datasets(query="glue", limit=5)

    assert result["items"][0]["id"] == "owner/dataset"
    assert handle.api.calls[-1] == ("list_datasets", {"search": "glue", "limit": 6})


def test_get_dataset_maps_details(wired) -> None:
    handle = wired()
    handle.api.responses["dataset_info"] = make_info(
        id="owner/dataset",
        card_data={"task_categories": ["text-classification"]},
        siblings=[object()],
    )

    result = do_get_dataset(handle, "owner/dataset")

    assert handle.api.calls[-1] == ("dataset_info", {"repo_id": "owner/dataset"})
    assert result["card_data"] == {"task_categories": ["text-classification"]}
    assert result["files_count"] == 1
    assert result["url"] == "https://huggingface.co/datasets/owner/dataset"
    assert result["request_id"]


def test_get_dataset_forwards_revision(wired) -> None:
    handle = wired()
    handle.api.responses["dataset_info"] = make_info()

    do_get_dataset(handle, "owner/dataset", "v1")

    assert handle.api.calls[-1] == (
        "dataset_info",
        {"repo_id": "owner/dataset", "revision": "v1"},
    )


def test_get_dataset_absent_card_data_is_empty(wired) -> None:
    handle = wired()
    handle.api.responses["dataset_info"] = make_info(card_data=None)

    assert do_get_dataset(handle, "owner/dataset")["card_data"] == {}


def test_get_dataset_rejects_invalid_repo_id(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_dataset(handle, "bad repo id")

    assert caught.value.code == "INVALID_INPUT"


def test_get_dataset_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["dataset_info"] = make_info(id="owner/dataset")

    result = get_dataset("owner/dataset")

    assert result["id"] == "owner/dataset"
    assert handle.api.calls[-1] == ("dataset_info", {"repo_id": "owner/dataset"})
