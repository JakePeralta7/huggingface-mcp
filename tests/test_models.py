from __future__ import annotations

import dataclasses
from datetime import date, datetime
from enum import Enum
from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import (
    json_safe,
    page,
    validate_page,
    validate_repo_id,
    validate_revision,
)
from huggingface_mcp.helpers.models import do_get_model, do_search_models, get_model, search_models
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import FakeHfApi, make_handle, make_info


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


# ---------------------------------------------------------------------------
# client.py helpers
# ---------------------------------------------------------------------------


def test_validate_repo_id_accepts_hub_ids() -> None:
    assert validate_repo_id("openai-community/gpt2") == "openai-community/gpt2"


@pytest.mark.parametrize("repo_id", ["", "bad repo id", "owner/repo/extra/"])
def test_validate_repo_id_prefixes_errors(repo_id: str) -> None:
    with pytest.raises(ValueError, match="^repo_id:"):
        validate_repo_id(repo_id)


@pytest.mark.parametrize("revision", ["main", "refs/pr/1", "v1.0.0", "abc_123", None])
def test_validate_revision_accepts(revision: str | None) -> None:
    assert validate_revision(revision) == revision


@pytest.mark.parametrize(
    "revision",
    ["", "..", "../etc", "/main", "main@sha", "bad space", "a" * 257],
)
def test_validate_revision_rejects(revision: str) -> None:
    with pytest.raises(ValueError, match="^revision:"):
        validate_revision(revision)


def test_validate_page_clamps_limit() -> None:
    assert validate_page(5, 0, 100) == (5, 0)
    assert validate_page(500, 10, 100) == (100, 10)


@pytest.mark.parametrize(
    ("limit", "offset"), [(0, 0), (-1, 0), (1, -1), (True, 0), (1, False), ("1", 0)]
)
def test_validate_page_rejects_bad_values(limit: Any, offset: Any) -> None:
    with pytest.raises(ValueError):
        validate_page(limit, offset, 100)


def test_page_slices_and_reports_more() -> None:
    items = list(range(10))
    assert page(items, 3, 2) == ([2, 3, 4], True)
    assert page(items, 3, 8) == ([8, 9], False)
    assert page([], 3, 0) == ([], False)


class Color(Enum):
    RED = "red"


@dataclasses.dataclass
class Point:
    x: int
    label: str


def test_json_safe_maps_sdk_values() -> None:
    assert json_safe(None) is None
    assert json_safe(True) is True
    assert json_safe(3) == 3
    assert json_safe(1.5) == 1.5
    assert json_safe(float("nan")) is None
    assert json_safe(float("inf")) is None
    assert json_safe(float("-inf")) is None
    assert json_safe(datetime(2024, 1, 2, 3, 4, 5)) == "2024-01-02T03:04:05"
    assert json_safe(date(2024, 1, 2)) == "2024-01-02"
    assert json_safe(Color.RED) == "red"
    assert json_safe(Point(1, "a")) == {"x": 1, "label": "a"}
    assert json_safe({"x": [1, float("nan")]}) == {"x": [1, None]}
    assert json_safe((1, "a")) == [1, "a"]
    assert json_safe("abcdef", max_string=3) == "abc"
    assert isinstance(json_safe(object()), str)


# ---------------------------------------------------------------------------
# search_models
# ---------------------------------------------------------------------------


def test_search_models_maps_summaries(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = [
        make_info(),
        make_info(id="other/repo", downloads=float("inf")),
    ]

    result = do_search_models(handle, limit=10)

    assert [item["id"] for item in result["items"]] == ["owner/repo", "other/repo"]
    assert result["returned_count"] == 2
    assert result["has_more"] is False
    assert result["next_offset"] is None
    assert result["request_id"]
    first = result["items"][0]
    assert first["created_at"] == "2024-01-02T03:04:05"
    assert first["last_modified"] == "2024-06-07T08:09:10"
    assert first["url"] == "https://huggingface.co/owner/repo"
    assert first["pipeline_tag"] == "text-generation"
    assert first["library_name"] == "transformers"
    assert result["items"][1]["downloads"] is None


def test_search_models_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = [make_info(id=f"owner/repo{index}") for index in range(5)]

    result = do_search_models(handle, limit=2, offset=2)

    assert [item["id"] for item in result["items"]] == [
        "owner/repo2",
        "owner/repo3",
    ]
    assert result["returned_count"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert handle.api.calls[-1] == ("list_models", {"limit": 5})


def test_search_models_last_page_has_no_more(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = [make_info(id=f"owner/repo{index}") for index in range(5)]

    result = do_search_models(handle, limit=2, offset=4)

    assert result["has_more"] is False
    assert result["next_offset"] is None
    assert len(result["items"]) == 1


def test_search_models_limit_is_clamped_to_max_items(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_models"] = [make_info(id=f"owner/repo{index}") for index in range(5)]

    result = do_search_models(handle, limit=50)

    assert len(result["items"]) == 2
    assert result["has_more"] is True
    assert handle.api.calls[-1] == ("list_models", {"limit": 3})


def test_search_models_forwards_filters(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = []

    do_search_models(
        handle,
        query="bert",
        author="google",
        filter=["pytorch", "text-classification"],
        sort="downloads",
        direction="desc",
        limit=5,
    )

    assert handle.api.calls[-1] == (
        "list_models",
        {
            "search": "bert",
            "author": "google",
            "filter": ["pytorch", "text-classification"],
            "sort": "downloads",
            "limit": 6,
        },
    )


def test_search_models_omits_none_filters(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = []

    do_search_models(handle)

    assert handle.api.calls[-1] == ("list_models", {"limit": 21})


def test_search_models_drops_unsupported_direction(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = []

    do_search_models(handle, direction="asc")

    assert "direction" not in handle.api.calls[-1][1]


class DirectionAwareApi(FakeHfApi):
    """A fake whose list method does accept the SDK's optional direction."""

    def list_models(self, *, direction: int | None = None, **kwargs: Any) -> Any:
        return super().list_models(direction=direction, **kwargs)


def test_search_models_maps_direction_when_supported() -> None:
    api = DirectionAwareApi(responses={"list_models": []})
    do_search_models(make_handle(api=api), direction="desc")

    assert api.calls[-1][1]["direction"] == -1


def test_search_models_caps_tags(wired) -> None:
    handle = wired()
    handle.api.responses["list_models"] = [make_info(tags=[f"tag{index}" for index in range(150)])]

    result = do_search_models(handle)

    assert len(result["items"][0]["tags"]) == 100


def test_search_models_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["list_models"] = [make_info()]

    result = search_models(query="gpt2", limit=5)

    assert result["items"][0]["id"] == "owner/repo"
    assert handle.api.calls[-1] == ("list_models", {"search": "gpt2", "limit": 6})


# ---------------------------------------------------------------------------
# get_model
# ---------------------------------------------------------------------------


def test_get_model_maps_details(wired) -> None:
    handle = wired()
    handle.api.responses["model_info"] = make_info(
        card_data={"license": "mit"}, siblings=[object(), object()]
    )

    result = do_get_model(handle, "owner/repo")

    assert handle.api.calls[-1] == ("model_info", {"repo_id": "owner/repo"})
    assert result["card_data"] == {"license": "mit"}
    assert result["files_count"] == 2
    assert result["url"] == "https://huggingface.co/owner/repo"
    assert result["request_id"]


def test_get_model_forwards_revision(wired) -> None:
    handle = wired()
    handle.api.responses["model_info"] = make_info()

    do_get_model(handle, "owner/repo", "refs/pr/1")

    assert handle.api.calls[-1] == (
        "model_info",
        {"repo_id": "owner/repo", "revision": "refs/pr/1"},
    )


def test_get_model_maps_card_data_object(wired) -> None:
    class Card:
        def to_dict(self) -> dict[str, Any]:
            return {"license": "apache-2.0", "metrics": [float("nan")]}

    handle = wired()
    handle.api.responses["model_info"] = make_info(card_data=Card())

    result = do_get_model(handle, "owner/repo")

    assert result["card_data"] == {"license": "apache-2.0", "metrics": [None]}


def test_get_model_absent_card_data_is_empty(wired) -> None:
    handle = wired()
    handle.api.responses["model_info"] = make_info(card_data=None, siblings=None)

    result = do_get_model(handle, "owner/repo")

    assert result["card_data"] == {}
    assert result["files_count"] is None


def test_get_model_uses_configured_endpoint(wired) -> None:
    handle = wired(endpoint="https://hub.example.com")
    handle.api.responses["model_info"] = make_info()

    assert do_get_model(handle, "owner/repo")["url"] == "https://hub.example.com/owner/repo"


def test_get_model_rejects_invalid_repo_id(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_model(handle, "bad repo id")

    assert caught.value.code == "INVALID_INPUT"


def test_get_model_rejects_invalid_revision(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_model(handle, "owner/repo", "../main")

    assert caught.value.code == "INVALID_INPUT"


def test_get_model_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    handle.api.responses["model_info"] = make_info(card_data={"license": "mit"})

    result = get_model("owner/repo")

    assert result["card_data"] == {"license": "mit"}
    assert handle.api.calls[-1] == ("model_info", {"repo_id": "owner/repo"})
