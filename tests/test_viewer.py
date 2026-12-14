from __future__ import annotations

from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import ViewerError, _viewer_get, validate_viewer_arg
from huggingface_mcp.helpers.viewer import (
    do_get_dataset_rows,
    do_get_dataset_statistics,
    do_list_dataset_splits,
    get_dataset_rows,
)
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import FakeHttp, FakeHttpResponse, make_handle


@pytest.fixture
def wired():
    def wire(**settings: Any):
        http = settings.pop("http", None)
        handle = make_handle(http=http if http is not None else FakeHttp(), **settings)
        return handle

    yield wire
    runtime.set_client(None)


def _http_with(payload: Any, status_code: int = 200) -> FakeHttp:
    return FakeHttp(responses=[FakeHttpResponse(status_code=status_code, payload=payload)])


# ---------------------------------------------------------------------------
# validate_viewer_arg / _viewer_get
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["cola", "train", "my-config_1"])
def test_validate_viewer_arg_accepts(value: str) -> None:
    assert validate_viewer_arg(value, name="config") == value


@pytest.mark.parametrize("value", ["", "a" * 257, "bad\nname", "bad\x00name"])
def test_validate_viewer_arg_rejects(value: str) -> None:
    with pytest.raises(ValueError, match="^config:"):
        validate_viewer_arg(value, name="config")


def test_viewer_get_sends_bearer_only_with_token(wired) -> None:
    handle = wired(http=_http_with({"ok": True}))

    assert _viewer_get(handle, "splits", {"dataset": "owner/repo"}) == {"ok": True}
    call = handle.http.calls[-1]
    assert call["url"] == "https://datasets-server.huggingface.co/splits"
    assert call["params"] == {"dataset": "owner/repo"}
    assert call["headers"] == {}
    assert call["timeout"] == 30.0

    authed = wired(http=_http_with({"ok": True}), token="hf_test-token")
    _viewer_get(authed, "rows", {"dataset": "owner/repo"})
    assert authed.http.calls[-1]["headers"] == {"Authorization": "Bearer hf_test-token"}


def test_viewer_get_raises_viewer_error(wired) -> None:
    handle = wired(http=_http_with({"error": "dataset not found"}, status_code=404))

    with pytest.raises(ViewerError) as caught:
        _viewer_get(handle, "splits", {"dataset": "owner/repo"})

    assert caught.value.status_code == 404
    assert "dataset not found" in str(caught.value)


# ---------------------------------------------------------------------------
# list_dataset_splits
# ---------------------------------------------------------------------------


def test_list_dataset_splits_maps_payload(wired) -> None:
    handle = wired(
        http=_http_with(
            {
                "splits": [
                    {"dataset": "nyu-mll/glue", "config": "cola", "split": "train"},
                    {"dataset": "nyu-mll/glue", "config": "cola", "split": "validation"},
                ],
                "pending": [{"config": "sst2", "split": "train"}],
                "failed": [{"config": "mrpc", "split": "train", "reason": "boom"}],
            }
        )
    )

    result = do_list_dataset_splits(handle, "nyu-mll/glue")

    assert result["dataset"] == "nyu-mll/glue"
    assert result["splits"] == [
        {"config": "cola", "split": "train"},
        {"config": "cola", "split": "validation"},
    ]
    assert result["pending"] == [{"config": "sst2", "split": "train"}]
    assert result["failed"][0]["reason"] == "boom"
    assert result["request_id"]
    call = handle.http.calls[-1]
    assert call["url"] == "https://datasets-server.huggingface.co/splits"
    assert call["params"] == {"dataset": "nyu-mll/glue"}


def test_list_dataset_splits_maps_error_status(wired) -> None:
    handle = wired(http=_http_with({"error": "nope"}, status_code=429))

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_list_dataset_splits(handle, "owner/repo")

    assert caught.value.code == "RATE_LIMITED"


def test_list_dataset_splits_rejects_invalid_repo_id(wired) -> None:
    handle = wired(http=_http_with({}))

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_list_dataset_splits(handle, "bad repo id")

    assert caught.value.code == "INVALID_INPUT"
    assert handle.http.calls == []


# ---------------------------------------------------------------------------
# get_dataset_rows
# ---------------------------------------------------------------------------


def test_get_dataset_rows_maps_and_clamps_length(wired) -> None:
    handle = wired(
        http=_http_with(
            {
                "features": [{"name": "label", "dtype": "int64"}],
                "rows": [
                    {
                        "row_idx": 0,
                        "row": {"label": 1, "text": "x" * 5000, "score": float("nan")},
                    },
                    {"row_idx": 1, "row": {"label": 0, "nested": {"a": [1, 2]}}},
                ],
                "num_rows_total": 3668,
            }
        )
    )

    result = do_get_dataset_rows(handle, "nyu-mll/glue", "cola", "train", offset=5, length=500)

    assert result["dataset"] == "nyu-mll/glue"
    assert result["config"] == "cola"
    assert result["split"] == "train"
    assert result["features"] == [{"name": "label", "dtype": "int64"}]
    assert result["num_rows_total"] == 3668
    assert result["rows"][0]["row_idx"] == 0
    assert result["rows"][0]["row"]["label"] == 1
    assert len(result["rows"][0]["row"]["text"]) == 2000
    assert result["rows"][0]["row"]["score"] is None
    assert result["rows"][1]["row"]["nested"] == {"a": [1, 2]}
    assert result["request_id"]
    call = handle.http.calls[-1]
    assert call["url"] == "https://datasets-server.huggingface.co/rows"
    assert call["params"] == {
        "dataset": "nyu-mll/glue",
        "config": "cola",
        "split": "train",
        "offset": 5,
        "length": 100,
    }


def test_get_dataset_rows_respects_max_items_cap(wired) -> None:
    handle = wired(http=_http_with({"features": [], "rows": []}), max_items=30)

    do_get_dataset_rows(handle, "owner/repo", "cfg", "train", length=500)

    assert handle.http.calls[-1]["params"]["length"] == 30


def test_get_dataset_rows_error_maps_to_not_found(wired) -> None:
    handle = wired(http=_http_with({"error": "split not found"}, status_code=404))

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_dataset_rows(handle, "owner/repo", "cfg", "train")

    assert caught.value.code == "NOT_FOUND"


@pytest.mark.parametrize(
    ("config", "split", "offset", "length"),
    [
        ("", "train", 0, 20),
        ("cfg", "", 0, 20),
        ("cfg", "train", -1, 20),
        ("cfg", "train", 0, 0),
        ("cfg", "train", 0, True),
    ],
)
def test_get_dataset_rows_rejects_bad_args(
    wired, config: str, split: str, offset: Any, length: Any
) -> None:
    handle = wired(http=_http_with({}))

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_dataset_rows(handle, "owner/repo", config, split, offset=offset, length=length)

    assert caught.value.code == "INVALID_INPUT"
    assert handle.http.calls == []


def test_get_dataset_rows_tool_delegates(wired) -> None:
    handle = wired(http=_http_with({"features": [], "rows": [], "num_rows_total": 0}))
    runtime.set_client(handle)

    result = get_dataset_rows("owner/repo", "cfg", "train", length=5)

    assert result["rows"] == []


# ---------------------------------------------------------------------------
# get_dataset_statistics
# ---------------------------------------------------------------------------


def test_get_dataset_statistics_maps_payload(wired) -> None:
    handle = wired(
        http=_http_with(
            {
                "num_examples": 8551,
                "partial": False,
                "statistics": [
                    {
                        "name": "sentence",
                        "type": "string",
                        "num_valid": 8551,
                    }
                ],
            }
        )
    )

    result = do_get_dataset_statistics(handle, "nyu-mll/glue", "cola", "train")

    assert result["dataset"] == "nyu-mll/glue"
    assert result["config"] == "cola"
    assert result["split"] == "train"
    assert result["num_examples"] == 8551
    assert result["partial"] is False
    assert result["statistics"] == [{"name": "sentence", "type": "string", "num_valid": 8551}]
    assert result["request_id"]
    call = handle.http.calls[-1]
    assert call["url"] == "https://datasets-server.huggingface.co/statistics"
    assert call["params"] == {
        "dataset": "nyu-mll/glue",
        "config": "cola",
        "split": "train",
    }
