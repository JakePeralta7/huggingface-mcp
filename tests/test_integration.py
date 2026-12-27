"""Live Hugging Face checks. Skipped unless HF_INTEGRATION=1.

Anonymous public read-only checks against the live Hub and the dataset
viewer; needs network, performs no writes::

    $env:HF_INTEGRATION = "1"
    uv run pytest -q -m integration
"""

from __future__ import annotations

import os

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import create_client
from huggingface_mcp.helpers.files import read_repo_file
from huggingface_mcp.helpers.models import get_model, search_models
from huggingface_mcp.helpers.repos import list_repo_files
from huggingface_mcp.helpers.users import whoami
from huggingface_mcp.helpers.viewer import get_dataset_rows, list_dataset_splits
from huggingface_mcp.settings import load_settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("HF_INTEGRATION") != "1",
        reason="set HF_INTEGRATION=1 for live Hub checks",
    ),
]


def _env() -> dict[str, str]:
    # Anonymous on purpose: the token is forced empty even if the shell has
    # one, so whoami and the public reads exercise the unsigned path.
    return {
        "HF_TOKEN": "",
        "HF_ENDPOINT": os.getenv("HF_ENDPOINT", "https://huggingface.co"),
        "HF_DATASETS_SERVER": os.getenv(
            "HF_DATASETS_SERVER", "https://datasets-server.huggingface.co"
        ),
        "HF_MAX_ITEMS": "100",
        "HF_MAX_FILE_BYTES": "65536",
    }


@pytest.fixture(scope="module")
def wired_client():
    runtime.set_client(create_client(load_settings(_env())))
    try:
        yield
    finally:
        runtime.set_client(None)


def test_whoami_is_anonymous(wired_client) -> None:
    result = whoami()

    assert result["authenticated"] is False
    assert result["name"] is None
    assert result["request_id"]


def test_get_model(wired_client) -> None:
    result = get_model("bert-base-uncased")

    # The Hub redirects this legacy ID to its canonical owner/name form.
    assert result["id"].endswith("bert-base-uncased")
    assert result["url"].endswith("bert-base-uncased")
    assert result["request_id"]


def test_list_and_read_repo_files(wired_client) -> None:
    listing = list_repo_files("bert-base-uncased", repo_type="model", limit=5)

    assert 1 <= listing["returned_count"] <= 5
    assert listing["returned_count"] == len(listing["items"])
    assert all(item["path"] for item in listing["items"])
    assert listing["request_id"]

    content = read_repo_file("bert-base-uncased", "config.json")

    assert content["repo_id"].endswith("bert-base-uncased")
    assert content["path"] == "config.json"
    assert content["is_binary"] is False
    assert content["truncated"] is False
    assert content["returned_bytes"] > 0
    assert "model_type" in content["text"]
    assert content["request_id"]


def test_search_models(wired_client) -> None:
    result = search_models(query="bert", limit=3)

    assert 1 <= result["returned_count"] <= 3
    assert result["returned_count"] == len(result["items"])
    assert all(item["id"] for item in result["items"])
    assert result["request_id"]


def test_dataset_viewer_splits_and_rows(wired_client) -> None:
    splits = list_dataset_splits("nyu-mll/glue")

    assert splits["dataset"] == "nyu-mll/glue"
    pairs = {(entry["config"], entry["split"]) for entry in splits["splits"]}
    assert ("cola", "train") in pairs
    assert splits["request_id"]

    rows = get_dataset_rows("nyu-mll/glue", "cola", "train", length=2)

    assert rows["dataset"] == "nyu-mll/glue"
    assert rows["config"] == "cola"
    assert rows["split"] == "train"
    assert len(rows["rows"]) == 2
    assert rows["rows"][0]["row"]
    assert rows["features"]
    assert rows["num_rows_total"] is not None and rows["num_rows_total"] > 0
    assert rows["request_id"]
