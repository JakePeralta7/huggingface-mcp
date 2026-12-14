"""Dataset-viewer tools backed by the datasets-server HTTP API."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle, ViewerError, _viewer_get  # noqa: F401
from huggingface_mcp.results import RowsResult, SplitsResult, StatisticsResult
from huggingface_mcp.schema import (
    Offset,
    RepoId,
    RowLength,
    ViewerConfig,
    ViewerSplit,
)


@runtime.hf_errors
def do_list_dataset_splits(client: ClientHandle, repo_id: str) -> SplitsResult:
    """Return the dataset-viewer splits for one dataset repository."""
    repo_id = hf_client.validate_repo_id(repo_id)
    payload = _viewer_get(client, "splits", {"dataset": repo_id})
    return SplitsResult(
        **hf_client.splits_details(payload, repo_id),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_dataset_splits(repo_id: RepoId) -> SplitsResult:
    """List dataset-viewer configs and splits for a Hugging Face dataset."""
    return do_list_dataset_splits(runtime.get_client(), repo_id)


@runtime.hf_errors
def do_get_dataset_rows(
    client: ClientHandle,
    repo_id: str,
    config: str,
    split: str,
    offset: int = 0,
    length: int = 20,
) -> RowsResult:
    """Return one capped page of dataset-viewer rows."""
    repo_id = hf_client.validate_repo_id(repo_id)
    config = hf_client.validate_viewer_arg(config, name="config")
    split = hf_client.validate_viewer_arg(split, name="split")
    length, offset = hf_client.validate_page(length, offset, client.settings.max_items)
    length = min(length, 100)
    payload = _viewer_get(
        client,
        "rows",
        {
            "dataset": repo_id,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        },
    )
    return RowsResult(
        **hf_client.rows_details(payload, repo_id, config, split),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_dataset_rows(
    repo_id: RepoId,
    config: ViewerConfig,
    split: ViewerSplit,
    offset: Offset = 0,
    length: RowLength = 20,
) -> RowsResult:
    """Fetch rows from a dataset-viewer config and split."""
    return do_get_dataset_rows(runtime.get_client(), repo_id, config, split, offset, length)


@runtime.hf_errors
def do_get_dataset_statistics(
    client: ClientHandle, repo_id: str, config: str, split: str
) -> StatisticsResult:
    """Return dataset-viewer statistics for one config and split."""
    repo_id = hf_client.validate_repo_id(repo_id)
    config = hf_client.validate_viewer_arg(config, name="config")
    split = hf_client.validate_viewer_arg(split, name="split")
    payload = _viewer_get(
        client,
        "statistics",
        {"dataset": repo_id, "config": config, "split": split},
    )
    return StatisticsResult(
        **hf_client.statistics_details(payload, repo_id, config, split),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_dataset_statistics(
    repo_id: RepoId, config: ViewerConfig, split: ViewerSplit
) -> StatisticsResult:
    """Fetch dataset-viewer statistics for a config and split."""
    return do_get_dataset_statistics(runtime.get_client(), repo_id, config, split)
