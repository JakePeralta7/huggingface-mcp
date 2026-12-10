"""Dataset-viewer tools backed by the datasets-server HTTP API."""

from __future__ import annotations

from huggingface_mcp import client, runtime
from huggingface_mcp.client import ViewerError, _viewer_get  # noqa: F401
from huggingface_mcp.results import RowsResult, SplitsResult, StatisticsResult
from huggingface_mcp.schema import (
    Offset,
    RepoId,
    RowLength,
    ViewerConfig,
    ViewerSplit,
)


@runtime.hf_errors
def do_list_dataset_splits(repo_id: str) -> SplitsResult:
    """Return the dataset-viewer splits for one dataset repository."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    payload = _viewer_get(handle, "splits", {"dataset": repo_id})
    return SplitsResult(
        **client.splits_details(payload, repo_id),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_dataset_splits(repo_id: RepoId) -> SplitsResult:
    """List dataset-viewer configs and splits for a Hugging Face dataset."""
    return do_list_dataset_splits(repo_id)


@runtime.hf_errors
def do_get_dataset_rows(
    repo_id: str,
    config: str,
    split: str,
    offset: int = 0,
    length: int = 20,
) -> RowsResult:
    """Return one capped page of dataset-viewer rows."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    config = client.validate_viewer_arg(config, name="config")
    split = client.validate_viewer_arg(split, name="split")
    length, offset = client.validate_page(length, offset, handle.settings.max_items)
    length = min(length, 100)
    payload = _viewer_get(
        handle,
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
        **client.rows_details(payload, repo_id, config, split),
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
    return do_get_dataset_rows(repo_id, config, split, offset, length)


@runtime.hf_errors
def do_get_dataset_statistics(
    repo_id: str, config: str, split: str
) -> StatisticsResult:
    """Return dataset-viewer statistics for one config and split."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    config = client.validate_viewer_arg(config, name="config")
    split = client.validate_viewer_arg(split, name="split")
    payload = _viewer_get(
        handle,
        "statistics",
        {"dataset": repo_id, "config": config, "split": split},
    )
    return StatisticsResult(
        **client.statistics_details(payload, repo_id, config, split),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_dataset_statistics(
    repo_id: RepoId, config: ViewerConfig, split: ViewerSplit
) -> StatisticsResult:
    """Fetch dataset-viewer statistics for a config and split."""
    return do_get_dataset_statistics(repo_id, config, split)
