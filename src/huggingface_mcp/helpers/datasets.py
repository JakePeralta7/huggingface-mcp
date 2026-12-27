"""Dataset discovery tools: search datasets and fetch curated details."""

from __future__ import annotations

from typing import cast

from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.helpers._repo_tools import repo_details, search_repos
from huggingface_mcp.results import DatasetDetailsResult, DatasetSearchResult
from huggingface_mcp.schema import (
    AuthorFilter,
    DatasetSort,
    Direction,
    Limit,
    Offset,
    QueryText,
    RepoId,
    Revision,
    TagFilter,
)


@runtime.hf_errors
def do_search_datasets(
    client: ClientHandle,
    query: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> DatasetSearchResult:
    """Return one page of curated dataset summaries."""
    return cast(
        DatasetSearchResult,
        search_repos(client, "dataset", query, author, filter, sort, direction, limit, offset),
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def search_datasets(
    query: QueryText | None = None,
    author: AuthorFilter = None,
    filter: TagFilter = None,
    sort: DatasetSort | None = None,
    direction: Direction | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> DatasetSearchResult:
    """Search Hugging Face datasets by text, author, tags and sort order."""
    return do_search_datasets(
        runtime.get_client(), query, author, filter, sort, direction, limit, offset
    )


@runtime.hf_errors
def do_get_dataset(
    client: ClientHandle, repo_id: str, revision: str | None = None
) -> DatasetDetailsResult:
    """Return curated details for one dataset."""
    return cast(DatasetDetailsResult, repo_details(client, "dataset", repo_id, revision))


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_dataset(repo_id: RepoId, revision: Revision | None = None) -> DatasetDetailsResult:
    """Fetch curated details for one Hugging Face dataset."""
    return do_get_dataset(runtime.get_client(), repo_id, revision)
