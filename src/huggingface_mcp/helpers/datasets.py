"""Dataset discovery tools: search datasets and fetch curated details."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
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
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    infos = hf_client.search_datasets(
        client,
        search=query,
        author=author,
        filter=filter,
        sort=sort,
        direction=direction,
        limit=limit,
        offset=offset,
    )
    items, has_more = hf_client.page(infos, limit, offset)
    return {
        "items": [hf_client.dataset_summary(info, client.settings) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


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
    info = hf_client.get_dataset_info(
        client,
        hf_client.validate_repo_id(repo_id),
        hf_client.validate_revision(revision),
    )
    return DatasetDetailsResult(
        **hf_client.dataset_details(info, client.settings),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_dataset(repo_id: RepoId, revision: Revision | None = None) -> DatasetDetailsResult:
    """Fetch curated details for one Hugging Face dataset."""
    return do_get_dataset(runtime.get_client(), repo_id, revision)
