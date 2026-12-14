"""Model discovery tools: search models and fetch curated model details."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.results import ModelDetailsResult, ModelSearchResult
from huggingface_mcp.schema import (
    AuthorFilter,
    Direction,
    Limit,
    ModelSort,
    Offset,
    QueryText,
    RepoId,
    Revision,
    TagFilter,
)


@runtime.hf_errors
def do_search_models(
    client: ClientHandle,
    query: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> ModelSearchResult:
    """Return one page of curated model summaries."""
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    infos = hf_client.search_models(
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
        "items": [hf_client.model_summary(info, client.settings) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def search_models(
    query: QueryText | None = None,
    author: AuthorFilter = None,
    filter: TagFilter = None,
    sort: ModelSort | None = None,
    direction: Direction | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> ModelSearchResult:
    """Search Hugging Face models by text, author, tags and sort order."""
    return do_search_models(
        runtime.get_client(), query, author, filter, sort, direction, limit, offset
    )


@runtime.hf_errors
def do_get_model(
    client: ClientHandle, repo_id: str, revision: str | None = None
) -> ModelDetailsResult:
    """Return curated details for one model."""
    info = hf_client.get_model_info(
        client,
        hf_client.validate_repo_id(repo_id),
        hf_client.validate_revision(revision),
    )
    return ModelDetailsResult(
        **hf_client.model_details(info, client.settings),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_model(repo_id: RepoId, revision: Revision | None = None) -> ModelDetailsResult:
    """Fetch curated details for one Hugging Face model."""
    return do_get_model(runtime.get_client(), repo_id, revision)
