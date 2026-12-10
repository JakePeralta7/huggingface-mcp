"""Model discovery tools: search models and fetch curated model details."""

from __future__ import annotations

from huggingface_mcp import client, runtime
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
    query: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> ModelSearchResult:
    """Return one page of curated model summaries."""
    handle = runtime.get_client()
    limit, offset = client.validate_page(limit, offset, handle.settings.max_items)
    infos = client.search_models(
        handle,
        search=query,
        author=author,
        filter=filter,
        sort=sort,
        direction=direction,
        limit=limit,
        offset=offset,
    )
    items, has_more = client.page(infos, limit, offset)
    return {
        "items": [client.model_summary(info, handle.settings) for info in items],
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
    return do_search_models(query, author, filter, sort, direction, limit, offset)


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
@runtime.hf_errors
def get_model(
    repo_id: RepoId, revision: Revision | None = None
) -> ModelDetailsResult:
    """Fetch curated details for one Hugging Face model."""
    handle = runtime.get_client()
    info = client.get_model_info(
        handle,
        client.validate_repo_id(repo_id),
        client.validate_revision(revision),
    )
    return ModelDetailsResult(
        **client.model_details(info, handle.settings),
        request_id=runtime.get_correlation_id() or "",
    )
