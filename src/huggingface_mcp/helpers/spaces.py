"""Space discovery tools: search Spaces and fetch curated details."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.results import SpaceDetailsResult, SpaceSearchResult
from huggingface_mcp.schema import (
    AuthorFilter,
    Direction,
    Limit,
    Offset,
    QueryText,
    RepoId,
    Revision,
    SpaceSort,
    TagFilter,
)


@runtime.hf_errors
def do_search_spaces(
    client: ClientHandle,
    query: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> SpaceSearchResult:
    """Return one page of curated Space summaries."""
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    infos = hf_client.search_spaces(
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
        "items": [hf_client.space_summary(info, client.settings) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def search_spaces(
    query: QueryText | None = None,
    author: AuthorFilter = None,
    filter: TagFilter = None,
    sort: SpaceSort | None = None,
    direction: Direction | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> SpaceSearchResult:
    """Search Hugging Face Spaces by text, author, tags and sort order."""
    return do_search_spaces(
        runtime.get_client(), query, author, filter, sort, direction, limit, offset
    )


@runtime.hf_errors
def do_get_space(
    client: ClientHandle, repo_id: str, revision: str | None = None
) -> SpaceDetailsResult:
    """Return curated details for one Space."""
    info = hf_client.get_space_info(
        client,
        hf_client.validate_repo_id(repo_id),
        hf_client.validate_revision(revision),
    )
    return SpaceDetailsResult(
        **hf_client.space_details(info, client.settings),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_space(repo_id: RepoId, revision: Revision | None = None) -> SpaceDetailsResult:
    """Fetch curated details for one Hugging Face Space."""
    return do_get_space(runtime.get_client(), repo_id, revision)
