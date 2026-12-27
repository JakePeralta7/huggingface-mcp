"""Space discovery tools: search Spaces and fetch curated details."""

from __future__ import annotations

from typing import cast

from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.helpers._repo_tools import repo_details, search_repos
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
    return cast(
        SpaceSearchResult,
        search_repos(client, "space", query, author, filter, sort, direction, limit, offset),
    )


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
    return cast(SpaceDetailsResult, repo_details(client, "space", repo_id, revision))


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_space(repo_id: RepoId, revision: Revision | None = None) -> SpaceDetailsResult:
    """Fetch curated details for one Hugging Face Space."""
    return do_get_space(runtime.get_client(), repo_id, revision)
