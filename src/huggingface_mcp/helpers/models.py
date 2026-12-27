"""Model discovery tools: search models and fetch curated model details."""

from __future__ import annotations

from typing import cast

from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.helpers._repo_tools import repo_details, search_repos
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
    return cast(
        ModelSearchResult,
        search_repos(client, "model", query, author, filter, sort, direction, limit, offset),
    )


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
    return cast(ModelDetailsResult, repo_details(client, "model", repo_id, revision))


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_model(repo_id: RepoId, revision: Revision | None = None) -> ModelDetailsResult:
    """Fetch curated details for one Hugging Face model."""
    return do_get_model(runtime.get_client(), repo_id, revision)
