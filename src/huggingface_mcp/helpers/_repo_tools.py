"""Shared search and detail flow for the model, dataset and Space tools."""

from __future__ import annotations

from typing import Any

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle


def search_repos(
    client: ClientHandle,
    kind: str,
    query: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict[str, Any]:
    """Return one page of curated summaries for repositories of ``kind``."""
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    infos = hf_client.search_repos(
        client,
        kind,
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
        "items": [hf_client.repo_summary(kind, info, client.settings) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


def repo_details(
    client: ClientHandle,
    kind: str,
    repo_id: str,
    revision: str | None = None,
) -> dict[str, Any]:
    """Return curated details for one repository of ``kind``."""
    info = hf_client.get_repo_info(
        client,
        kind,
        hf_client.validate_repo_id(repo_id),
        hf_client.validate_revision(revision),
    )
    details = hf_client.repo_details(kind, info, client.settings)
    return {**details, "request_id": runtime.get_correlation_id() or ""}
