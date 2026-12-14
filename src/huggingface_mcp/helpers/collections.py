"""Collection tools: list collections and fetch one full collection."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.results import CollectionDetailsResult, CollectionsResult
from huggingface_mcp.schema import (
    CollectionItemFilter,
    CollectionSlug,
    Limit,
    Offset,
    OwnerFilter,
)


@runtime.hf_errors
def do_list_collections(
    client: ClientHandle,
    owner: str | None = None,
    item: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> CollectionsResult:
    """Return one page of curated collection summaries."""
    if owner is not None:
        owner = hf_client.validate_account(owner, name="owner")
    if item is not None:
        if not isinstance(item, str) or not item or len(item) > 512 or "\x00" in item:
            raise ValueError("item: invalid collection item filter")
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    collections = hf_client.list_collections(
        client, owner=owner, item=item, limit=limit, offset=offset
    )
    items, has_more = hf_client.page(collections, limit, offset)
    return {
        "items": [hf_client.collection_summary(info) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_collections(
    owner: OwnerFilter = None,
    item: CollectionItemFilter = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> CollectionsResult:
    """List Hugging Face collections, optionally filtered by owner or item."""
    return do_list_collections(runtime.get_client(), owner, item, limit, offset)


@runtime.hf_errors
def do_get_collection(client: ClientHandle, slug: str) -> CollectionDetailsResult:
    """Return one full collection including all of its items."""
    info = hf_client.get_collection(client, hf_client.validate_collection_slug(slug))
    return CollectionDetailsResult(
        **hf_client.collection_details(info),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_collection(slug: CollectionSlug) -> CollectionDetailsResult:
    """Fetch one Hugging Face collection by its `owner/slug` slug."""
    return do_get_collection(runtime.get_client(), slug)
