"""Typed result envelopes returned by the tool helpers.

Returning TypedDicts instead of ``dict[str, Any]`` lets the MCP SDK publish a
real ``outputSchema`` and validate ``structuredContent``. This module starts
with the metadata blocks every envelope shares; later tasks add one concrete
envelope per tool on top of them.
"""

from __future__ import annotations

from typing import TypedDict


class PageMeta(TypedDict):
    """Pagination and request metadata shared by list envelopes.

    A concrete list envelope extends this with ``items: list[<Item>]``.
    """

    returned_count: int
    has_more: bool
    next_offset: int | None
    request_id: str


class DetailMeta(TypedDict):
    """Request metadata shared by single-object envelopes."""

    request_id: str
