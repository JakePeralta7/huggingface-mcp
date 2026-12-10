"""Typed result envelopes returned by the tool helpers.

Returning TypedDicts instead of ``dict[str, Any]`` lets the MCP SDK publish a
real ``outputSchema`` and validate ``structuredContent``. Shared metadata
blocks live at the top; each domain adds its summary, detail and envelope
types below.
"""

from __future__ import annotations

from typing import Any, TypedDict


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


class ModelSummary(TypedDict):
    """Curated summary of a Hub model."""

    id: str
    author: str | None
    sha: str | None
    created_at: str | None
    last_modified: str | None
    downloads: int | None
    likes: int | None
    private: bool | None
    gated: str | bool | None
    tags: list[str]
    pipeline_tag: str | None
    library_name: str | None
    url: str


class ModelDetails(ModelSummary):
    """Model summary plus model-card data and file count."""

    card_data: dict[str, Any]
    files_count: int | None


class ModelSearchResult(PageMeta):
    """One page of model summaries."""

    items: list[ModelSummary]


class ModelDetailsResult(ModelDetails):
    """Model details plus the request correlation ID."""

    request_id: str


class DatasetSummary(TypedDict):
    """Curated summary of a Hub dataset."""

    id: str
    author: str | None
    sha: str | None
    created_at: str | None
    last_modified: str | None
    downloads: int | None
    likes: int | None
    private: bool | None
    gated: str | bool | None
    tags: list[str]
    url: str


class DatasetDetails(DatasetSummary):
    """Dataset summary plus card data and file count."""

    card_data: dict[str, Any]
    files_count: int | None


class DatasetSearchResult(PageMeta):
    """One page of dataset summaries."""

    items: list[DatasetSummary]


class DatasetDetailsResult(DatasetDetails):
    """Dataset details plus the request correlation ID."""

    request_id: str


class SpaceSummary(TypedDict):
    """Curated summary of a Hub Space."""

    id: str
    author: str | None
    sha: str | None
    created_at: str | None
    last_modified: str | None
    downloads: int | None
    likes: int | None
    private: bool | None
    gated: str | bool | None
    tags: list[str]
    sdk: str | None
    url: str


class SpaceDetails(SpaceSummary):
    """Space summary plus card data, file count and runtime state."""

    card_data: dict[str, Any]
    files_count: int | None
    stage: str | None
    hardware: str | None


class SpaceSearchResult(PageMeta):
    """One page of Space summaries."""

    items: list[SpaceSummary]


class SpaceDetailsResult(SpaceDetails):
    """Space details plus the request correlation ID."""

    request_id: str
