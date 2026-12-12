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


class RepoFileEntry(TypedDict):
    """One entry in a repository tree listing."""

    path: str
    type: str
    size: int | None
    lfs: bool


class RepoFilesResult(PageMeta):
    """One page of repository tree entries."""

    items: list[RepoFileEntry]


class FileContentResult(TypedDict):
    """Capped text content read from one repository file."""

    repo_id: str
    repo_type: str
    revision: str | None
    path: str
    size: int | None
    returned_bytes: int
    truncated: bool
    is_binary: bool
    text: str
    request_id: str


class CommitEntry(TypedDict):
    """Curated summary of one repository commit."""

    commit_id: str | None
    title: str | None
    message: str | None
    authors: list[str]
    created_at: str | None


class RepoCommitsResult(PageMeta):
    """One page of repository commits."""

    items: list[CommitEntry]


class RefEntry(TypedDict):
    """Curated summary of one git ref."""

    name: str | None
    ref: str | None
    target_commit: str | None


class RefsResult(DetailMeta):
    """One page of branches, tags and pull requests of one repository."""

    branches: list[RefEntry]
    tags: list[RefEntry]
    pull_requests: list[RefEntry]
    has_more: bool
    next_offset: int | None


class WhoAmIOrg(TypedDict):
    """Organization membership of the authenticated user."""

    name: str | None
    roleInOrg: str | None
    isEnterprise: bool | None


class WhoAmIResult(TypedDict):
    """Identity of the configured token, never including the token itself."""

    authenticated: bool
    name: str | None
    type: str | None
    email: str | None
    orgs: list[WhoAmIOrg]
    request_id: str


class UserOverview(TypedDict):
    """Public overview of a Hub user or organization member."""

    username: str | None
    fullname: str | None
    avatar_url: str | None
    details: str | None
    is_pro: bool | None
    num_models: int | None
    num_datasets: int | None
    num_spaces: int | None
    num_discussions: int | None
    num_papers: int | None
    num_upvotes: int | None
    num_likes: int | None
    num_following: int | None
    num_followers: int | None
    orgs: list[str]


class UserOverviewResult(UserOverview):
    """User overview plus the request correlation ID."""

    request_id: str


class OrgMembersResult(PageMeta):
    """One page of organization members."""

    items: list[UserOverview]


class CollectionItemEntry(TypedDict):
    """Curated summary of one item inside a collection."""

    item_id: str | None
    item_type: str | None
    note: str | None
    position: int | None


class CollectionSummary(TypedDict):
    """Curated summary of a Hub collection from a list call."""

    slug: str
    title: str | None
    owner: str | None
    items_count: int


class CollectionDetails(TypedDict):
    """Full Hub collection including all of its items."""

    slug: str
    title: str | None
    owner: str | None
    overview: str | None
    items: list[CollectionItemEntry]
    last_modified: str | None
    upvotes: int | None


class CollectionDetailsResult(CollectionDetails):
    """Collection details plus the request correlation ID."""

    request_id: str


class CollectionsResult(PageMeta):
    """One page of collection summaries."""

    items: list[CollectionSummary]


class SplitEntry(TypedDict):
    """One dataset-viewer split."""

    config: str | None
    split: str | None


class SplitsDetails(TypedDict):
    """Dataset-viewer splits, pending conversions and failures."""

    dataset: str
    splits: list[SplitEntry]
    pending: list[Any]
    failed: list[Any]


class SplitsResult(SplitsDetails):
    """Dataset-viewer splits result envelope."""

    request_id: str


class DatasetRow(TypedDict):
    """One dataset-viewer row with JSON-safe cells."""

    row_idx: int | None
    row: dict[str, Any]


class RowsDetails(TypedDict):
    """One page of dataset-viewer rows."""

    dataset: str
    config: str
    split: str
    features: list[Any]
    rows: list[DatasetRow]
    num_rows_total: int | None


class RowsResult(RowsDetails):
    """Dataset-viewer rows result envelope."""

    request_id: str


class StatisticsDetails(TypedDict):
    """Dataset-viewer statistics for one config and split."""

    dataset: str
    config: str
    split: str
    num_examples: int | None
    partial: bool | None
    statistics: list[Any]


class StatisticsResult(StatisticsDetails):
    """Dataset-viewer statistics result envelope."""

    request_id: str
