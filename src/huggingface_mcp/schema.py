"""Shared argument schemas for tool registrations.

The aliases keep descriptions and constraints in one place so the MCP input
schema and the helper signatures cannot drift apart. They describe the shape
of an argument; deeper validation (Hub rules, caps) happens in ``client.py``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

RepoId = Annotated[
    str,
    Field(
        description=(
            "Repository ID as `owner/name` (for example "
            "`openai-community/gpt2`), at most 96 characters."
        ),
        min_length=1,
        max_length=96,
    ),
]

RepoType = Annotated[
    Literal["model", "dataset", "space"],
    Field(description="Repository kind: model (default), dataset or space."),
]

Revision = Annotated[
    str,
    Field(
        description=(
            "Git revision: branch, tag or commit hash. Defaults to the "
            "repository's main revision."
        ),
        min_length=1,
        max_length=256,
    ),
]

FilePath = Annotated[
    str,
    Field(
        description=(
            "Path of a file inside the repository, relative to its root and "
            "without a leading slash (for example `config.json`)."
        ),
        min_length=1,
        max_length=1024,
    ),
]

Limit = Annotated[
    int,
    Field(
        description=(
            "Maximum items to return. Values above HF_MAX_ITEMS are clamped "
            "to that cap."
        ),
        ge=1,
    ),
]

Offset = Annotated[
    int,
    Field(description="Number of items to skip for pagination.", ge=0),
]

MaxBytes = Annotated[
    int | None,
    Field(
        description=(
            "Maximum bytes to read from a file. Defaults to HF_MAX_FILE_BYTES "
            "and cannot exceed it."
        ),
        ge=1,
    ),
]

QueryText = Annotated[
    str,
    Field(description="Free-text search query.", min_length=1, max_length=256),
]

AuthorFilter = Annotated[
    str | None,
    Field(
        description="Restrict results to this Hub user or organization.",
        min_length=1,
        max_length=128,
    ),
]

TagFilter = Annotated[
    list[str] | None,
    Field(
        description=(
            "Restrict results to repositories carrying every listed tag "
            "(for example `['text-generation', 'pytorch']`)."
        ),
    ),
]

Direction = Annotated[
    Literal["asc", "desc"],
    Field(description="Sort direction: asc or desc."),
]

ModelSort = Annotated[
    Literal["created_at", "downloads", "last_modified", "likes", "trending_score"],
    Field(description="Sort order for model results."),
]

DatasetSort = Annotated[
    Literal["created_at", "downloads", "last_modified", "likes", "trending_score"],
    Field(description="Sort order for dataset results."),
]

SpaceSort = Annotated[
    Literal["created_at", "last_modified", "likes", "trending_score"],
    Field(description="Sort order for Space results."),
]

RepoPath = Annotated[
    str,
    Field(
        description=(
            "Optional path inside the repository to list, relative to its "
            "root and without a leading slash (defaults to the root)."
        ),
        min_length=1,
        max_length=1024,
    ),
]

Recursive = Annotated[
    bool,
    Field(description="List files recursively in all subfolders."),
]

IncludePullRequests = Annotated[
    bool,
    Field(description="Include pull request refs alongside branches and tags."),
]

Username = Annotated[
    str,
    Field(
        description="Hub username.",
        min_length=1,
        max_length=128,
    ),
]

Organization = Annotated[
    str,
    Field(
        description="Hub organization name.",
        min_length=1,
        max_length=128,
    ),
]

OwnerFilter = Annotated[
    str | None,
    Field(
        description="Restrict results to collections owned by this user or organization.",
        min_length=1,
        max_length=128,
    ),
]

CollectionSlug = Annotated[
    str,
    Field(
        description="Collection slug as `owner/slug`.",
        min_length=3,
        max_length=256,
    ),
]

CollectionItemFilter = Annotated[
    str | None,
    Field(
        description=(
            "Restrict results to collections containing this item (for "
            "example `model:owner/repo`)."
        ),
        min_length=1,
        max_length=512,
    ),
]

ViewerConfig = Annotated[
    str,
    Field(
        description="Dataset viewer configuration name.",
        min_length=1,
        max_length=256,
    ),
]

ViewerSplit = Annotated[
    str,
    Field(
        description="Dataset viewer split name.",
        min_length=1,
        max_length=256,
    ),
]

RowLength = Annotated[
    int,
    Field(
        description="Maximum rows to return. Clamped to 100 and to HF_MAX_ITEMS.",
        ge=1,
    ),
]
