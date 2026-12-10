"""The only place huggingface-mcp talks to the Hugging Face Hub.

``huggingface_hub`` is imported here and nowhere else. The handle bundles the
Hub API, the Hub filesystem and the HTTP session used for the dataset viewer,
together with the validated settings that govern every call.
"""

from __future__ import annotations

import inspect
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import date, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeVar, cast

from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.utils import (
    HFValidationError,
    get_session,
    validate_repo_id as _validate_repo_id,
)

from huggingface_mcp.results import (
    DatasetDetails,
    DatasetSummary,
    ModelDetails,
    ModelSummary,
    SpaceDetails,
    SpaceSummary,
)

if TYPE_CHECKING:
    from huggingface_mcp.server import Settings


@dataclass(frozen=True)
class ClientHandle:
    """Injected Hub clients plus the settings that govern every tool call."""

    api: Any = field(repr=False)
    fs: Any = field(repr=False)
    http: Any = field(repr=False)
    settings: Settings


def create_client(settings: Settings) -> ClientHandle:
    """Build the production Hub clients from validated settings.

    ``token=False`` disables huggingface_hub's implicit pickup of a token saved
    by ``hf auth login``: access is anonymous unless HF_TOKEN is set.
    """
    token = settings.token or False
    return ClientHandle(
        api=HfApi(token=token, endpoint=settings.endpoint),
        fs=HfFileSystem(token=token, endpoint=settings.endpoint),
        http=get_session(),
        settings=settings,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_REVISION_CHARS = re.compile(r"^[A-Za-z0-9._/-]+$")


def validate_repo_id(repo_id: str) -> str:
    """Validate a Hub repository ID, re-raising SDK errors as ``ValueError``."""
    try:
        _validate_repo_id(repo_id)
    except HFValidationError as exc:
        raise ValueError(f"repo_id: {exc}") from exc
    return repo_id


def validate_revision(revision: str | None) -> str | None:
    """Validate an optional git revision (branch, tag or commit hash)."""
    if revision is None:
        return None
    if not revision:
        raise ValueError("revision: must not be empty")
    if len(revision) > 256:
        raise ValueError("revision: must be at most 256 characters")
    if not _REVISION_CHARS.match(revision):
        raise ValueError("revision: contains invalid characters")
    if ".." in revision or revision.startswith("/") or "@" in revision:
        raise ValueError("revision: invalid path-like value")
    return revision


def validate_page(limit: int, offset: int, max_items: int) -> tuple[int, int]:
    """Validate paging arguments and clamp ``limit`` to ``max_items``."""
    for name, value in (("limit", limit), ("offset", offset)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name}: must be an integer")
    if limit < 1:
        raise ValueError("limit: must be >= 1")
    if offset < 0:
        raise ValueError("offset: must be >= 0")
    return min(limit, max_items), offset


# ---------------------------------------------------------------------------
# Pagination and JSON-safe mapping
# ---------------------------------------------------------------------------

_T = TypeVar("_T")

_TAG_LIMIT = 100


def page(items: Iterable[_T], limit: int, offset: int) -> tuple[list[_T], bool]:
    """Take one page out of ``items`` and report whether more remain."""
    end = offset + limit
    window: list[_T] = []
    has_more = False
    for index, item in enumerate(items):
        if index < offset:
            continue
        if index < end:
            window.append(item)
        else:
            has_more = True
            break
    return window, has_more


def json_safe(value: Any, max_string: int = 2000) -> Any:
    """Convert SDK values to JSON-safe primitives, truncating long strings."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return json_safe(value.value, max_string)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, str):
        return value[:max_string]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            key: json_safe(item, max_string) for key, item in asdict(value).items()
        }
    if isinstance(value, Mapping):
        return {
            str(key): json_safe(item, max_string) for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_safe(item, max_string) for item in value]
    return str(value)


def _repo_url(settings: Settings, repo_id: str, kind: str) -> str:
    base = settings.endpoint.rstrip("/")
    if kind == "dataset":
        return f"{base}/datasets/{repo_id}"
    if kind == "space":
        return f"{base}/spaces/{repo_id}"
    return f"{base}/{repo_id}"


def _summary_fields(
    info: Any, settings: Settings, kind: str
) -> dict[str, Any]:
    repo_id = str(getattr(info, "id", ""))
    tags = getattr(info, "tags", None) or []
    return {
        "id": repo_id,
        "author": getattr(info, "author", None),
        "sha": getattr(info, "sha", None),
        "created_at": getattr(info, "created_at", None),
        "last_modified": getattr(info, "last_modified", None),
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "private": getattr(info, "private", None),
        "gated": getattr(info, "gated", None),
        "tags": list(tags)[:_TAG_LIMIT],
        "url": _repo_url(settings, repo_id, kind),
    }


def model_summary(info: Any, settings: Settings) -> ModelSummary:
    """Map a ``ModelInfo`` to the published summary shape."""
    summary = _summary_fields(info, settings, "model") | {
        "pipeline_tag": getattr(info, "pipeline_tag", None),
        "library_name": getattr(info, "library_name", None),
    }
    return cast(ModelSummary, json_safe(summary))


def dataset_summary(info: Any, settings: Settings) -> DatasetSummary:
    """Map a ``DatasetInfo`` to the published summary shape."""
    return cast(
        DatasetSummary, json_safe(_summary_fields(info, settings, "dataset"))
    )


def space_summary(info: Any, settings: Settings) -> SpaceSummary:
    """Map a ``SpaceInfo`` to the published summary shape."""
    summary = _summary_fields(info, settings, "space") | {
        "sdk": getattr(info, "sdk", None),
    }
    return cast(SpaceSummary, json_safe(summary))


def _card_data(info: Any) -> dict[str, Any]:
    card = getattr(info, "card_data", None)
    if card is None:
        return {}
    raw = card.to_dict() if hasattr(card, "to_dict") else card
    mapped = json_safe(raw)
    return mapped if isinstance(mapped, dict) else {}


def _files_count(info: Any) -> int | None:
    siblings = getattr(info, "siblings", None)
    return len(siblings) if siblings is not None else None


def model_details(info: Any, settings: Settings) -> ModelDetails:
    """Map a ``ModelInfo`` to the published detail shape."""
    details = model_summary(info, settings) | {
        "card_data": _card_data(info),
        "files_count": _files_count(info),
    }
    return cast(ModelDetails, json_safe(details))


def dataset_details(info: Any, settings: Settings) -> DatasetDetails:
    """Map a ``DatasetInfo`` to the published detail shape."""
    details = dataset_summary(info, settings) | {
        "card_data": _card_data(info),
        "files_count": _files_count(info),
    }
    return cast(DatasetDetails, json_safe(details))


def space_details(info: Any, settings: Settings) -> SpaceDetails:
    """Map a ``SpaceInfo`` to the published detail shape, including runtime."""
    runtime = getattr(info, "runtime", None)
    details = space_summary(info, settings) | {
        "card_data": _card_data(info),
        "files_count": _files_count(info),
        "stage": getattr(runtime, "stage", None) if runtime is not None else None,
        "hardware": (
            getattr(runtime, "hardware", None) if runtime is not None else None
        ),
    }
    return cast(SpaceDetails, json_safe(details))


# ---------------------------------------------------------------------------
# Hub API calls
# ---------------------------------------------------------------------------


def _list(
    handle: ClientHandle,
    method_name: str,
    *,
    direction: str | None = None,
    limit: int,
    **filters: Any,
) -> Any:
    method = getattr(handle.api, method_name)
    kwargs = {key: value for key, value in filters.items() if value is not None}
    # huggingface_hub 2.6 list methods take `sort` but no `direction`; forward
    # the mapped direction only when the installed SDK actually accepts it.
    if direction is not None and "direction" in inspect.signature(method).parameters:
        kwargs["direction"] = 1 if direction == "asc" else -1
    return method(limit=limit, **kwargs)


def search_models(
    handle: ClientHandle,
    *,
    search: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> Any:
    """List models matching the non-None filters, fetching one extra item."""
    return _list(
        handle,
        "list_models",
        search=search,
        author=author,
        filter=filter,
        sort=sort,
        direction=direction,
        limit=offset + limit + 1,
    )


def search_datasets(
    handle: ClientHandle,
    *,
    search: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> Any:
    """List datasets matching the non-None filters, fetching one extra item."""
    return _list(
        handle,
        "list_datasets",
        search=search,
        author=author,
        filter=filter,
        sort=sort,
        direction=direction,
        limit=offset + limit + 1,
    )


def search_spaces(
    handle: ClientHandle,
    *,
    search: str | None = None,
    author: str | None = None,
    filter: list[str] | None = None,
    sort: str | None = None,
    direction: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> Any:
    """List Spaces matching the non-None filters, fetching one extra item."""
    return _list(
        handle,
        "list_spaces",
        search=search,
        author=author,
        filter=filter,
        sort=sort,
        direction=direction,
        limit=offset + limit + 1,
    )


def _revision_kwargs(revision: str | None) -> dict[str, str]:
    return {} if revision is None else {"revision": revision}


def get_model_info(
    handle: ClientHandle, repo_id: str, revision: str | None = None
) -> Any:
    """Fetch raw model info for ``repo_id`` at ``revision``."""
    return handle.api.model_info(repo_id, **_revision_kwargs(revision))


def get_dataset_info(
    handle: ClientHandle, repo_id: str, revision: str | None = None
) -> Any:
    """Fetch raw dataset info for ``repo_id`` at ``revision``."""
    return handle.api.dataset_info(repo_id, **_revision_kwargs(revision))


def get_space_info(
    handle: ClientHandle, repo_id: str, revision: str | None = None
) -> Any:
    """Fetch raw Space info for ``repo_id`` at ``revision``."""
    return handle.api.space_info(repo_id, **_revision_kwargs(revision))
