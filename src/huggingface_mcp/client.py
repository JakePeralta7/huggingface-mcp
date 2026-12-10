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
    CollectionDetails,
    CollectionItemEntry,
    CollectionSummary,
    CommitEntry,
    DatasetDetails,
    DatasetRow,
    DatasetSummary,
    ModelDetails,
    ModelSummary,
    RefEntry,
    RepoFileEntry,
    SpaceDetails,
    SpaceSummary,
    SplitEntry,
    UserOverview,
    WhoAmIOrg,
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


_REPO_TYPES = ("model", "dataset", "space")
_ACCOUNT_CHARS = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_COLLECTION_SLUG_CHARS = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_repo_type(repo_type: str) -> str:
    """Validate a repository kind: ``model``, ``dataset`` or ``space``."""
    if repo_type not in _REPO_TYPES:
        raise ValueError("repo_type: must be one of 'model', 'dataset', 'space'")
    return repo_type


def validate_path(path: str | None) -> str | None:
    """Validate an in-repository path; ``None`` passes through unchanged."""
    if path is None:
        return None
    if not isinstance(path, str) or not path:
        raise ValueError("path: must not be empty")
    if len(path) > 1024:
        raise ValueError("path: must be at most 1024 characters")
    if "\x00" in path:
        raise ValueError("path: must not contain NUL bytes")
    if "\\" in path:
        raise ValueError("path: must not contain backslashes")
    if path.lower().startswith("hf://"):
        raise ValueError("path: must not start with 'hf://'")
    if path.startswith("/"):
        raise ValueError("path: must be relative (no leading '/')")
    segments = path.split("/")
    if any(segment == "" for segment in segments):
        raise ValueError("path: must not contain empty segments")
    if any(segment in (".", "..") for segment in segments):
        raise ValueError("path: must not contain '.' or '..' segments")
    return path


def validate_account(account: str, name: str = "account") -> str:
    """Validate a Hub username or organization name."""
    if not isinstance(account, str) or not account:
        raise ValueError(f"{name}: must not be empty")
    if len(account) > 128:
        raise ValueError(f"{name}: must be at most 128 characters")
    if not _ACCOUNT_CHARS.match(account) or ".." in account or "--" in account:
        raise ValueError(f"{name}: invalid Hub account name")
    return account


def validate_collection_slug(slug: str) -> str:
    """Validate a collection slug of exactly ``owner/slug``."""
    if not isinstance(slug, str) or not slug:
        raise ValueError("slug: must not be empty")
    if len(slug) > 256:
        raise ValueError("slug: must be at most 256 characters")
    if slug.count("/") != 1:
        raise ValueError("slug: must be in the form 'owner/slug'")
    owner, collection = slug.split("/")
    validate_account(owner, name="slug")
    if (
        not _COLLECTION_SLUG_CHARS.match(collection)
        or collection in (".", "..")
        or ".." in collection
        or collection.startswith((".", "-"))
        or collection.endswith((".", "-"))
    ):
        raise ValueError("slug: invalid collection slug")
    return slug


def validate_max_bytes(max_bytes: int | None, max_file_bytes: int) -> int:
    """Validate a file-read cap and clamp it to ``max_file_bytes``."""
    if max_bytes is None:
        return max_file_bytes
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
        raise ValueError("max_bytes: must be an integer")
    if max_bytes < 1:
        raise ValueError("max_bytes: must be >= 1")
    return min(max_bytes, max_file_bytes)


def validate_viewer_arg(value: str, name: str = "value") -> str:
    """Validate a dataset-viewer ``config``/``split`` query argument."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name}: must not be empty")
    if len(value) > 256:
        raise ValueError(f"{name}: must be at most 256 characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{name}: contains invalid characters")
    return value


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


def canonical_repo_id(
    handle: ClientHandle, repo_id: str, repo_type: str = "model"
) -> str:
    """Resolve an ownerless ``repo_id`` to its canonical ``owner/name`` form.

    Ownerful IDs return unchanged without an API call. When the typed info
    call yields no usable ``id``, the supplied ID is returned unchanged.
    """
    if "/" in repo_id:
        return repo_id
    if repo_type == "dataset":
        info = get_dataset_info(handle, repo_id)
    elif repo_type == "space":
        info = get_space_info(handle, repo_id)
    elif repo_type == "model":
        info = get_model_info(handle, repo_id)
    else:
        return repo_id
    canonical = _field(info, "id")
    if isinstance(canonical, str) and canonical:
        return canonical
    return repo_id


# ---------------------------------------------------------------------------
# Repository, file, user and collection mapping
# ---------------------------------------------------------------------------


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping or an object, defensively."""
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def repo_file_entry(entry: Any) -> RepoFileEntry:
    """Map a ``RepoFile``/``RepoFolder`` tree entry (class-name check)."""
    is_folder = type(entry).__name__ == "RepoFolder"
    raw = {
        "path": _field(entry, "path", "") or "",
        "type": "folder" if is_folder else "file",
        "size": None if is_folder else _field(entry, "size"),
        "lfs": False if is_folder else bool(_field(entry, "lfs")),
    }
    return cast(RepoFileEntry, json_safe(raw))


def commit_entry(info: Any) -> CommitEntry:
    """Map a ``GitCommitInfo`` defensively, truncating long strings."""
    authors = _field(info, "authors") or []
    raw = {
        "commit_id": _field(info, "commit_id"),
        "title": _field(info, "title"),
        "message": _field(info, "message"),
        "authors": [str(author) for author in authors],
        "created_at": _field(info, "created_at"),
    }
    return cast(CommitEntry, json_safe(raw))


def ref_entry(info: Any) -> RefEntry:
    """Map a ``GitRefInfo`` defensively."""
    raw = {
        "name": _field(info, "name"),
        "ref": _field(info, "ref"),
        "target_commit": _field(info, "target_commit"),
    }
    return cast(RefEntry, json_safe(raw))


def repo_refs(info: Any) -> dict[str, Any]:
    """Map ``GitRefs`` branches/tags/pull requests (excluding converts)."""
    return {
        "branches": [ref_entry(ref) for ref in (_field(info, "branches") or [])],
        "tags": [ref_entry(ref) for ref in (_field(info, "tags") or [])],
        "pull_requests": [
            ref_entry(ref) for ref in (_field(info, "pull_requests") or [])
        ],
    }


def _whoami_org(org: Any) -> WhoAmIOrg:
    raw = {
        "name": _field(org, "name"),
        "roleInOrg": _field(org, "roleInOrg"),
        "isEnterprise": _field(org, "isEnterprise"),
    }
    return cast(WhoAmIOrg, json_safe(raw))


def whoami_fields(info: Any) -> dict[str, Any]:
    """Map a ``whoami`` payload, dropping the ``auth`` section entirely."""
    return {
        "name": json_safe(_field(info, "name")),
        "type": json_safe(_field(info, "type")),
        "email": json_safe(_field(info, "email")),
        "orgs": [_whoami_org(org) for org in (_field(info, "orgs") or [])],
    }


def user_overview(info: Any) -> UserOverview:
    """Map a Hub ``User`` overview defensively."""
    org_names: list[str] = []
    for org in _field(info, "orgs") or []:
        name = org if isinstance(org, str) else _field(org, "name")
        if name:
            org_names.append(str(name))
    raw = {
        "username": _field(info, "username"),
        "fullname": _field(info, "fullname"),
        "avatar_url": _field(info, "avatar_url"),
        "details": _field(info, "details"),
        "is_pro": _field(info, "is_pro"),
        "num_models": _field(info, "num_models"),
        "num_datasets": _field(info, "num_datasets"),
        "num_spaces": _field(info, "num_spaces"),
        "num_discussions": _field(info, "num_discussions"),
        "num_papers": _field(info, "num_papers"),
        "num_upvotes": _field(info, "num_upvotes"),
        "num_likes": _field(info, "num_likes"),
        "num_following": _field(info, "num_following"),
        "num_followers": _field(info, "num_followers"),
        "orgs": org_names,
    }
    return cast(UserOverview, json_safe(raw))


def collection_item_entry(item: Any) -> CollectionItemEntry:
    """Map one ``CollectionItem`` defensively."""
    note = _field(item, "note")
    if isinstance(note, Mapping):
        note = note.get("text")
    item_type = _field(item, "item_type")
    if item_type is None:
        item_type = _field(item, "type")
    raw = {
        "item_id": _field(item, "item_id"),
        "item_type": item_type,
        "note": note,
        "position": _field(item, "position"),
    }
    return cast(CollectionItemEntry, json_safe(raw))


def collection_summary(info: Any) -> CollectionSummary:
    """Map a ``Collection`` from a list call (items truncated by the API)."""
    items = _field(info, "items") or []
    raw = {
        "slug": _field(info, "slug", "") or "",
        "title": _field(info, "title"),
        "owner": _field(info, "owner"),
        "items_count": len(items),
    }
    return cast(CollectionSummary, json_safe(raw))


def collection_details(info: Any) -> CollectionDetails:
    """Map a full ``Collection`` defensively."""
    overview = _field(info, "overview")
    if overview is None:
        overview = _field(info, "description")
    last_modified = _field(info, "last_modified")
    if last_modified is None:
        last_modified = _field(info, "last_updated")
    raw = {
        "slug": _field(info, "slug", "") or "",
        "title": _field(info, "title"),
        "owner": _field(info, "owner"),
        "overview": overview,
        "items": [
            collection_item_entry(item) for item in (_field(info, "items") or [])
        ],
        "last_modified": last_modified,
        "upvotes": _field(info, "upvotes"),
    }
    return cast(CollectionDetails, json_safe(raw))


def list_repo_files(
    handle: ClientHandle,
    repo_id: str,
    *,
    path: str | None = None,
    recursive: bool = False,
    revision: str | None = None,
    repo_type: str = "model",
) -> Any:
    """List one tree of ``repo_id`` (no API limit; paginate locally)."""
    return handle.api.list_repo_tree(
        repo_id,
        path_in_repo=path,
        recursive=recursive,
        repo_type=repo_type,
        **_revision_kwargs(revision),
    )


def get_paths_info(
    handle: ClientHandle,
    repo_id: str,
    path: str,
    *,
    revision: str | None = None,
    repo_type: str = "model",
) -> Any:
    """Fetch path info (size/type) for one file inside ``repo_id``."""
    return handle.api.get_paths_info(
        repo_id, [path], repo_type=repo_type, **_revision_kwargs(revision)
    )


def list_repo_commits(
    handle: ClientHandle,
    repo_id: str,
    *,
    revision: str | None = None,
    repo_type: str = "model",
) -> Any:
    """Fetch all commits of ``repo_id`` (paginate locally)."""
    return handle.api.list_repo_commits(
        repo_id, repo_type=repo_type, **_revision_kwargs(revision)
    )


def list_repo_refs(
    handle: ClientHandle,
    repo_id: str,
    *,
    repo_type: str = "model",
    include_pull_requests: bool = False,
) -> Any:
    """Fetch branches/tags (and optionally pull requests) of ``repo_id``."""
    return handle.api.list_repo_refs(
        repo_id, repo_type=repo_type, include_pull_requests=include_pull_requests
    )


def whoami(handle: ClientHandle) -> Any:
    """Fetch the cached ``whoami`` payload for the configured token."""
    return handle.api.whoami(cache=True)


def get_user_overview(handle: ClientHandle, username: str) -> Any:
    """Fetch the public overview for ``username``."""
    return handle.api.get_user_overview(username)


def list_organization_members(handle: ClientHandle, organization: str) -> Any:
    """Fetch all members of ``organization`` (paginate locally)."""
    return handle.api.list_organization_members(organization)


def list_collections(
    handle: ClientHandle,
    *,
    owner: str | None = None,
    item: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> Any:
    """List collections, fetching ``offset + limit + 1`` of them."""
    return _list(
        handle,
        "list_collections",
        owner=owner,
        item=item,
        limit=offset + limit + 1,
    )


def get_collection(handle: ClientHandle, slug: str) -> Any:
    """Fetch one full collection by slug."""
    return handle.api.get_collection(slug)


# ---------------------------------------------------------------------------
# Dataset viewer
# ---------------------------------------------------------------------------


class ViewerError(Exception):
    """A dataset-viewer HTTP failure carrying its status code."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _viewer_get(handle: ClientHandle, path: str, params: dict[str, Any]) -> Any:
    """GET a dataset-viewer endpoint and return its JSON payload."""
    headers: dict[str, str] = {}
    if handle.settings.token:
        headers["Authorization"] = f"Bearer {handle.settings.token}"
    url = f"{handle.settings.datasets_server}/{path}"
    response = handle.http.get(url, params=params, headers=headers, timeout=30.0)
    status_code = getattr(response, "status_code", 200)
    if isinstance(status_code, int) and status_code >= 400:
        message = f"dataset viewer request failed with status {status_code}"
        try:
            payload = response.json()
        except Exception:
            payload = None
        if isinstance(payload, Mapping):
            error = payload.get("error")
            if error:
                message = str(error)
        elif isinstance(payload, str) and payload:
            message = payload
        raise ViewerError(status_code, message)
    return response.json()


viewer_get = _viewer_get


def _split_entry(entry: Any) -> SplitEntry:
    raw = {"config": _field(entry, "config"), "split": _field(entry, "split")}
    return cast(SplitEntry, json_safe(raw))


def splits_details(payload: Any, repo_id: str) -> dict[str, Any]:
    """Map a ``/splits`` payload to curated splits/pending/failed lists."""
    data = payload if isinstance(payload, Mapping) else {}
    return {
        "dataset": repo_id,
        "splits": [_split_entry(entry) for entry in (data.get("splits") or [])],
        "pending": json_safe(list(data.get("pending") or [])),
        "failed": json_safe(list(data.get("failed") or [])),
    }


def rows_details(
    payload: Any, repo_id: str, config: str, split: str
) -> dict[str, Any]:
    """Map a ``/rows`` payload, running every cell through ``json_safe``."""
    data = payload if isinstance(payload, Mapping) else {}
    rows: list[DatasetRow] = []
    for entry in data.get("rows") or []:
        row = _field(entry, "row")
        mapped_row = json_safe(row) if isinstance(row, Mapping) else {}
        rows.append(
            cast(
                DatasetRow,
                {
                    "row_idx": json_safe(_field(entry, "row_idx")),
                    "row": mapped_row if isinstance(mapped_row, dict) else {},
                },
            )
        )
    return {
        "dataset": repo_id,
        "config": config,
        "split": split,
        "features": json_safe(list(data.get("features") or [])),
        "rows": rows,
        "num_rows_total": json_safe(data.get("num_rows_total")),
    }


def statistics_details(
    payload: Any, repo_id: str, config: str, split: str
) -> dict[str, Any]:
    """Map a ``/statistics`` payload to curated viewer statistics."""
    data = payload if isinstance(payload, Mapping) else {}
    return {
        "dataset": repo_id,
        "config": config,
        "split": split,
        "num_examples": json_safe(data.get("num_examples")),
        "partial": json_safe(data.get("partial")),
        "statistics": json_safe(list(data.get("statistics") or [])),
    }
