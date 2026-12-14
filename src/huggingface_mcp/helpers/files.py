"""File tools: read capped text content from a repository file."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.results import FileContentResult
from huggingface_mcp.schema import FilePath, MaxBytes, RepoId, RepoType, Revision

_PREFIX_BY_TYPE = {"model": "", "dataset": "datasets/", "space": "spaces/"}


@runtime.hf_errors
def do_read_repo_file(
    client: ClientHandle,
    repo_id: str,
    path: str,
    repo_type: str = "model",
    revision: str | None = None,
    max_bytes: int | None = None,
) -> FileContentResult:
    """Read at most the configured cap of bytes from one repository file."""
    repo_id = hf_client.validate_repo_id(repo_id)
    repo_type = hf_client.validate_repo_type(repo_type)
    revision = hf_client.validate_revision(revision)
    validated_path = hf_client.validate_path(path)
    if validated_path is None:
        raise ValueError("path: must not be empty")
    cap = hf_client.validate_max_bytes(max_bytes, client.settings.max_file_bytes)
    infos = hf_client.get_paths_info(
        client, repo_id, validated_path, revision=revision, repo_type=repo_type
    )
    if isinstance(infos, (list, tuple)):
        info = infos[0] if infos else None
    else:
        info = infos
    size_value = getattr(info, "size", None) if info is not None else None
    size = size_value if isinstance(size_value, int) and not isinstance(size_value, bool) else None
    fs_repo_id = hf_client.canonical_repo_id(client, repo_id, repo_type)
    uri = f"hf://{_PREFIX_BY_TYPE[repo_type]}{fs_repo_id}/{validated_path}"
    open_kwargs = {"revision": revision} if revision is not None else {}
    with client.fs.open(uri, "rb", **open_kwargs) as stream:
        raw = stream.read(cap + 1)
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    truncated = len(raw) > cap
    trimmed = raw[:cap]
    is_binary = b"\x00" in trimmed
    if size is None and not truncated:
        size = len(raw)
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "revision": revision,
        "path": validated_path,
        "size": size,
        "returned_bytes": len(trimmed),
        "truncated": truncated,
        "is_binary": is_binary,
        "text": "" if is_binary else trimmed.decode("utf-8", errors="replace"),
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def read_repo_file(
    repo_id: RepoId,
    path: FilePath,
    repo_type: RepoType = "model",
    revision: Revision | None = None,
    max_bytes: MaxBytes = None,
) -> FileContentResult:
    """Read capped text content from a file in a Hugging Face repository."""
    return do_read_repo_file(runtime.get_client(), repo_id, path, repo_type, revision, max_bytes)
