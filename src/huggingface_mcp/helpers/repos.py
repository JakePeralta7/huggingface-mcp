"""Repository tools: tree listing, commits and refs."""

from __future__ import annotations

from huggingface_mcp import client, runtime
from huggingface_mcp.results import (
    RefsResult,
    RepoCommitsResult,
    RepoFilesResult,
)
from huggingface_mcp.schema import (
    IncludePullRequests,
    Limit,
    Offset,
    Recursive,
    RepoId,
    RepoPath,
    RepoType,
    Revision,
)


@runtime.hf_errors
def do_list_repo_files(
    repo_id: str,
    repo_type: str = "model",
    revision: str | None = None,
    path: str | None = None,
    recursive: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> RepoFilesResult:
    """Return one page of curated repository tree entries."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    repo_type = client.validate_repo_type(repo_type)
    revision = client.validate_revision(revision)
    path = client.validate_path(path)
    limit, offset = client.validate_page(limit, offset, handle.settings.max_items)
    entries = client.list_repo_files(
        handle,
        repo_id,
        path=path,
        recursive=recursive,
        revision=revision,
        repo_type=repo_type,
    )
    items, has_more = client.page(entries, limit, offset)
    return {
        "items": [client.repo_file_entry(entry) for entry in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_repo_files(
    repo_id: RepoId,
    repo_type: RepoType = "model",
    revision: Revision | None = None,
    path: RepoPath | None = None,
    recursive: Recursive = False,
    limit: Limit = 20,
    offset: Offset = 0,
) -> RepoFilesResult:
    """List files and folders in a Hugging Face repository tree."""
    return do_list_repo_files(
        repo_id, repo_type, revision, path, recursive, limit, offset
    )


@runtime.hf_errors
def do_list_repo_commits(
    repo_id: str,
    repo_type: str = "model",
    revision: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> RepoCommitsResult:
    """Return one page of curated repository commits."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    repo_type = client.validate_repo_type(repo_type)
    revision = client.validate_revision(revision)
    limit, offset = client.validate_page(limit, offset, handle.settings.max_items)
    commits = client.list_repo_commits(
        handle, repo_id, revision=revision, repo_type=repo_type
    )
    items, has_more = client.page(commits, limit, offset)
    return {
        "items": [client.commit_entry(info) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_repo_commits(
    repo_id: RepoId,
    repo_type: RepoType = "model",
    revision: Revision | None = None,
    limit: Limit = 20,
    offset: Offset = 0,
) -> RepoCommitsResult:
    """List commits of a Hugging Face repository, newest first."""
    return do_list_repo_commits(repo_id, repo_type, revision, limit, offset)


@runtime.hf_errors
def do_list_repo_refs(
    repo_id: str,
    repo_type: str = "model",
    include_pull_requests: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> RefsResult:
    """Return one page of branches, tags and pull requests of a repository."""
    handle = runtime.get_client()
    repo_id = client.validate_repo_id(repo_id)
    repo_type = client.validate_repo_type(repo_type)
    limit, offset = client.validate_page(limit, offset, handle.settings.max_items)
    refs = client.list_repo_refs(
        handle,
        repo_id,
        repo_type=repo_type,
        include_pull_requests=include_pull_requests,
    )
    mapped = client.repo_refs(refs)
    end = offset + limit
    has_more = any(len(mapped[key]) > end for key in mapped)
    return RefsResult(
        branches=mapped["branches"][offset:end],
        tags=mapped["tags"][offset:end],
        pull_requests=mapped["pull_requests"][offset:end],
        has_more=has_more,
        next_offset=end if has_more else None,
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_repo_refs(
    repo_id: RepoId,
    repo_type: RepoType = "model",
    include_pull_requests: IncludePullRequests = False,
    limit: Limit = 20,
    offset: Offset = 0,
) -> RefsResult:
    """List branches, tags and pull requests of a Hugging Face repository."""
    return do_list_repo_refs(repo_id, repo_type, include_pull_requests, limit, offset)
