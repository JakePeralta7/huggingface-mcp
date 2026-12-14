"""Repository tools: tree listing, commits and refs."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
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
    client: ClientHandle,
    repo_id: str,
    repo_type: str = "model",
    revision: str | None = None,
    path: str | None = None,
    recursive: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> RepoFilesResult:
    """Return one page of curated repository tree entries."""
    repo_id = hf_client.validate_repo_id(repo_id)
    repo_type = hf_client.validate_repo_type(repo_type)
    revision = hf_client.validate_revision(revision)
    path = hf_client.validate_path(path)
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    entries = hf_client.list_repo_files(
        client,
        repo_id,
        path=path,
        recursive=recursive,
        revision=revision,
        repo_type=repo_type,
    )
    items, has_more = hf_client.page(entries, limit, offset)
    return {
        "items": [hf_client.repo_file_entry(entry) for entry in items],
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
        runtime.get_client(), repo_id, repo_type, revision, path, recursive, limit, offset
    )


@runtime.hf_errors
def do_list_repo_commits(
    client: ClientHandle,
    repo_id: str,
    repo_type: str = "model",
    revision: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> RepoCommitsResult:
    """Return one page of curated repository commits."""
    repo_id = hf_client.validate_repo_id(repo_id)
    repo_type = hf_client.validate_repo_type(repo_type)
    revision = hf_client.validate_revision(revision)
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    commits = hf_client.list_repo_commits(client, repo_id, revision=revision, repo_type=repo_type)
    items, has_more = hf_client.page(commits, limit, offset)
    return {
        "items": [hf_client.commit_entry(info) for info in items],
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
    return do_list_repo_commits(runtime.get_client(), repo_id, repo_type, revision, limit, offset)


@runtime.hf_errors
def do_list_repo_refs(
    client: ClientHandle,
    repo_id: str,
    repo_type: str = "model",
    include_pull_requests: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> RefsResult:
    """Return one page of branches, tags and pull requests of a repository."""
    repo_id = hf_client.validate_repo_id(repo_id)
    repo_type = hf_client.validate_repo_type(repo_type)
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    refs = hf_client.list_repo_refs(
        client,
        repo_id,
        repo_type=repo_type,
        include_pull_requests=include_pull_requests,
    )
    mapped = hf_client.repo_refs(refs)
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
    return do_list_repo_refs(
        runtime.get_client(), repo_id, repo_type, include_pull_requests, limit, offset
    )
