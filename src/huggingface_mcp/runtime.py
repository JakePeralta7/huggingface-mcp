"""Shared runtime state for huggingface-mcp.

This module is the leaf dependency for tool helpers: it owns the single MCP
server instance, the injected Hugging Face client handle, the per-call
correlation ID, and error mapping. It never imports ``huggingface_hub``;
failures are classified by exception class name and HTTP status so the runtime
stays driver-agnostic.
"""

from __future__ import annotations

import inspect
import logging
import re
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from huggingface_mcp._version import __version__

if TYPE_CHECKING:
    from huggingface_mcp.client import ClientHandle

_NAME = "huggingface-mcp"

logger = logging.getLogger(__name__)

mcp = MCPServer(
    _NAME,
    title="Hugging Face Hub",
    description=(
        "Read-only Hugging Face Hub access over MCP: search and inspect "
        "models, datasets, Spaces, repositories, files, users, collections "
        "and dataset-viewer rows."
    ),
    instructions=(
        "Hugging Face Hub MCP, read-only. There is no global repository "
        "setting: every repository-scoped tool takes `repo_id` per call (plus "
        "`repo_type` where the same call can address a model, dataset or "
        "Space). Start with a search tool, then fetch details or files for "
        "the repository you picked. List and viewer results are capped by "
        "HF_MAX_ITEMS and file reads by HF_MAX_FILE_BYTES; use limit/offset "
        "to page through results. All tools are read-only and never modify "
        "the Hub."
    ),
    version=__version__,
)

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=True,
)

correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

_client: ClientHandle | None = None

_SENSITIVE_KEY = re.compile(
    r"(token|secret|password|passwd|credential|authorization|content)",
    re.IGNORECASE,
)
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{4,}")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^/\s:@]+):([^@\s/]+)@")
_SECRET_VALUE = re.compile(
    r"(?i)\b(token|secret|password|passwd|credential|authorization)"
    r"\s*[:=]\s*([^\s,;]+)"
)
_QUOTED = re.compile(r"'([^'\\]|\\.)*'|\"([^\"\\]|\\.)*\"")

# Error classification is duck-typed: huggingface_hub is only imported by
# client.py, so the runtime recognizes failures by class name and HTTP status.
_CODE_BY_CLASS: dict[str, str] = {
    "GatedRepoError": "GATED",
    "RepositoryNotFoundError": "NOT_FOUND",
    "FileNotFoundError": "NOT_FOUND",
    "EntryNotFoundError": "NOT_FOUND",
    "RevisionNotFoundError": "NOT_FOUND",
    "RemoteEntryNotFoundError": "NOT_FOUND",
    "DisabledRepoError": "FORBIDDEN",
    "LocalTokenNotFoundError": "UNAUTHORIZED",
    "OfflineModeIsEnabled": "HUB_ERROR",
    "EgressLimitError": "RATE_LIMITED",
}
_CODE_BY_STATUS: dict[int, str] = {
    400: "INVALID_INPUT",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    429: "RATE_LIMITED",
}


class HuggingfaceMcpError(ToolError):
    """An anticipated tool failure with a machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def set_client(client: ClientHandle | None) -> None:
    """Inject the client handle. Production wiring does this in ``main()``."""
    global _client
    _client = client


def get_client() -> ClientHandle:
    """Return the injected client handle, failing closed if none was wired."""
    if _client is None:
        raise HuggingfaceMcpError(
            "CONFIG_ERROR", "Hugging Face client is not configured"
        )
    return _client


def new_correlation_id() -> str:
    """Generate a short ID used in logs and result envelopes."""
    return uuid.uuid4().hex[:12]


def get_correlation_id() -> str | None:
    """Return the correlation ID for the current tool call, if any."""
    return correlation_id.get()


def _safe_args(
    fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Build a log-safe argument summary; tokens and payloads never appear."""
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
    except TypeError:
        bound = dict(enumerate(args)) | kwargs

    safe: dict[str, Any] = {}
    for key, value in bound.items():
        if key == "client":
            continue
        if _SENSITIVE_KEY.search(str(key)):
            safe[str(key)] = "[REDACTED]"
        else:
            safe[str(key)] = str(value)[:200]
    return safe


def _http_status(exc: BaseException) -> int | None:
    """Return the HTTP status carried by an exception, if any."""
    for source in (getattr(exc, "response", None), exc):
        status = getattr(source, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            return status
    return None


def _error_code(exc: BaseException) -> str:
    """Map an exception to a stable code without importing the Hub SDK."""
    for cls in type(exc).__mro__:
        code = _CODE_BY_CLASS.get(cls.__name__)
        if code is not None:
            return code
    status = _http_status(exc)
    if status is not None:
        return _CODE_BY_STATUS.get(status, "HUB_ERROR")
    if isinstance(exc, ValueError):
        return "INVALID_INPUT"
    return "HUB_ERROR"


def _redact_quoted(match: re.Match[str]) -> str:
    """Keep short quoted identifiers, redact long quoted literals."""
    token = match.group(0)
    return token if len(token) <= 40 else "[REDACTED]"


def _safe_message(exc: BaseException) -> str:
    """Redact credentials and long literals from an SDK or HTTP message."""
    text = str(exc).strip() or exc.__class__.__name__
    text = _HF_TOKEN.sub("[REDACTED]", text)
    text = _BEARER.sub("Bearer [REDACTED]", text)
    text = _URL_USERINFO.sub(r"\1:[REDACTED]@", text)
    text = _SECRET_VALUE.sub(r"\1=[REDACTED]", text)
    text = _QUOTED.sub(_redact_quoted, text)
    return text[:300]


def hf_errors(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Map tool failures to coded ``ToolError``s and tag logs with a call ID."""

    @wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cid = new_correlation_id()
        token = correlation_id.set(cid)
        logger.debug(
            "tool_call_start",
            extra={
                "correlation_id": cid,
                "tool": fn.__name__,
                "safe_args": _safe_args(fn, args, kwargs),
            },
        )
        try:
            result = fn(*args, **kwargs)
        except (HuggingfaceMcpError, ToolError):
            logger.error(
                "tool_call_error", extra={"correlation_id": cid, "tool": fn.__name__}
            )
            raise
        except Exception as exc:
            code = _error_code(exc)
            message = _safe_message(exc)
            logger.error(
                "tool_call_error",
                extra={
                    "correlation_id": cid,
                    "tool": fn.__name__,
                    "error": f"{code}: {message}",
                },
            )
            raise HuggingfaceMcpError(code, message) from exc
        else:
            logger.debug(
                "tool_call_end",
                extra={"correlation_id": cid, "tool": fn.__name__, "success": True},
            )
            return result
        finally:
            correlation_id.reset(token)

    return wrapper
