from __future__ import annotations

import logging

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from huggingface_mcp import runtime
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import make_handle


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeHttpError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response = FakeResponse(status_code)


class GatedRepoError(Exception):
    """Local stand-in for the Hub SDK's gated-repository error."""

    def __init__(self) -> None:
        super().__init__("You need to accept the license to access this repository")
        self.response = FakeResponse(403)


def raised_code(exc: BaseException) -> str:
    """Run ``exc`` through the decorator and return the mapped code."""

    @runtime.hf_errors
    def fails() -> None:
        raise exc

    with pytest.raises(HuggingfaceMcpError) as caught:
        fails()
    return caught.value.code


def test_error_carries_code_and_is_a_tool_error() -> None:
    error = HuggingfaceMcpError("HUB_ERROR", "cannot reach the Hub")
    assert isinstance(error, ToolError)
    assert error.code == "HUB_ERROR"
    assert error.message == "cannot reach the Hub"
    assert str(error) == "HUB_ERROR: cannot reach the Hub"


def test_value_error_maps_to_invalid_input() -> None:
    @runtime.hf_errors
    def fails() -> None:
        raise ValueError("bad repo_id")

    with pytest.raises(HuggingfaceMcpError) as caught:
        fails()
    assert caught.value.code == "INVALID_INPUT"
    assert "bad repo_id" in str(caught.value)


def test_gated_repo_error_maps_to_gated() -> None:
    # The class name wins over the 403 the response would otherwise map to.
    assert raised_code(GatedRepoError()) == "GATED"


def test_http_429_maps_to_rate_limited() -> None:
    assert raised_code(FakeHttpError(429)) == "RATE_LIMITED"


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "INVALID_INPUT"),
        (401, "UNAUTHORIZED"),
        (403, "FORBIDDEN"),
        (404, "NOT_FOUND"),
        (429, "RATE_LIMITED"),
        (418, "HUB_ERROR"),
        (500, "HUB_ERROR"),
    ],
)
def test_http_status_mapping(status: int, code: str) -> None:
    assert raised_code(FakeHttpError(status)) == code


@pytest.mark.parametrize(
    ("class_name", "code"),
    [
        ("GatedRepoError", "GATED"),
        ("RepositoryNotFoundError", "NOT_FOUND"),
        ("FileNotFoundError", "NOT_FOUND"),
        ("EntryNotFoundError", "NOT_FOUND"),
        ("RevisionNotFoundError", "NOT_FOUND"),
        ("RemoteEntryNotFoundError", "NOT_FOUND"),
        ("DisabledRepoError", "FORBIDDEN"),
        ("LocalTokenNotFoundError", "UNAUTHORIZED"),
        ("OfflineModeIsEnabled", "HUB_ERROR"),
        ("EgressLimitError", "RATE_LIMITED"),
    ],
)
def test_exception_class_mapping(class_name: str, code: str) -> None:
    exc_type = type(class_name, (Exception,), {})
    assert raised_code(exc_type()) == code


def test_file_not_found_error_maps_to_not_found() -> None:
    assert raised_code(FileNotFoundError("missing")) == "NOT_FOUND"


def test_status_code_attribute_is_also_used() -> None:
    class NoResponseError(Exception):
        status_code = 401

    assert raised_code(NoResponseError()) == "UNAUTHORIZED"


def test_hf_token_is_redacted_from_the_message() -> None:
    token = "hf_" + "a1b2c3d4e5f6"

    @runtime.hf_errors
    def fails() -> None:
        raise RuntimeError(f"unauthorized with token {token}")

    with pytest.raises(HuggingfaceMcpError) as caught:
        fails()
    assert token not in str(caught.value)
    assert "[REDACTED]" in str(caught.value)


def test_correlation_id_is_set_during_call_and_reset_after() -> None:
    @runtime.hf_errors
    def current() -> str | None:
        return runtime.get_correlation_id()

    cid = current()
    assert cid is not None
    assert len(cid) == 12
    assert runtime.get_correlation_id() is None


def test_sensitive_arguments_are_redacted_from_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="huggingface_mcp.runtime")

    @runtime.hf_errors
    def tool(repo_id: str, token: str, content: str) -> str:
        return "ok"

    assert (
        tool(repo_id="openai-community/gpt2", token="hf_secret", content="file text")
        == "ok"
    )
    safe_args = next(
        record.safe_args for record in caplog.records if hasattr(record, "safe_args")
    )
    assert safe_args["repo_id"] == "openai-community/gpt2"
    assert safe_args["token"] == "[REDACTED]"
    assert safe_args["content"] == "[REDACTED]"


def test_coded_error_is_preserved() -> None:
    sentinel = HuggingfaceMcpError("NOT_FOUND", "missing")

    @runtime.hf_errors
    def fails() -> None:
        raise sentinel

    with pytest.raises(HuggingfaceMcpError) as caught:
        fails()
    assert caught.value is sentinel


def test_get_client_fails_closed_without_wiring() -> None:
    runtime.set_client(None)
    with pytest.raises(HuggingfaceMcpError) as caught:
        runtime.get_client()
    assert caught.value.code == "CONFIG_ERROR"
    assert caught.value.message == "Hugging Face client is not configured"


def test_get_client_returns_the_wired_handle() -> None:
    handle = make_handle()
    runtime.set_client(handle)
    assert runtime.get_client() is handle


@pytest.fixture(autouse=True)
def clear_client() -> object:
    runtime.set_client(None)
    yield
    runtime.set_client(None)
