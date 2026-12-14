from __future__ import annotations

from typing import Any

import pytest

from huggingface_mcp import runtime
from huggingface_mcp.client import validate_account
from huggingface_mcp.helpers.users import (
    do_get_user,
    do_list_org_members,
    do_whoami,
    whoami,
)
from huggingface_mcp.runtime import HuggingfaceMcpError
from tests.fakes import make_handle, make_user


@pytest.fixture
def wired():
    def wire(**settings: Any):
        return make_handle(**settings)

    yield wire
    runtime.set_client(None)


# ---------------------------------------------------------------------------
# validate_account
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("account", ["owner", "my-org", "user_name", "a", "User123"])
def test_validate_account_accepts(account: str) -> None:
    assert validate_account(account) == account


@pytest.mark.parametrize(
    "account",
    ["", "bad name", "a/b", "../etc", "-leading", "trailing-", ".dot", "a..b", "a--b"],
)
def test_validate_account_rejects(account: str) -> None:
    with pytest.raises(ValueError, match="^account:"):
        validate_account(account)


def test_validate_account_uses_calling_name() -> None:
    with pytest.raises(ValueError, match="^username:"):
        validate_account("bad name", name="username")


# ---------------------------------------------------------------------------
# whoami
# ---------------------------------------------------------------------------


def test_whoami_without_token_is_anonymous(wired) -> None:
    handle = wired()

    result = do_whoami(handle)

    assert result == {
        "authenticated": False,
        "name": None,
        "type": None,
        "email": None,
        "orgs": [],
        "request_id": result["request_id"],
    }
    assert result["request_id"]
    assert handle.api.calls == []


def test_whoami_with_token_strips_auth(wired) -> None:
    handle = wired(token="hf_secret-token-value")
    handle.api.responses["whoami"] = {
        "name": "owner",
        "type": "user",
        "email": "owner@example.com",
        "auth": {"accessToken": "hf_secret-token-value", "method": "token"},
        "orgs": [
            {
                "name": "example-org",
                "roleInOrg": "admin",
                "isEnterprise": False,
                "extra": "ignored",
            },
            {"name": "ent-org", "roleInOrg": "member", "isEnterprise": True},
        ],
        "extra": "ignored",
    }

    result = do_whoami(handle)

    assert result["authenticated"] is True
    assert result["name"] == "owner"
    assert result["type"] == "user"
    assert result["email"] == "owner@example.com"
    assert result["orgs"] == [
        {"name": "example-org", "roleInOrg": "admin", "isEnterprise": False},
        {"name": "ent-org", "roleInOrg": "member", "isEnterprise": True},
    ]
    assert "auth" not in result
    assert "hf_secret-token-value" not in repr(result)
    assert handle.api.calls[-1] == ("whoami", {"cache": True})


def test_whoami_tool_delegates(wired) -> None:
    handle = wired()
    runtime.set_client(handle)
    assert whoami()["authenticated"] is False


# ---------------------------------------------------------------------------
# get_user
# ---------------------------------------------------------------------------


def test_get_user_maps_overview(wired) -> None:
    handle = wired()
    handle.api.responses["get_user_overview"] = make_user()

    result = do_get_user(handle, "owner")

    assert result["username"] == "owner"
    assert result["fullname"] == "Owner User"
    assert result["is_pro"] is True
    assert result["details"] == "An example user."
    assert result["avatar_url"] == "https://huggingface.co/avatars/owner.png"
    assert result["num_models"] == 10
    assert result["num_datasets"] == 3
    assert result["num_spaces"] == 2
    assert result["num_followers"] == 8
    assert result["orgs"] == ["example-org"]
    assert result["request_id"]
    assert handle.api.calls[-1] == ("get_user_overview", {"username": "owner"})


@pytest.mark.parametrize("username", ["", "bad name", "../etc", "a/b"])
def test_get_user_rejects_invalid_username(wired, username: str) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_get_user(handle, username)

    assert caught.value.code == "INVALID_INPUT"


# ---------------------------------------------------------------------------
# list_org_members
# ---------------------------------------------------------------------------


def test_list_org_members_maps_and_paginates(wired) -> None:
    handle = wired()
    handle.api.responses["list_organization_members"] = [
        make_user(username=f"user{index}") for index in range(5)
    ]

    result = do_list_org_members(handle, "example-org", limit=2, offset=2)

    assert [item["username"] for item in result["items"]] == ["user2", "user3"]
    assert result["returned_count"] == 2
    assert result["has_more"] is True
    assert result["next_offset"] == 4
    assert handle.api.calls[-1] == (
        "list_organization_members",
        {"organization": "example-org"},
    )


def test_list_org_members_limit_is_clamped(wired) -> None:
    handle = wired(max_items=2)
    handle.api.responses["list_organization_members"] = [
        make_user(username=f"user{index}") for index in range(5)
    ]

    result = do_list_org_members(handle, "example-org", limit=50)

    assert len(result["items"]) == 2
    assert result["has_more"] is True


def test_list_org_members_rejects_invalid_organization(wired) -> None:
    handle = wired()

    with pytest.raises(HuggingfaceMcpError) as caught:
        do_list_org_members(handle, "bad org")

    assert caught.value.code == "INVALID_INPUT"
