"""User tools: identity, public overviews and organization members."""

from __future__ import annotations

from huggingface_mcp import client as hf_client
from huggingface_mcp import runtime
from huggingface_mcp.client import ClientHandle
from huggingface_mcp.results import (
    OrgMembersResult,
    UserOverviewResult,
    WhoAmIResult,
)
from huggingface_mcp.schema import Limit, Offset, Organization, Username


@runtime.hf_errors
def do_whoami(client: ClientHandle) -> WhoAmIResult:
    """Return the configured identity without calling the Hub when anonymous."""
    request_id = runtime.get_correlation_id() or ""
    if not client.settings.token:
        return {
            "authenticated": False,
            "name": None,
            "type": None,
            "email": None,
            "orgs": [],
            "request_id": request_id,
        }
    fields = hf_client.whoami_fields(hf_client.whoami(client))
    return {
        "authenticated": True,
        "name": fields["name"],
        "type": fields["type"],
        "email": fields["email"],
        "orgs": fields["orgs"],
        "request_id": request_id,
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def whoami() -> WhoAmIResult:
    """Report the configured Hub identity, or anonymous when no token is set."""
    return do_whoami(runtime.get_client())


@runtime.hf_errors
def do_get_user(client: ClientHandle, username: str) -> UserOverviewResult:
    """Return the public overview for one Hub user."""
    info = hf_client.get_user_overview(
        client, hf_client.validate_account(username, name="username")
    )
    return UserOverviewResult(
        **hf_client.user_overview(info),
        request_id=runtime.get_correlation_id() or "",
    )


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def get_user(username: Username) -> UserOverviewResult:
    """Fetch the public overview of a Hugging Face user."""
    return do_get_user(runtime.get_client(), username)


@runtime.hf_errors
def do_list_org_members(
    client: ClientHandle, organization: str, limit: int = 20, offset: int = 0
) -> OrgMembersResult:
    """Return one page of organization members, paginating locally."""
    organization = hf_client.validate_account(organization, name="organization")
    limit, offset = hf_client.validate_page(limit, offset, client.settings.max_items)
    members = hf_client.list_organization_members(client, organization)
    items, has_more = hf_client.page(members, limit, offset)
    return {
        "items": [hf_client.user_overview(info) for info in items],
        "returned_count": len(items),
        "has_more": has_more,
        "next_offset": offset + len(items) if has_more else None,
        "request_id": runtime.get_correlation_id() or "",
    }


@runtime.mcp.tool(annotations=runtime.READ_ONLY)
def list_org_members(
    organization: Organization, limit: Limit = 20, offset: Offset = 0
) -> OrgMembersResult:
    """List members of a Hugging Face organization."""
    return do_list_org_members(runtime.get_client(), organization, limit, offset)
