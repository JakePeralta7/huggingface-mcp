"""Structural contracts: registry, docs, env, and module boundaries."""

from __future__ import annotations

import ast
import asyncio
import re
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from huggingface_mcp import runtime
from huggingface_mcp.server import load_settings
from tests.fakes import FakeHfApi, make_handle

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "huggingface_mcp"
README = (ROOT / "README.md").read_text(encoding="utf-8", errors="replace")
ENV_EXAMPLE = (ROOT / ".env.example").read_text(encoding="utf-8")

EXPECTED_TOOLS = {
    "whoami",
    "get_user",
    "list_org_members",
    "search_models",
    "get_model",
    "search_datasets",
    "get_dataset",
    "search_spaces",
    "get_space",
    "list_repo_files",
    "read_repo_file",
    "list_repo_commits",
    "list_repo_refs",
    "list_collections",
    "get_collection",
    "list_dataset_splits",
    "get_dataset_rows",
    "get_dataset_statistics",
}
REPO_ID_TOOLS = {
    "get_model",
    "get_dataset",
    "get_space",
    "list_repo_files",
    "read_repo_file",
    "list_repo_commits",
    "list_repo_refs",
    "list_dataset_splits",
    "get_dataset_rows",
    "get_dataset_statistics",
}
# Tools returning a PageMeta envelope: items plus the paging metadata.
PAGE_TOOLS = {
    "search_models",
    "search_datasets",
    "search_spaces",
    "list_repo_files",
    "list_repo_commits",
    "list_org_members",
    "list_collections",
}
_ENV_LITERAL_KEY = r"""["']([A-Za-z_][A-Za-z0-9_]*)["']"""
_ENV_READ = re.compile(
    rf"(?:os\.environ|env)(?:\[{_ENV_LITERAL_KEY}\]|\.get\(\s*{_ENV_LITERAL_KEY})"
)
# Import statements only: runtime.py mentions the driver name in prose, which
# is not an import and must not fail this contract.
_HUB_IMPORT = re.compile(r"^\s*(?:from|import)\s+huggingface_hub\b", re.MULTILINE)


def _tools() -> object:
    return asyncio.run(runtime.mcp.list_tools())


def test_registered_tool_names_match_the_plan() -> None:
    names = {tool.name for tool in _tools()}
    assert names == EXPECTED_TOOLS


def test_repo_id_is_required_on_every_repo_scoped_tool() -> None:
    for tool in _tools():
        required = tool.input_schema.get("required") or []
        if tool.name in REPO_ID_TOOLS:
            assert "repo_id" in required, tool.name
        else:
            assert "repo_id" not in required, tool.name


def test_read_only_annotations_match_tool_behaviour() -> None:
    for tool in _tools():
        annotations = tool.annotations
        assert annotations is not None, tool.name
        assert annotations.read_only_hint is True, tool.name
        assert annotations.destructive_hint is False, tool.name
        assert annotations.idempotent_hint is True, tool.name
        assert annotations.open_world_hint is True, tool.name


def test_server_metadata_is_exposed() -> None:
    assert runtime.mcp.name == "huggingface-mcp"
    assert runtime.mcp.description
    assert runtime.mcp.instructions
    assert runtime.mcp.version


def test_output_schemas_describe_the_envelopes() -> None:
    page_envelope = {
        "items",
        "returned_count",
        "has_more",
        "next_offset",
        "request_id",
    }
    # list_repo_refs paginates branches/tags/pull_requests instead of items.
    refs_envelope = {
        "branches",
        "tags",
        "pull_requests",
        "has_more",
        "next_offset",
        "request_id",
    }
    # Detail envelopes: only the load-bearing keys are pinned here, so a
    # curated field can be added without rewriting this contract.
    detail_subsets = {
        "get_model": {
            "id",
            "url",
            "pipeline_tag",
            "library_name",
            "card_data",
            "files_count",
            "request_id",
        },
        "get_dataset": {
            "id",
            "url",
            "card_data",
            "files_count",
            "request_id",
        },
        "get_space": {
            "id",
            "url",
            "sdk",
            "card_data",
            "files_count",
            "stage",
            "hardware",
            "request_id",
        },
        "read_repo_file": {
            "repo_id",
            "repo_type",
            "revision",
            "path",
            "size",
            "returned_bytes",
            "truncated",
            "is_binary",
            "text",
            "request_id",
        },
        "whoami": {
            "authenticated",
            "name",
            "type",
            "email",
            "orgs",
            "request_id",
        },
        "get_user": {
            "username",
            "fullname",
            "avatar_url",
            "num_models",
            "num_datasets",
            "num_spaces",
            "request_id",
        },
        "get_collection": {
            "slug",
            "title",
            "owner",
            "overview",
            "items",
            "last_modified",
            "upvotes",
            "request_id",
        },
        "list_dataset_splits": {
            "dataset",
            "splits",
            "pending",
            "failed",
            "request_id",
        },
        "get_dataset_rows": {
            "dataset",
            "config",
            "split",
            "features",
            "rows",
            "num_rows_total",
            "request_id",
        },
        "get_dataset_statistics": {
            "dataset",
            "config",
            "split",
            "num_examples",
            "partial",
            "statistics",
            "request_id",
        },
    }
    assert PAGE_TOOLS | {"list_repo_refs"} | set(detail_subsets) == EXPECTED_TOOLS

    tools = {tool.name: tool for tool in _tools()}
    for name, tool in tools.items():
        assert tool.output_schema is not None, name
        properties = set(tool.output_schema["properties"])
        if name in PAGE_TOOLS:
            assert properties == page_envelope, name
        elif name == "list_repo_refs":
            assert properties == refs_envelope, name
        else:
            assert detail_subsets[name] <= properties, name


def test_input_parameters_have_descriptions() -> None:
    described = {
        "repo_id",
        "repo_type",
        "author",
        "filter",
        "limit",
        "offset",
        "max_bytes",
        "recursive",
        "include_pull_requests",
        "username",
        "organization",
        "owner",
        "item",
        "slug",
        "config",
        "split",
        "length",
    }
    for tool in _tools():
        for name, schema in tool.input_schema.get("properties", {}).items():
            if name in described:
                assert schema.get("description"), f"{tool.name}.{name}"


def test_tool_descriptions_are_one_line() -> None:
    for tool in _tools():
        assert tool.description
        assert "\n" not in tool.description, tool.name


def test_readme_tool_table_matches_registry() -> None:
    documented = set(re.findall(r"^\|\s+`([a-z_]+)\(", README, re.MULTILINE))
    assert documented == EXPECTED_TOOLS


def test_env_contract() -> None:
    documented = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", ENV_EXAMPLE, re.MULTILINE))
    used: set[str] = set()
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        # Literal tokens catch indirect reads such as _env_url(name, env.get(name)).
        used.update(re.findall(r"HF_[A-Z0-9_]+", text))
        # Read sites catch keys of any prefix, so a new variable cannot bypass the list.
        for match in _ENV_READ.finditer(text):
            key = match.group(1) or match.group(2)
            if key:
                used.add(key)
    assert used <= documented, f"undocumented env vars: {sorted(used - documented)}"


def test_only_client_imports_the_hub() -> None:
    importers = {
        path.name
        for path in SRC.rglob("*.py")
        if _HUB_IMPORT.search(path.read_text(encoding="utf-8"))
    }
    assert importers == {"client.py"}, importers


TOOL_TO_DO = {
    "whoami": "do_whoami",
    "get_user": "do_get_user",
    "list_org_members": "do_list_org_members",
    "search_models": "do_search_models",
    "get_model": "do_get_model",
    "search_datasets": "do_search_datasets",
    "get_dataset": "do_get_dataset",
    "search_spaces": "do_search_spaces",
    "get_space": "do_get_space",
    "list_repo_files": "do_list_repo_files",
    "read_repo_file": "do_read_repo_file",
    "list_repo_commits": "do_list_repo_commits",
    "list_repo_refs": "do_list_repo_refs",
    "list_collections": "do_list_collections",
    "get_collection": "do_get_collection",
    "list_dataset_splits": "do_list_dataset_splits",
    "get_dataset_rows": "do_get_dataset_rows",
    "get_dataset_statistics": "do_get_dataset_statistics",
}


def test_do_layer_is_client_first_for_every_tool() -> None:
    assert set(TOOL_TO_DO) == EXPECTED_TOOLS
    found: dict[str, ast.FunctionDef] = {}
    for path in (SRC / "helpers").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("do_"):
                found[node.name] = node
    assert set(found) == set(TOOL_TO_DO.values())
    for do_name in TOOL_TO_DO.values():
        node = found[do_name]
        assert node.args.args and node.args.args[0].arg == "client", do_name
        for sub in ast.walk(node):
            called = (
                sub.func.attr
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                else None
            )
            assert called != "get_client", f"{do_name} pulls the global client"


def test_helpers_do_not_read_the_environment() -> None:
    for path in (SRC / "helpers").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "os.environ" not in text, path.name
        assert "getenv" not in text, path.name


def test_boot_check_with_env_example() -> None:
    env = dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(.*)$", ENV_EXAMPLE, re.MULTILINE))
    settings = load_settings(env)
    assert settings.token == ""
    assert settings.endpoint == "https://huggingface.co"
    assert settings.datasets_server == "https://datasets-server.huggingface.co"
    assert settings.max_items == 100
    assert settings.max_file_bytes == 65536
    assert {tool.name for tool in _tools()} == EXPECTED_TOOLS


def test_invalid_repo_id_surfaces_a_coded_tool_error() -> None:
    runtime.set_client(make_handle(api=FakeHfApi()))
    try:
        with pytest.raises(ToolError) as caught:
            asyncio.run(runtime.mcp.call_tool("get_model", {"repo_id": "bad repo id"}))
        assert "INVALID_INPUT" in str(caught.value)
    finally:
        runtime.set_client(None)
