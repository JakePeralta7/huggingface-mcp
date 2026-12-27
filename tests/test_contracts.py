"""Structural contracts: registry, docs, env, and module boundaries."""

from __future__ import annotations

import ast
import asyncio
import importlib
import inspect
import re
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from huggingface_mcp import runtime
from huggingface_mcp.runtime import HuggingfaceMcpError
from huggingface_mcp.settings import load_settings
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


TOOL_DELEGATIONS = [
    ("collections", "get_collection", "do_get_collection", ("owner/my-collection",), {}),
    ("datasets", "search_datasets", "do_search_datasets", (), {}),
    ("datasets", "get_dataset", "do_get_dataset", ("owner/dataset",), {}),
    ("files", "read_repo_file", "do_read_repo_file", ("owner/repo", "config.json"), {}),
    ("models", "search_models", "do_search_models", (), {"query": "gpt2", "limit": 5}),
    ("models", "get_model", "do_get_model", ("owner/repo",), {}),
    ("repos", "list_repo_files", "do_list_repo_files", ("owner/repo",), {"limit": 5}),
    ("repos", "list_repo_refs", "do_list_repo_refs", ("owner/repo",), {"limit": 2, "offset": 4}),
    ("spaces", "search_spaces", "do_search_spaces", (), {"query": "image", "limit": 5}),
    ("spaces", "get_space", "do_get_space", ("owner/space",), {}),
    ("users", "whoami", "do_whoami", (), {}),
    (
        "viewer",
        "get_dataset_rows",
        "do_get_dataset_rows",
        ("owner/repo", "cfg", "train"),
        {"length": 5},
    ),
]


@pytest.mark.parametrize(
    ("module_name", "tool_name", "do_name", "args", "kwargs"), TOOL_DELEGATIONS
)
def test_every_tool_delegates_to_its_do_helper(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
    tool_name: str,
    do_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    helpers = importlib.import_module(f"huggingface_mcp.helpers.{module_name}")
    handle = make_handle()
    runtime.set_client(handle)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    original = getattr(helpers, do_name)
    try:
        monkeypatch.setattr(
            helpers, do_name, lambda *a, **k: calls.append((a, k)) or {"delegated": True}
        )
        result = getattr(helpers, tool_name)(*args, **kwargs)
    finally:
        runtime.set_client(None)

    assert result == {"delegated": True}
    assert len(calls) == 1
    forwarded_args, forwarded_kwargs = calls[0]
    assert forwarded_args[0] is handle  # the wrapper resolves the runtime client
    # Every tool argument reaches the helper, with its defaults filled in,
    # without being dropped, reordered or invented (positional vs keyword
    # call style is normalized away).
    signature = inspect.signature(original)
    expected = signature.bind(handle, *args, **kwargs)
    expected.apply_defaults()
    forwarded = signature.bind(*forwarded_args, **forwarded_kwargs)
    forwarded.apply_defaults()
    assert forwarded.arguments == expected.arguments


INVALID_INPUT_CASES = [
    ("models", "do_get_model", ("bad repo id",), {}),
    ("models", "do_get_model", ("owner/repo", "../main"), {}),
    ("datasets", "do_get_dataset", ("bad repo id",), {}),
    ("spaces", "do_get_space", ("bad repo id",), {}),
    ("collections", "do_list_collections", (), {"owner": "bad owner"}),
    ("collections", "do_get_collection", ("not-a-slug",), {}),
    ("users", "do_get_user", ("",), {}),
    ("users", "do_get_user", ("bad name",), {}),
    ("users", "do_get_user", ("../etc",), {}),
    ("users", "do_get_user", ("a/b",), {}),
    ("users", "do_list_org_members", ("bad org",), {}),
    ("files", "do_read_repo_file", ("owner/repo", "config.json"), {"repo_type": "paper"}),
    ("repos", "do_list_repo_files", ("owner/repo",), {"path": "../secret.txt"}),
]


@pytest.mark.parametrize(("module_name", "do_name", "args", "kwargs"), INVALID_INPUT_CASES)
def test_invalid_input_is_rejected_before_any_client_call(
    module_name: str,
    do_name: str,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    helpers = importlib.import_module(f"huggingface_mcp.helpers.{module_name}")
    handle = make_handle()

    with pytest.raises(HuggingfaceMcpError) as caught:
        getattr(helpers, do_name)(handle, *args, **kwargs)

    assert caught.value.code == "INVALID_INPUT"
    assert handle.api.calls == []
    assert handle.http.calls == []
    assert handle.fs.opens == []


def test_helpers_do_not_read_the_environment() -> None:
    for path in (SRC / "helpers").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "os.environ" not in text, path.name
        assert "getenv" not in text, path.name


def test_boot_check_with_env_example() -> None:
    env = dict(re.findall(r"^([A-Z][A-Z0-9_]*)=(.*)$", ENV_EXAMPLE, re.MULTILINE))
    load_settings(env)  # .env.example boots through the real loader
    assert {tool.name for tool in _tools()} == EXPECTED_TOOLS


def test_invalid_repo_id_surfaces_a_coded_tool_error() -> None:
    runtime.set_client(make_handle(api=FakeHfApi()))
    try:
        with pytest.raises(ToolError) as caught:
            asyncio.run(runtime.mcp.call_tool("get_model", {"repo_id": "bad repo id"}))
        assert "INVALID_INPUT" in str(caught.value)
    finally:
        runtime.set_client(None)
