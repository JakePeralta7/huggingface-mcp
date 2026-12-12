# huggingface-mcp

An MCP server (stdio) for the [Hugging Face Hub](https://huggingface.co). The
repository is a **required argument on every repository-scoped tool call**, not
server state: one server can answer questions about many models, datasets and
Spaces without reconnecting, and there is no ambient repository setting.

Built with the official [`mcp`](https://pypi.org/project/mcp/) SDK v2 and
[`huggingface_hub`](https://pypi.org/project/huggingface-hub/). Connection
details come from environment variables; the per-call `repo_id`, `revision` and
in-repository paths are validated in `client.py` before any Hub call. The server
starts anonymously when no token is configured (`token=False` also disables
`huggingface_hub`'s implicit pickup of a token saved by `hf auth login`).

> **Safety model:** every tool in this server is read-only. There are no
> uploads, deletes, repository-creation or other mutating tools in v1, and no
> arbitrary code execution; all tools carry read-only annotations
> (`read_only_hint=True`, `destructive_hint=False`, `idempotent_hint=True`,
> `open_world_hint=True`). List/search/viewer results are capped by
> `HF_MAX_ITEMS` and file reads by `HF_MAX_FILE_BYTES`. Path traversal is
> rejected before the Hub filesystem sees a path, and tokens and file contents
> are never logged. Logs go to stderr only; stdout is reserved for MCP stdio
> transport. When you configure a token, give it the minimum scopes the Hub
> read endpoints need (a read-scoped token) — this server cannot protect a
> token that carries broader permissions elsewhere.

## Configuration (environment variables)

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `HF_TOKEN` | no | empty | Hugging Face access token; empty means anonymous access. Private repositories and higher rate limits need one. Never logged |
| `HF_ENDPOINT` | no | `https://huggingface.co` | Hub base URL (override for enterprise mirrors) |
| `HF_DATASETS_SERVER` | no | `https://datasets-server.huggingface.co` | Dataset-viewer API base URL |
| `HF_MAX_ITEMS` | no | `100` | Hard cap on items returned by list, search and viewer-row calls |
| `HF_MAX_FILE_BYTES` | no | `65536` | Hard cap on bytes returned by `read_repo_file` |

There is intentionally **no** repository variable (no `HF_REPO` or similar):
`repo_id` is supplied per call. `HF_ENDPOINT` and `HF_DATASETS_SERVER` must be
`http(s)://` URLs (a trailing slash is stripped); `HF_MAX_ITEMS` and
`HF_MAX_FILE_BYTES` must be integers >= 1. Invalid values abort startup.
`.env.example` is the canonical list of variables.

The following variables are read by `huggingface_hub` itself, not by this
server's code, and are documented here only so they are not mistaken for
settings of this server: `HF_HOME` (cache directory), `HF_HUB_ETAG_TIMEOUT`
and `HF_HUB_DOWNLOAD_TIMEOUT` (Hub HTTP timeouts, seconds), and
`HF_HUB_OFFLINE` (offline mode). This server has no global timeout setting
because `HfApi` exposes none; the dataset-viewer HTTP calls use a fixed
30-second timeout.

## Tools

| Tool | Description | Read-only |
| --- | --- | --- |
| `whoami()` | Report the configured Hub identity, or anonymous when no token is set | yes |
| `get_user(username)` | Fetch the public overview of a Hugging Face user | yes |
| `list_org_members(organization, limit, offset)` | List members of a Hugging Face organization | yes |
| `search_models(query, author, filter, sort, direction, limit, offset)` | Search Hugging Face models by text, author, tags and sort order | yes |
| `get_model(repo_id, revision)` | Fetch curated details for one Hugging Face model | yes |
| `search_datasets(query, author, filter, sort, direction, limit, offset)` | Search Hugging Face datasets by text, author, tags and sort order | yes |
| `get_dataset(repo_id, revision)` | Fetch curated details for one Hugging Face dataset | yes |
| `search_spaces(query, author, filter, sort, direction, limit, offset)` | Search Hugging Face Spaces by text, author, tags and sort order | yes |
| `get_space(repo_id, revision)` | Fetch curated details for one Hugging Face Space | yes |
| `list_repo_files(repo_id, repo_type, revision, path, recursive, limit, offset)` | List files and folders in a Hugging Face repository tree | yes |
| `read_repo_file(repo_id, path, repo_type, revision, max_bytes)` | Read capped text content from a file in a Hugging Face repository | yes |
| `list_repo_commits(repo_id, repo_type, revision, limit, offset)` | List commits of a Hugging Face repository, newest first | yes |
| `list_repo_refs(repo_id, repo_type, include_pull_requests, limit, offset)` | List branches, tags and pull requests of a Hugging Face repository | yes |
| `list_collections(owner, item, limit, offset)` | List Hugging Face collections, optionally filtered by owner or item | yes |
| `get_collection(slug)` | Fetch one Hugging Face collection by its `owner/slug` slug | yes |
| `list_dataset_splits(repo_id)` | List dataset-viewer configs and splits for a Hugging Face dataset | yes |
| `get_dataset_rows(repo_id, config, split, offset, length)` | Fetch rows from a dataset-viewer config and split | yes |
| `get_dataset_statistics(repo_id, config, split)` | Fetch dataset-viewer statistics for a config and split | yes |

Every repository-scoped tool requires `repo_id`. The typed tools (`get_model`,
`get_dataset`, `get_space`) imply their repository type; the generic
repository/file tools (`list_repo_files`, `read_repo_file`, `list_repo_commits`,
`list_repo_refs`) take `repo_type` (`model`, `dataset` or `space`, default
`model`). `revision` is optional and defaults to the repository's main
revision. In-repository `path` values must be relative, with no leading slash,
no `.`/`..` segments, no backslashes and no `hf://` prefix.

Note on `direction`: the three search tools accept a `direction` parameter in
their schema, but the `huggingface_hub` 2.6 list methods take `sort` without a
direction, so on the pinned SDK version it is currently ignored. Do not rely
on it to order results.

## Result envelopes

List and search tools return a page envelope:

```json
{
  "items": [{"id": "openai-community/gpt2", "pipeline_tag": "text-generation"}],
  "returned_count": 1,
  "has_more": false,
  "next_offset": null,
  "request_id": "0123456789ab"
}
```

`returned_count` is the number of items in this page; when `has_more` is true,
pass `next_offset` as the next call's `offset` (`next_offset` is `null`
otherwise). `limit` defaults to 20 and values above `HF_MAX_ITEMS` are clamped
to that cap. `list_repo_refs` paginates each of `branches`, `tags` and
`pull_requests` with the same `limit`/`offset` and returns `has_more` /
`next_offset` for the combined lists instead of `items`.

Detail tools return the curated summary fields plus `request_id`; model,
dataset and Space details add `card_data` (the model-card YAML data as a
JSON-safe dict, `{}` when absent) and `files_count` (`null` when the Hub does
not report the sibling list), and Space details also add the runtime `stage`
and `hardware`. For example:

```json
{
  "id": "google-bert/bert-base-uncased",
  "pipeline_tag": "fill-mask",
  "library_name": "transformers",
  "card_data": {"license": "apache-2.0"},
  "files_count": 16,
  "request_id": "0123456789ab"
}
```

`read_repo_file` returns:

```json
{
  "repo_id": "google-bert/bert-base-uncased",
  "repo_type": "model",
  "revision": null,
  "path": "config.json",
  "size": 570,
  "returned_bytes": 570,
  "truncated": false,
  "is_binary": false,
  "text": "{\n  \"model_type\": \"bert\"\n}",
  "request_id": "0123456789ab"
}
```

Binary content (detected by a NUL byte) is reported as `is_binary=true` with an
empty `text`; when the file is longer than the cap, `truncated` is true and
`text` holds only the first `returned_bytes` bytes. Viewer rows return
`features`, `rows` (`row_idx` plus a JSON-safe `row`), and `num_rows_total`;
cell values are JSON-safe with long strings truncated.

Every call gets a correlation ID returned as `request_id`, which also tags the
stderr log lines for that call. Failures are surfaced as MCP tool errors with a
code prefix: `INVALID_INPUT`, `NOT_FOUND`, `GATED`, `UNAUTHORIZED`,
`FORBIDDEN`, `RATE_LIMITED`, `HUB_ERROR` or `CONFIG_ERROR`. Error messages are
redacted before they reach the model (tokens, bearer credentials, URL userinfo
and long literals are removed).

## Example calls

```json
{"tool": "search_models", "arguments": {"query": "bert", "author": "google-bert", "limit": 5}}
```

```json
{"tool": "read_repo_file", "arguments": {"repo_id": "google-bert/bert-base-uncased", "path": "config.json"}}
```

```json
{"tool": "get_dataset_rows", "arguments": {"repo_id": "nyu-mll/glue", "config": "cola", "split": "train", "offset": 0, "length": 1}}
```

## Example client configuration

```json
{
  "mcpServers": {
    "huggingface": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/JakePeralta7/huggingface-mcp.git",
        "huggingface-mcp"
      ],
      "env": {
        "HF_TOKEN": "from-your-secret-store"
      }
    }
  }
}
```

Omit `HF_TOKEN` for anonymous access to public repositories.

Docker:

```json
{
  "mcpServers": {
    "huggingface": {
      "command": "docker",
      "args": ["run", "--rm", "-i",
               "-e", "HF_TOKEN", "ghcr.io/jakeperalta7/huggingface-mcp:latest"]
    }
  }
}
```

## Development

- `uv sync --group dev`
- `uv run pytest -q`
- `uv run ruff check .` and `uv run ruff format --check .` (lint and format;
  apply fixes with `uv run ruff format .`)
- `uv run mypy src` (type check)
- `uv run python -m huggingface_mcp` (starts anonymously when `HF_TOKEN` is unset; `whoami` then reports `authenticated=false`)
- `$env:HF_INTEGRATION = "1"; uv run pytest -q -m integration` for live checks against the public Hub (anonymous read-only; needs network)
- `docker build -t huggingface-mcp:dev .`
- `evals/README.md` for the ten-question evaluation set

See `AGENTS.md` for the module layout, conventions and the add-a-tool recipe.
