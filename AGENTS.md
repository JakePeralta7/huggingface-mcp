# AGENTS.md

## Purpose

An MCP server (stdio) for the Hugging Face Hub: read-only search plus
repository, file, user, collection and dataset-viewer tools. `repo_id` is
required on every repository-scoped tool call (never global state; no
repository env var exists); see `README.md` for tools, configuration and result
envelopes. Follows
`clickhouse-mcp` conventions (`repo_id` plays `database`; typed Hub operations
replace the single `execute_sql` tool).

## Commands and verification tiers

- Install: `uv sync --group dev` (Python >= 3.14; creates `.venv`).
- `check` (edit loop): `uv run ruff check .` then `uv run ruff format --check .`
  (format: `uv run ruff format .`).
- `check:commit`: `uv run ruff check .` then `uv run ruff format --check .` then `uv run mypy src` then `uv run pytest -q`.
- `check:full`: same as `check:commit` (CI runs the Python 3.14/3.15 matrix).
- Narrow loop after changing a tool signature, env var or module boundary:
  `uv run pytest tests/test_contracts.py -q`.
- Run: `uv run python -m huggingface_mcp`. Without `HF_TOKEN` it starts anonymously and `whoami` reports `authenticated=false`. Logs go to stderr; stdout is MCP stdio only.
- Build image: `docker build -t huggingface-mcp:dev .`.
- Live tier: `$env:HF_INTEGRATION = "1"; uv run pytest -q -m integration`
  (anonymous public-Hub reads; network only, no service container).
- mypy config is `[tool.mypy]` in `pyproject.toml`; install deps before trusting editor "import could not be resolved" diagnostics.
- Dev shell is Windows PowerShell: prefer temp `.py` files over inline `python -c "..."` to avoid quoting problems.

## Layout / architecture

- `src/huggingface_mcp/settings.py`: `load_settings(env)` -> frozen `Settings`; env read once here, helpers never touch `os.environ`; `token` uses `field(repr=False)`.
- `server.py`: thin entrypoint wiring `load_settings()` -> `create_client` -> stderr logging -> `runtime.mcp.run(transport="stdio")`; importing it registers every tool via helper imports.
- `runtime.py`: single `MCPServer`, injected client, `ContextVar` correlation ID, `HuggingfaceMcpError`, `READ_ONLY`, `hf_errors`. Helpers import it; it imports no helpers and never `huggingface_hub` (failures mapped duck-typed).
- `client.py`: ONLY module importing `huggingface_hub`; owns validation, JSON-safe mapping, pagination, Hub API calls, file reads, dataset-viewer HTTP. `create_client` builds `HfApi`/`HfFileSystem` with `token=settings.token or False` and endpoint (`False` disables implicit `hf auth login` pickup).
- `schema.py`: shared `Annotated` argument aliases. `results.py`: TypedDict envelopes (real `outputSchema` / validated `structuredContent`).
- `helpers/`: one module per domain (`users`, `models`, `datasets`, `spaces`, `repos`, `files`, `collections`, `viewer`) with sync `do_*` helpers taking `client` first, plus thin `@mcp.tool` wrappers. Tests call helpers directly with a fake handle.
- Entrypoint: `python -m huggingface_mcp` -> `__main__.py` -> `server.main()`.
- Full architecture, error-code mapping, validation, mapping and viewer detail: `docs/hub-conventions.md`.

## Config / env conventions

- `.env.example` is the canonical list. `load_settings(env)` accepts a mapping so tests do not monkeypatch `os.environ`.
- Five optional vars: `HF_TOKEN` (empty = anonymous; never logged/returned), `HF_ENDPOINT` (`https://huggingface.co`), `HF_DATASETS_SERVER` (`https://datasets-server.huggingface.co`), `HF_MAX_ITEMS` (`100`), `HF_MAX_FILE_BYTES` (`65536`).
- URLs must be `http(s)://` (trailing slash stripped); caps must be integers >= 1; invalid values raise `RuntimeError` at startup. No boolean setting in v1.
- Read by `huggingface_hub`, NOT our code (documented in README): `HF_HOME`, `HF_HUB_ETAG_TIMEOUT`, `HF_HUB_DOWNLOAD_TIMEOUT`, `HF_HUB_OFFLINE`. Deliberately no `HF_TIMEOUT` (`HfApi` has no global timeout arg).
- `tests/test_contracts.py` scans source for literal env reads and `HF_` tokens; a variable missing from `.env.example` fails. Helpers never read env.

## mcp SDK v2 pitfalls (detail in `docs/hub-conventions.md`)

- Import `from mcp.server import MCPServer` (`FastMCP` removed in v2). Tool names are function names, descriptions are one-line docstrings, schema comes from annotations via `schema.py` aliases, returns are `results.py` TypedDicts; `MCPServer` carries title/description/instructions/version.
- Every tool carries all four hints via `runtime.READ_ONLY` (`read_only_hint=True`, `destructive_hint=False`, `idempotent_hint=True`, `open_world_hint=True`); v1 has no write-capable tool.
- Tools/helpers stay synchronous; SDK v2 runs each call on an AnyIO worker thread and one injected client serves the process. No ambient session state: `repo_id`, `revision`, paging and caps travel on every call.
- Raise `ToolError` subclasses for anticipated failures (`runtime.HuggingfaceMcpError(code, message)`); plain `RuntimeError` reaches the model as generic `Error executing tool <name>`.
- `hf_errors` binds args to names, skips `client`, and redacts token/secret/password/passwd/credential/authorization/content keys; messages redact `hf_...` tokens, bearer credentials, URL userinfo and long quoted literals. File contents are never logged; logs stay on stderr.

## Hub / dataset-viewer conventions (detail in `docs/hub-conventions.md`)

- Validation in `client.py`: SDK `repo_id` validator (`HFValidationError` -> `ValueError`); `repo_type` `model|dataset|space`; `revision` <= 256 chars of `[A-Za-z0-9._/-]`, no `..`, leading `/` or `@`; paths reject NUL, backslashes, leading `/`, empty/`.`/`..` segments, `hf://`; collection slugs exactly `owner/slug`; accounts follow the Hub pattern; viewer `config`/`split` length-capped and query-param only.
- `direction` exists in search schemas but is ignored on `huggingface_hub` 2.6 (`client._list` forwards it only if the installed SDK accepts it). Do not document it as functional.
- Paging: `limit` clamped to `HF_MAX_ITEMS`; API list calls get `offset + limit + 1`; `has_more`/`next_offset` reported. `list_repo_refs` paginates branches, tags and pull requests with the same `limit`/`offset` (no `items`); `list_collections` summaries may understate `items_count` (API truncates to 4); `get_collection` returns all.
- File reads: `get_paths_info` size/type, then streamed via `HfFileSystem` at `hf://[datasets/|spaces/]<repo_id>/...` capped at `HF_MAX_FILE_BYTES`; ownerless `repo_id` canonicalized first; envelope echoes caller `repo_id`; NUL byte => `is_binary=true`, empty `text`; UTF-8 with replacement. `whoami` without token returns `authenticated=false` without a Hub call; with token uses `api.whoami(cache=True)` and strips `auth` (token never returned).
- Viewer: `GET {HF_DATASETS_SERVER}/splits|rows|statistics` with `dataset` and `config`/`split`/`offset`/`length` as query params only (never path); `Authorization: Bearer <token>` only when configured; 30 s timeout; status >= 400 raises `ViewerError(status)` for runtime mapping; `get_dataset_rows` clamps `length` to `min(length, 100, HF_MAX_ITEMS)`; rows pass through `json_safe`.

## Testing rules

- No network in unit tests. `tests/fakes.py` provides `FakeHfApi`, `FakeFs`, `FakeHttp`; inject via `runtime.set_client(handle)`, clear with `runtime.set_client(None)`. Fixtures live in test files and `fakes.py` (no `conftest.py`). Per-domain tests call `do_*` helpers directly.
- `tests/test_contracts.py` asserts tool registry matches `EXPECTED_TOOLS` and the README table, `repo_id` required on repo-scoped tools, read-only annotations, one-line descriptions, output schemas, `.env.example` coverage, only `client.py` imports `huggingface_hub`, helpers never read env, and invalid input yields a coded `ToolError`.
- Live checks in `tests/test_integration.py` skip unless `HF_INTEGRATION=1`: anonymous public-Hub reads only; no local Hub to seed, no service container. Evals: `evals/huggingface.xml` (`evals/README.md`). Pass credentials via env, never source.

## Add a new tool (recipe)

1. Put Hub call + validation/mapping in `client.py`; add a `results.py` TypedDict envelope if the result shape is new.
2. Put `do_<tool>(client: ClientHandle, ...)` in the right helper module: validate through the `huggingface_mcp.client` module's helpers (imported as `hf_client`: `hf_client.validate_*`, `hf_client.validate_page(limit, offset, client.settings.max_items)`), set `request_id` from `runtime.get_correlation_id()`. Decorate with `@runtime.hf_errors`.
3. Add a thin `@runtime.mcp.tool(annotations=runtime.READ_ONLY)` wrapper with a one-line docstring; annotate args with `schema.py` aliases and return with a `results.py` TypedDict; pass `runtime.get_client()` to the `do_` helper. Use `READ_ONLY` only for genuinely read-only tools. Do not log in the wrapper: `hf_errors` owns call logging and correlation ID.
4. Require `repo_id: RepoId` on every repo-scoped tool. Only generic repo/file tools take `repo_type`; typed `get_*` tools imply their type. Import new helper modules in `server.py` so tools register.
5. Add a fake-backed helper test in `tests/test_<domain>.py`; update expected tool list/output-schema assertions in `tests/test_contracts.py`.
6. Add one README tool-table row with the exact function name and args. New env var => update `settings.py:load_settings`, `.env.example` and the README configuration table in the same commit.
7. Run `uv run pytest tests/test_contracts.py -q`, then `check:commit`.

## Docs index

| Doc | Trust | Consult when |
| --- | --- | --- |
| `README.md` | Live | Configuring the server, tool list, result envelopes |
| `.env.example` | Live | Adding or renaming an environment variable |
| `pyproject.toml` | Live | Dependencies, scripts, Python version |
| `evals/huggingface.xml` | Live | Evaluation questions and stable answers |
| `docs/hub-conventions.md` | Live | Module/error/validation/mapping/viewer detail |
| `AGENTS.md` | Live | Commands, layout, conventions, verification tiers |

Code and this instruction file win over Live docs; Live docs win over
`README.md` prose where they disagree. If you change a convention, update this
file and `docs/hub-conventions.md` in the same commit.
