# AGENTS.md

## Purpose

An MCP server (stdio) for the Hugging Face Hub (read-only search and repository, file, user, collection and dataset-viewer tools). The repository is a required argument on every repository-scoped tool call; see `README.md`.

## Commands and verification tiers

- Install: `uv sync --group dev` (Python >= 3.14; creates `.venv`).
- `check` (edit loop): `uv run ruff check .` then `uv run ruff format --check .`
  (format with `uv run ruff format .`).
- `check:commit`: `uv run ruff check .` then `uv run ruff format --check .` then
  `uv run mypy src` then `uv run pytest -q`.
- `check:full`: same as `check:commit` (CI runs the Python 3.14 and 3.15 matrix).
- Narrow loop: `uv run pytest tests/test_contracts.py -q` after changing a tool
  signature, env var, or module boundary.
- Run the server: `uv run python -m huggingface_mcp`. With `HF_TOKEN` unset it
  starts anonymously and `whoami` reports `authenticated=false`. Logs go to
  stderr; stdout is MCP stdio only.
- Build image: `docker build -t huggingface-mcp:dev .`.
- Live tier: `$env:HF_INTEGRATION = "1"; uv run pytest -q -m integration`
  (anonymous public-Hub reads; needs network, no service container).
- mypy configuration lives in `pyproject.toml` (`[tool.mypy]`); install deps
  (`uv sync --group dev`) before trusting editor "import could not be
  resolved" diagnostics.
- The dev shell is Windows PowerShell: prefer temp `.py` files over inline
  `python -c "..."` to avoid quoting problems.

## Layout / architecture

This repo follows the conventions of `clickhouse-mcp` with the Hub mapping:
`repo_id` plays the role of `database`, and typed Hub operations replace the
single `execute_sql` tool.

- `src/huggingface_mcp/settings.py`: `load_settings(env)` -> frozen `Settings`.
  Settings are read from the environment exactly once, here; helper modules
  never touch `os.environ`.
- `src/huggingface_mcp/server.py`: thin entrypoint wiring `load_settings()` ->
  `create_client` -> stderr logging -> `runtime.mcp.run(transport="stdio")`.
  Importing this module registers every tool (it imports the helper modules).
- `src/huggingface_mcp/runtime.py`: the single `MCPServer`, injected client
  handle, `ContextVar` correlation ID, `HuggingfaceMcpError`, and the
  `hf_errors` decorator. Helpers import this module; it imports no helpers and
  never imports `huggingface_hub`, so there is no cycle.
- `src/huggingface_mcp/client.py`: the ONLY module that imports
  `huggingface_hub`. It owns argument validation, JSON-safe mapping,
  pagination, the Hub API calls, the file reads, and the dataset-viewer HTTP
  calls.
- `src/huggingface_mcp/schema.py`: shared `Annotated` argument aliases used by
  the tool wrappers (descriptions, length/range constraints).
- `src/huggingface_mcp/results.py`: TypedDict result envelopes. Returning these
  (not `dict[str, Any]`) gives the SDK a real `outputSchema` and validates
  `structuredContent`.
- `src/huggingface_mcp/helpers/` — one module per domain: `users`
  (`whoami`, `get_user`, `list_org_members`), `models` (`search_models`,
  `get_model`), `datasets` (`search_datasets`, `get_dataset`), `spaces`
  (`search_spaces`, `get_space`), `repos` (`list_repo_files`,
  `list_repo_commits`, `list_repo_refs`), `files` (`read_repo_file`),
  `collections` (`list_collections`, `get_collection`), and `viewer`
  (`list_dataset_splits`, `get_dataset_rows`, `get_dataset_statistics`). Each
  has plain synchronous `do_*` helpers where there is a separate wrapper, plus
  thin `@mcp.tool` registrations. Tests call the helpers directly with a fake
  client handle.
- Entrypoint: `python -m huggingface_mcp` -> `__main__.py` -> `server.main()`.
- `repo_id` is NEVER global state. There is no repository environment variable,
  and every repository-scoped tool requires a `repo_id` argument.

## Config / env conventions

- `.env.example` is the canonical list. `load_settings(env)` accepts a mapping
  so tests do not monkeypatch `os.environ`.
- All five variables are optional: `HF_TOKEN` (empty = anonymous; the client is
  built with `token=False` when it is unset, so a token saved by
  `hf auth login` is not picked up implicitly), `HF_ENDPOINT`
  (`https://huggingface.co`), `HF_DATASETS_SERVER`
  (`https://datasets-server.huggingface.co`), `HF_MAX_ITEMS` (`100`),
  `HF_MAX_FILE_BYTES` (`65536`).
- `HF_ENDPOINT` and `HF_DATASETS_SERVER` must be `http(s)://` URLs; a trailing
  slash is stripped. `HF_MAX_ITEMS` and `HF_MAX_FILE_BYTES` must be integers
  >= 1. Invalid values raise `RuntimeError` at startup. There is no boolean
  setting in v1. `Settings` is frozen and `token` uses `field(repr=False)`.
- Inherited from `huggingface_hub` and documented in the README but NOT read by
  our code: `HF_HOME`, `HF_HUB_ETAG_TIMEOUT`, `HF_HUB_DOWNLOAD_TIMEOUT`,
  `HF_HUB_OFFLINE`. There is deliberately no `HF_TIMEOUT`: `HfApi` has no
  global timeout constructor argument.
- `tests/test_contracts.py` scans source for env read sites with literal keys
  (plus `HF_` tokens for indirect reads) and fails on a variable missing from
  `.env.example`. Helper modules never read the environment.

## mcp SDK v2 pitfalls

- Import is `from mcp.server import MCPServer`; `FastMCP` was removed in v2.
- Tool names are function names; descriptions come from docstrings (one line
  each); argument schemas come from annotations. Use the `schema.py` aliases so
  parameters carry descriptions and constraints.
- Return a TypedDict from `results.py`; the SDK publishes `outputSchema` and
  validates `structuredContent`. `MCPServer` carries title, description,
  instructions and version.
- Set all four annotation hints. Every tool here is `runtime.READ_ONLY`
  (`read_only_hint=True`, `destructive_hint=False`, `idempotent_hint=True`,
  `open_world_hint=True`); there is no write-capable tool in v1.
- Tools and helpers stay synchronous. SDK v2 runs each call on an AnyIO worker
  thread, so one injected client handle serves the process. Nothing relies on
  ambient session state: `repo_id`, `revision`, paging and caps travel on every
  call.
- Raise `ToolError` subclasses for anticipated failures. A plain `RuntimeError`
  reaches the model as a generic `Error executing tool <name>`; use
  `runtime.HuggingfaceMcpError(code, message)` instead.
- `hf_errors` binds call arguments to parameter names before logging, skips the
  client, and redacts keys matching
  token/secret/password/passwd/credential/authorization/content. Driver
  messages redact `hf_...` tokens, bearer credentials, URL userinfo and long
  quoted literals. File contents are never logged; logs stay on stderr.

## huggingface_hub / dataset-viewer conventions

- `huggingface_hub` is imported only in `client.py`. `runtime.py` classifies
  failures by exception class name and HTTP status without importing the
  driver: `GatedRepoError` -> `GATED`; `RepositoryNotFoundError`,
  `FileNotFoundError`, `EntryNotFoundError`, `RevisionNotFoundError`,
  `RemoteEntryNotFoundError` -> `NOT_FOUND`; `DisabledRepoError` -> `FORBIDDEN`;
  `LocalTokenNotFoundError` -> `UNAUTHORIZED`; `EgressLimitError` ->
  `RATE_LIMITED`; HTTP 400/401/403/404/429 ->
  `INVALID_INPUT`/`UNAUTHORIZED`/`FORBIDDEN`/`NOT_FOUND`/`RATE_LIMITED`;
  everything else (including 5xx and `OfflineModeIsEnabled`) -> `HUB_ERROR`;
  a missing client -> `CONFIG_ERROR`.
- `create_client` builds `HfApi` and `HfFileSystem` with
  `token=settings.token or False` and the configured endpoint, plus an HTTP
  session from `huggingface_hub.utils.get_session()` for the dataset viewer.
- The search tools' `direction` parameter exists in the schema but is ignored
  on `huggingface_hub` 2.6: the list methods accept `sort` but no `direction`.
  `client._list` forwards a mapped direction only when the installed SDK's
  signature actually accepts it. Do not document it as functional.
- Validation lives in `client.py`: `repo_id` delegates to the SDK validator
  (`HFValidationError` becomes `ValueError`); `repo_type` is
  `model|dataset|space`; `revision` is <= 256 chars of `[A-Za-z0-9._/-]` with
  no `..`, leading `/` or `@`; in-repo paths reject NUL, backslashes, a leading
  `/`, empty/`.`/`..` segments and any `hf://` prefix; collection slugs are
  exactly `owner/slug`; account names follow the Hub pattern; viewer
  `config`/`split` are length-capped and sent as query parameters only.
- Pagination: `page()` pulls `offset + limit + 1` items locally and reports
  `has_more`/`next_offset`; API list calls receive
  `limit=offset + limit + 1` where the SDK supports it. `limit` is clamped to
  `HF_MAX_ITEMS`. `list_repo_refs` paginates each of branches, tags and pull
  requests with the same `limit`/`offset` (envelope: `has_more`,
  `next_offset`). `list_collections` items arrive truncated to 4 per
  collection from the API, so `items_count` in a summary can understate the
  full collection; `get_collection` returns all items.
- JSON-safe mapping (`client.json_safe`): datetimes/dates -> ISO 8601, enums ->
  their values, non-finite floats -> `None`, long strings truncated; tag lists
  are capped, `card_data` is `{}` when absent, and `files_count` is
  `len(siblings)` when available else `None`. Tree/commits/refs/users/
  collections entries are mapped defensively with `getattr` (a class-name check
  distinguishes `RepoFolder` from `RepoFile`).
- File reads: `get_paths_info` resolves size/type first, then the file is
  streamed through `HfFileSystem` at an internally built
  `hf://[datasets/|spaces/]<repo_id>/...` URI and read capped at
  `HF_MAX_FILE_BYTES` (`max_bytes` clamped to it). An ownerless `repo_id`
  (no `/`) is first canonicalized via the typed info call
  (`client.canonical_repo_id`) because `HfFileSystem` would otherwise absorb
  the first path segment into the repo ID; ownerful IDs skip the extra call,
  an info result without a usable `id` falls back to the supplied ID, and
  the result envelope still echoes the caller-supplied `repo_id`. Binary
  content (NUL byte) is returned as `is_binary=true` with empty `text`;
  text is decoded UTF-8 with replacement.
- Identity: `whoami` without a configured token returns
  `authenticated=false` without calling the Hub; with a token it calls
  `api.whoami(cache=True)` (the endpoint is rate-limited) and strips the
  `auth` section, so the token itself is never returned.
- Dataset viewer: `GET {HF_DATASETS_SERVER}/splits|rows|statistics` with
  `dataset` and the `config`/`split`/`offset`/`length` as query parameters —
  never interpolated into the URL path. `Authorization: Bearer <token>` is sent
  only when a token is configured; timeout is 30 s; status >= 400 raises
  `ViewerError(status)` for the runtime to map. `get_dataset_rows` clamps
  `length` to `min(length, 100, HF_MAX_ITEMS)`; row cells pass through
  `json_safe`.

## Testing rules

- No network calls in unit tests. `tests/fakes.py` provides `FakeHfApi`
  (records calls, returns configured info/list objects), `FakeFs` (in-memory
  path -> bytes) and `FakeHttp` (canned viewer JSON). Inject via
  `runtime.set_client(handle)` and clear with `runtime.set_client(None)`.
  Per-domain tests call the `do_*` helpers directly.
- Fixtures live in the test files and `tests/fakes.py` (no `conftest.py`).
- `tests/test_contracts.py` introspects `runtime.mcp.list_tools()` and asserts
  the registered tools match `EXPECTED_TOOLS` and the README table, every
  repo-scoped tool requires `repo_id`, annotations are read-only, every tool
  has a one-line description and an output schema, every env var read in `src`
  is in `.env.example`, only `client.py` imports `huggingface_hub`, helpers do
  not read the environment, and an invalid `repo_id` surfaces a coded
  `ToolError`.
- Live checks live in `tests/test_integration.py` and are skipped unless
  `HF_INTEGRATION=1`: anonymous public-Hub reads only (a model lookup, a file
  listing, a small file read, a small search, dataset-viewer splits/rows for
  `nyu-mll/glue` `cola`/`train`, and unauthenticated `whoami`). There is no
  local Hub to seed, so no service container. The evaluation set is
  `evals/huggingface.xml`.
- Pass live credentials via env, never in source.

## Add a new tool (recipe)

1. Put the Hub call and any validation/mapping in `client.py` (the only module
   that imports `huggingface_hub`), and extend `results.py` with a TypedDict
   envelope if the result shape is new.
2. Put `do_<tool>(...)` in the right helper module: fetch the handle with
   `runtime.get_client()`, validate arguments through `client.validate_*`,
   clamp paging with `client.validate_page`, and set `request_id` from
   `runtime.get_correlation_id()`. Decorate with `@runtime.hf_errors`.
3. Add a thin `@runtime.mcp.tool(annotations=runtime.READ_ONLY)` wrapper with a
   one-line docstring; annotate arguments with the `schema.py` aliases and the
   return with a `results.py` TypedDict. Use `READ_ONLY` only for genuinely
   read-only tools. Do not log in the wrapper: `hf_errors` owns call logging
   and the correlation ID.
4. Require `repo_id: RepoId` on every repo-scoped tool. Only the generic
   repo/file tools take `repo_type`; the typed `get_*` tools imply their type.
   If you add a new helper module, import it in `server.py` so the tool
   registers.
5. Add a helper test with the fakes in `tests/test_<domain>.py`, and update the
   expected tool list/output-schema assertions in `tests/test_contracts.py`.
6. Add one README tool-table row with the exact function name and args. If the
   tool reads a new environment variable, add it in `settings.py:load_settings`,
   `.env.example` and the README configuration table in the same commit.
7. Run `uv run pytest tests/test_contracts.py -q`, then `check:commit`.

## Docs index

| Doc | Trust | Consult when |
| --- | --- | --- |
| `README.md` | Live | Configuring the server, tool list, result envelopes |
| `.env.example` | Live | Adding or renaming an environment variable |
| `pyproject.toml` | Live | Dependencies, scripts, Python version |
| `evals/huggingface.xml` | Live | Evaluation questions and stable answers |
| `AGENTS.md` | Live | Commands, layout, conventions, verification tiers |

Code and this instruction file win over Live docs; Live docs win over
`README.md` prose where they disagree. If you change a convention, change this
file in the same commit.
