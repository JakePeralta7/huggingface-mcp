# Hub, runtime and dataset-viewer conventions

Detailed reference moved out of `AGENTS.md` to keep the always-loaded
instruction file small. `AGENTS.md` holds the load-bearing summary and
verification tiers; this file holds the full behavior contracts below. Update
both when a convention changes.

## Module layout (detail)

- `src/huggingface_mcp/settings.py`: `load_settings(env)` -> frozen `Settings`.
  Settings are read from the environment exactly once, here; helper modules
  never touch `os.environ`. `Settings` is frozen and `token` uses
  `field(repr=False)`.
- `src/huggingface_mcp/server.py`: thin entrypoint wiring `load_settings()` ->
  `create_client` -> stderr logging -> `runtime.mcp.run(transport="stdio")`.
  Importing this module registers every tool (it imports the helper modules).
  A dedicated `_CorrelationFilter` gives third-party log records the current
  correlation ID (or `init`).
- `src/huggingface_mcp/runtime.py`: the single `MCPServer`, injected client
  handle (`set_client`/`get_client`), `ContextVar` correlation ID,
  `HuggingfaceMcpError`, `READ_ONLY` `ToolAnnotations`, and the `hf_errors`
  decorator. Helpers import this module; it imports no helpers and never
  imports `huggingface_hub`, so there is no cycle. `get_client()` fails closed
  with `CONFIG_ERROR` when no client was wired.
- `src/huggingface_mcp/client.py`: the ONLY module that imports
  `huggingface_hub`. It owns argument validation, JSON-safe mapping,
  pagination, the Hub API calls, the file reads, and the dataset-viewer HTTP
  calls. `ClientHandle` bundles `api`, `fs`, `http` (all `repr=False`) and
  `settings`.
- `src/huggingface_mcp/schema.py`: shared `Annotated` argument aliases used by
  the tool wrappers (descriptions, length/range constraints).
- `src/huggingface_mcp/results.py`: TypedDict result envelopes. Returning these
  (not `dict[str, Any]`) gives the SDK a real `outputSchema` and validates
  `structuredContent`.
- `src/huggingface_mcp/helpers/`: one module per domain: `users` (`whoami`,
  `get_user`, `list_org_members`), `models` (`search_models`, `get_model`),
  `datasets` (`search_datasets`, `get_dataset`), `spaces` (`search_spaces`,
  `get_space`), `repos` (`list_repo_files`, `list_repo_commits`,
  `list_repo_refs`), `files` (`read_repo_file`), `collections`
  (`list_collections`, `get_collection`), and `viewer`
  (`list_dataset_splits`, `get_dataset_rows`, `get_dataset_statistics`). Each
  has plain synchronous `do_*` helpers where there is a separate wrapper, plus
  thin `@mcp.tool` registrations. `_repo_tools.py` shares the model/dataset/
  Space search and detail flow. Tests call the helpers directly with a fake
  client handle (`do_*` helpers take `client` first).
- Entrypoint: `python -m huggingface_mcp` -> `__main__.py` -> `server.main()`.
- `repo_id` is NEVER global state. There is no repository environment variable,
  and every repository-scoped tool requires a `repo_id` argument.

## Config / env conventions (detail)

- `.env.example` is the canonical list. `load_settings(env)` accepts a mapping
  so tests do not monkeypatch `os.environ`.
- All five variables are optional: `HF_TOKEN` (empty = anonymous; the client
  is built with `token=False` when it is unset, so a token saved by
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
  global timeout constructor argument; the dataset-viewer HTTP calls use a
  fixed 30 s timeout.
- `tests/test_contracts.py` scans source for env read sites with literal keys
  (plus `HF_` tokens for indirect reads) and fails on a variable missing from
  `.env.example`. Helper modules never read the environment.

## mcp SDK v2 pitfalls (detail)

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
- Do not log in the tool wrapper: `hf_errors` owns call logging and the
  correlation ID.

## Error mapping (`runtime.py`)

`runtime.py` classifies failures by exception class name and HTTP status
without importing the driver:

- `GatedRepoError` -> `GATED`
- `RepositoryNotFoundError`, `FileNotFoundError`, `EntryNotFoundError`,
  `RevisionNotFoundError`, `RemoteEntryNotFoundError` -> `NOT_FOUND`
- `DisabledRepoError` -> `FORBIDDEN`
- `LocalTokenNotFoundError` -> `UNAUTHORIZED`
- `EgressLimitError` -> `RATE_LIMITED`
- HTTP 400/401/403/404/429 ->
  `INVALID_INPUT`/`UNAUTHORIZED`/`FORBIDDEN`/`NOT_FOUND`/`RATE_LIMITED`
- `ValueError` -> `INVALID_INPUT`
- everything else (including 5xx and `OfflineModeIsEnabled`) -> `HUB_ERROR`
- a missing client -> `CONFIG_ERROR`

`hf_errors` logs `tool_call_start`/`tool_call_end`/`tool_call_error` with the
correlation ID and safe argument summaries, and re-raises
`HuggingfaceMcpError`/`ToolError` unchanged. `_safe_args` skips `client` and
redacts keys matching token/secret/password/passwd/credential/authorization/
content. `_safe_message` redacts `hf_...` tokens, bearer credentials, URL
userinfo, `secret=...` values and quoted literals longer than 40 chars, then
truncates to 300 chars. File contents are never logged; logs stay on stderr.

## Client creation (`client.py`)

`create_client` builds `HfApi` and `HfFileSystem` with
`token=settings.token or False` and the configured endpoint, plus an HTTP
session from `huggingface_hub.utils.get_session()` for the dataset viewer.

## Validation (`client.py`)

- `repo_id` delegates to the SDK validator (`HFValidationError` becomes
  `ValueError`).
- `repo_type` is `model|dataset|space`.
- `revision` (optional) is non-empty, <= 256 chars of `[A-Za-z0-9._/-]` with no
  `..`, leading `/` or `@`.
- In-repo `path` (optional) is non-empty, <= 1024 chars, and rejects NUL
  bytes, backslashes, a leading `/`, empty/`.`/`..` segments and any `hf://`
  prefix (case-insensitive).
- Account names follow the Hub pattern: non-empty, <= 128 chars,
  `[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?`, no `..` and no `--`.
- Collection slugs are exactly `owner/slug`: non-empty, <= 256 chars, one `/`,
  owner validated as an account, collection part `[A-Za-z0-9._-]+`, not `.` or
  `..`, no `..`, and no leading/trailing `.` or `-`.
- Viewer `config`/`split` are non-empty, <= 256 chars, with no control
  characters, and are sent as query parameters only.
- `validate_page` requires integer `limit >= 1` and `offset >= 0` (bools are
  rejected) and clamps `limit` to `HF_MAX_ITEMS`.
- `validate_max_bytes` requires an integer >= 1 (or `None` -> default) and
  clamps to `HF_MAX_FILE_BYTES`.

## Pagination and mapping (`client.py`)

- `page()` pulls `offset + limit + 1` items locally and reports
  `has_more`/`next_offset`; API list calls receive `limit=offset + limit + 1`
  where the SDK supports it. `limit` is clamped to `HF_MAX_ITEMS`.
  `list_repo_refs` paginates each of branches, tags and pull requests with the
  same `limit`/`offset` (envelope: `has_more`, `next_offset`; no `items`).
  `list_collections` items arrive truncated to 4 per collection from the API,
  so `items_count` in a summary can understate the full collection;
  `get_collection` returns all items.
- The search tools' `direction` parameter exists in the schema but is ignored
  on `huggingface_hub` 2.6: the list methods accept `sort` but no `direction`.
  `client._list` forwards a mapped direction (`asc` -> 1, `desc` -> -1) only
  when the installed SDK's signature actually accepts it. Do not document it as
  functional.
- JSON-safe mapping (`client.json_safe`): datetimes/dates -> ISO 8601, enums
  -> their values, non-finite floats -> `None`, long strings truncated (default
  2000 chars); tag lists are capped at 100, `card_data` is `{}` when absent,
  and `files_count` is `len(siblings)` when available else `None`.
  Tree/commits/refs/users/collections entries are mapped defensively with
  `getattr` (a class-name check distinguishes `RepoFolder` from `RepoFile`).
  `whoami` fields drop the `auth` section.
- File reads: `get_paths_info` resolves size/type first, then the file is
  streamed through `HfFileSystem` at an internally built
  `hf://[datasets/|spaces/]<repo_id>/...` URI and read capped at
  `HF_MAX_FILE_BYTES` (`max_bytes` clamped to it). An ownerless `repo_id` (no
  `/`) is first canonicalized via the typed info call
  (`client.canonical_repo_id`) because `HfFileSystem` would otherwise absorb
  the first path segment into the repo ID; ownerful IDs skip the extra call, an
  info result without a usable `id` falls back to the supplied ID, and the
  result envelope still echoes the caller-supplied `repo_id`. Binary content
  (NUL byte) is returned as `is_binary=true` with empty `text`; text is decoded
  UTF-8 with replacement.
- Identity: `whoami` without a configured token returns `authenticated=false`
  without calling the Hub; with a token it calls `api.whoami(cache=True)` (the
  endpoint is rate-limited) and strips the `auth` section, so the token itself
  is never returned.
- Dataset viewer: `GET {HF_DATASETS_SERVER}/splits|rows|statistics` with
  `dataset` and the `config`/`split`/`offset`/`length` as query parameters —
  never interpolated into the URL path. `Authorization: Bearer <token>` is sent
  only when a token is configured; timeout is 30 s; status >= 400 raises
  `ViewerError(status)` for the runtime to map. `get_dataset_rows` clamps
  `length` to `min(length, 100, HF_MAX_ITEMS)`; row cells pass through
  `json_safe`.

## Contract checks (`tests/test_contracts.py`)

For reference, the structural contract suite asserts:

- registered tools match `EXPECTED_TOOLS` and the README tool table;
- every repo-scoped tool requires `repo_id`, non-repo-scoped tools do not;
- every tool has read-only annotations (`read_only_hint=True`,
  `destructive_hint=False`, `idempotent_hint=True`, `open_world_hint=True`),
  a one-line description and an `outputSchema`;
- every env var read in `src` is documented in `.env.example`;
- only `client.py` imports `huggingface_hub`;
- helpers do not read the environment;
- every `do_*` helper takes the injected client first (never calls
  `get_client()`); sampled tool wrappers in `TOOL_DELEGATIONS` delegate to the
  matching `do_*` with defaults intact;
- invalid input is rejected with `INVALID_INPUT` before any client call, and an
  invalid `repo_id` surfaces a coded `ToolError`.

## Testing and live tier

- No network calls in unit tests. `tests/fakes.py` provides `FakeHfApi`
  (records calls, returns configured info/list objects), `FakeFs` (in-memory
  path -> bytes) and `FakeHttp` (canned viewer JSON). Inject via
  `runtime.set_client(handle)` and clear with `runtime.set_client(None)`.
  Per-domain tests call the `do_*` helpers directly.
- Fixtures live in the test files and `tests/fakes.py` (no `conftest.py`).
- Live checks live in `tests/test_integration.py` and are skipped unless
  `HF_INTEGRATION=1`: anonymous public-Hub reads only (a model lookup, a file
  listing, a small file read, a small search, dataset-viewer splits/rows for
  `nyu-mll/glue` `cola`/`train`, and unauthenticated `whoami`). There is no
  local Hub to seed, so no service container. The evaluation set is
  `evals/huggingface.xml`.
- Pass live credentials via env, never in source.
