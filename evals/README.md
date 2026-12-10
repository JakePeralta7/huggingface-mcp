# Evaluations

`huggingface.xml` contains ten read-only questions over fixed public
repositories on the Hugging Face Hub. There is no local fixture to seed: the
questions run against the public Hub, so they need network access. Run the MCP
server anonymously (no token) against the default endpoints:

```powershell
$env:HF_TOKEN = ""
uv run python -m huggingface_mcp
```

Use the evaluation runner from the MCP builder skill, or answer the questions
manually with `get_model`, `get_dataset`, `get_space`,
`list_dataset_splits`, `get_dataset_rows`, `read_repo_file` and
`list_repo_refs`. Every answer is a single exact string and was verified live
against the public Hub on 2026-12-10 using this server's own tools in
anonymous mode.

The questions deliberately avoid anything that changes over time — no download
counts, likes, file counts or statistics that drift. They cover only stable
facts of long-lived public repositories: model pipeline tags, library names
and licenses, dataset task categories and viewer configuration/split names,
a Space SDK, one frozen viewer row, a model `config.json` value, and a
repository's only branch. If the Hub rate-limits a run (HTTP 429), wait and
rerun it rather than changing an answer.
