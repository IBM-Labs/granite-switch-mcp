# Guide for coding agents

Read this before changing the code, and read `docs/tutorial.md` for how the server is meant to be run.

## Layout

| path | what |
|---|---|
| `src/granite_switch_mcp/server.py` | the MCP server: the five check tools, the instructions, the `grounded_answer` prompt, the `switch://` resources |
| `src/granite_switch_mcp/api.py` | the HTTP app: `/mcp`, the REST tools under `/v1/tools`, the page, `/adapters`, `/health` |
| `src/granite_switch_mcp/core.py` | `run_tool`, shared by MCP, REST and the `call` command |
| `src/granite_switch_mcp/tools/` | one module per tool: its adapter, inputs, prompt guidance and next step |
| `src/granite_switch_mcp/verdicts/` | turn each adapter's output into the tool's verdict |
| `src/granite_switch_mcp/backends/` | `mellea_switch.py` (the real endpoint, through Mellea) and `fake.py` (no network) |
| `src/granite_switch_mcp/switch_models.py` | the models a caller can choose, and where their adapter configs come from |
| `src/granite_switch_mcp/config.py`, `auth.py` | settings from the environment, and the optional server token |
| `src/granite_switch_mcp/static/index.html` | the checks page: one self contained file, no build step |
| `scripts/` | the mock endpoint, the endpoint check, the public content check |
| `examples/` | an MCP client and a minimal agent |

## Setup and checks

- `uv sync` builds the environment.
- `uv run pytest` runs every test, offline: the fake backend, the mock endpoint and the adapter configs in `tests/fixtures/`.
- `uv run ruff check src scripts examples tests` lints.
- `scripts/check_public.sh` (also run by the tests) fails on personal paths; maintainers point `CHECK_PUBLIC_PATTERNS_FILE` at their own list of private names, kept outside the repository.
- `scripts/check_endpoint.py` runs every check against a real endpoint; use it after changing the backend.

## Rules the code relies on

- **No content in logs.** Log lines carry the tool, adapter, status, latency and sizes only, never the conversation, documents or response. Error messages never echo input text.
- **Keys stay on the server.** `SWITCH_API_KEY`, `SWITCH_HEADERS` and the endpoint URL never appear in a response, `/adapters`, `/health`, a log line or an error message. Name the setting, not its value. Settings that hold keys use `repr=False`.
- **One request path.** MCP, REST and `call` all go through `core.run_tool`; add behavior there, not in a transport.
- **The adapter configs decide which checks run.** Every tool is listed, but a check runs on a model only when its `adapter_index.json` has the adapter; otherwise the call fails naming the models that have it. Do not hard code model names.
- **Mellea is pinned** (`mellea[switch]` in `pyproject.toml`); its adapter formats change between releases, so upgrade it on purpose and rerun `scripts/check_endpoint.py`.
- **stdout belongs to MCP under stdio.** Never print; log through `logging`, which `logging_setup` sends to stderr.
- **Nothing site specific.** No host names, user names, absolute paths or internal service names in the repository; endpoints and keys come from the environment.

## Conventions

- Every source file starts with the SPDX header (`Copyright IBM Corp. 2026`, `SPDX-License-Identifier: Apache-2.0`); see `CONTRIBUTING.md`.
- Commits are signed off (`git commit -s`); the DCO check refuses a pull request without it.
- Comments and docstrings say what the code does and why, in plain formal English. No dates or history; that belongs in commit messages.
- No em or en dashes and no arrows in prose; no hyphenated compound modifiers.
- Bump `VERSION` for every release and add a `CHANGELOG.md` entry.

## Where to change things

| to | change |
|---|---|
| add a check tool | a module in `tools/`, a verdict in `verdicts/`, its result model in `models.py`, the registry in `tools/__init__.py`, the page's `TOOLS` list, and tests |
| change what the agent is told | the tool's spec in `tools/`, or `guidance/` for the server instructions |
| support another endpoint's auth | `SWITCH_HEADERS` or `headers_env` already cover custom headers; change `backends/mellea_switch.py` only if that is not enough |
| add a setting | `config.py`, the tutorial's settings table, and a test |
