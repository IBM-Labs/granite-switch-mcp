# Granite Switch MCP

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

An [MCP](https://modelcontextprotocol.io) server that turns a
[Granite Switch](https://huggingface.co/ibm-granite/granite-switch-4.1-8b-preview)
endpoint into RAG check tools for any agent, with a web page for trying them.

**Bring your own retrieval.** This server has no documents and does no search.
Your agent retrieves with its own tool (a vector store, a search API, a
database) and passes the documents to each check. See
[Bring your own retrieval](docs/tutorial.md#bring-your-own-retrieval).

| Tool | What it checks |
|---|---|
| `clarify_query` | whether the user's question is too ambiguous to answer, and what to ask |
| `rewrite_query` | the question as a self contained retrieval query |
| `check_answerability` | whether the retrieved documents answer the question |
| `detect_hallucination` | which sentences of a draft answer the documents do not support |
| `generate_citations` | which document passage backs each sentence |

The server wraps any OpenAI compatible endpoint that serves a Granite Switch
model (vLLM or a hosted endpoint).

This is an IBM Labs project: it is experimental and provided as is, without
warranties or guarantees. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Quick start

```bash
uv sync
export SWITCH_BASE_URL=http://localhost:8000/v1      # your Granite Switch endpoint
uv run granite-switch-mcp serve --transport http      # page at http://localhost:7860, MCP at /mcp
```

No GPU yet? Try it against the bundled mock endpoint, fully offline:

```bash
export SWITCH_ADAPTER_SOURCE=tests/fixtures/adapters-8b-preview
uv run python scripts/mock_switch_endpoint.py --port 8199 --auth none &
SWITCH_BASE_URL=http://127.0.0.1:8199/v1 uv run granite-switch-mcp serve --transport http
```

Connect Claude Code:

```bash
claude mcp add --transport http granite-switch http://localhost:7860/mcp
```

Or run it in Docker:

```bash
docker build -t granite-switch-mcp .
docker run --rm -p 7860:7860 -e SWITCH_BASE_URL=http://host.docker.internal:8000/v1 granite-switch-mcp
```

## Documentation

[`docs/tutorial.md`](docs/tutorial.md) covers serving Granite Switch with
vLLM, the settings, Docker, connecting MCP clients (Claude Code, stdio
clients, Python), deploying to a Hugging Face Space, security and
troubleshooting.

Examples: [`examples/mcp_client.py`](examples/mcp_client.py) calls every
check; [`examples/agent_loop.py`](examples/agent_loop.py) is a minimal RAG
agent that uses them.

## Development

```bash
uv run pytest
```

The tests run offline, against the fake backend and the mock endpoint.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md); commits are signed off (DCO). Coding agents should read
[AGENTS.md](AGENTS.md) first.

## License

Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The Granite Switch models are released
under Apache 2.0 by their publisher.
