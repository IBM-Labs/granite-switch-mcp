# Changelog

## 0.1.0 (2026-12-16)

First release.

- MCP server (stdio and streamable HTTP) with five Granite Switch RAG checks:
  `clarify_query`, `rewrite_query`, `check_answerability`,
  `detect_hallucination` and `generate_citations`, plus server instructions,
  a `grounded_answer` prompt and the `switch://adapters` and
  `switch://system-prompt` resources.
- Works with any OpenAI compatible Granite Switch endpoint
  (`SWITCH_BASE_URL`, `SWITCH_MODEL`, `SWITCH_API_KEY`, `SWITCH_HEADERS`);
  adapter configs from the Hugging Face Hub or a local directory.
- Several models through `SWITCH_MODELS_FILE`, chosen per call (`model`) or
  per session (`X-Switch-Model`).
- Optional server token (`MCP_AUTH_TOKEN`), as `Authorization: Bearer` or
  `X-MCP-Token`.
- Checks page at `/`, REST tools at `/v1/tools/{tool}`, `/adapters`,
  `/health`.
- Every tool is offered as an MCP tool call; the checks page itself calls
  `tools/call` on `/mcp` and shows the MCP request, the MCP response and the
  chat completion sent to Granite Switch.
- Example cards on the page, after the agentic RAG showcase cases.
- Live endpoint check on `/adapters` (`reachable`, `key_rejected`,
  `unreachable`), at most once per `SWITCH_PROBE_INTERVAL` seconds.
- Local by default: binds to `127.0.0.1` and, without a token, accepts only
  localhost `Host` headers (`SWITCH_ALLOWED_HOSTS`).
- Dockerfile that also runs as a Hugging Face Docker Space; tutorial;
  examples; mock endpoint and endpoint check scripts.
