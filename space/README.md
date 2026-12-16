---
title: Granite Switch MCP
emoji: 🔀
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Granite Switch RAG checks as MCP tools
---

# Granite Switch MCP

An MCP server that exposes the Granite Switch RAG checks (query
clarification, query rewrite, answerability, hallucination detection and
citations) as tools, with a page for trying them by hand.

- MCP endpoint (streamable HTTP): `https://<owner>-<space>.hf.space/mcp`
- Checks page: the Space's App tab
- REST API: `/docs`

## Settings

Set these under Settings, Variables and secrets:

| Name | Kind | Value |
|---|---|---|
| `SWITCH_BASE_URL` | variable | the OpenAI compatible Granite Switch endpoint, for example `https://<endpoint>/v1` |
| `SWITCH_MODEL` | variable | the model name the endpoint serves (default `ibm-granite/granite-switch-4.1-8b-preview`) |
| `SWITCH_API_KEY` | secret | the endpoint's key, if it needs one |
| `MCP_AUTH_TOKEN` | secret | recommended: callers must send `Authorization: Bearer <token>` |

The endpoint must be reachable from the Space. See `docs/tutorial.md` in the
source repository for the full guide.
