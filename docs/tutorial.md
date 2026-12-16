# Hosting Granite Switch as an MCP server

This tutorial takes you from a Granite Switch model to an MCP server that any
MCP client (Claude Code, Claude Desktop, an agent framework or your own code)
can call. It covers:

1. [What the server does](#1-what-the-server-does)
2. [Serving Granite Switch](#2-serving-granite-switch)
3. [Running the MCP server](#3-running-the-mcp-server)
4. [Running it in Docker](#4-running-it-in-docker)
5. [Connecting a client](#5-connecting-a-client)
6. [Deploying to a Hugging Face Space](#6-deploying-to-a-hugging-face-space)
7. [Security notes](#7-security-notes)
8. [Troubleshooting](#8-troubleshooting)

## 1. What the server does

[Granite Switch](https://huggingface.co/ibm-granite/granite-switch-4.1-8b-preview)
is a Granite model with built in adapters. One request selects one adapter
through `chat_template_kwargs.adapter_name`; without it you get the base model.
The RAG adapters check the steps of a retrieval augmented answer, and this
server exposes each one as an MCP tool:

| Tool | Adapter | Question it answers |
|---|---|---|
| `clarify_query` | `query_clarification` | Is the user's question too ambiguous to answer? If so, what should we ask? |
| `rewrite_query` | `query_rewrite` | What is the question as a self contained query for retrieval? |
| `check_answerability` | `answerability` | Do the retrieved documents answer the question? |
| `detect_hallucination` | `hallucination_detection` | Which sentences of a draft answer the documents do not support? |
| `generate_citations` | `citations` | Which document passage backs each sentence of the answer? |

Each tool returns a structured verdict, a one line summary and a next step
for the agent. The server also serves its instructions (the order to call the
checks in), a `grounded_answer` prompt, and two resources:
`switch://adapters` (models and adapters) and `switch://system-prompt`.

The server has no documents of its own. Your agent retrieves with its own
tool and passes the documents to the checks as `{doc_id, text}` items.

### Bring your own retrieval

MCP does not require a server to hold documents: a server may offer tools,
resources and prompts in any mix, and this one offers check tools, two
resources and a prompt. The checks judge documents rather than find them, so
the server works with whatever retrieval you already have: a vector store, a
search API, or another MCP server for search. An agent connected to both
calls retrieval, then the checks, in the order the server's instructions
give. `examples/agent_loop.py` shows the pattern with a toy retrieval tool.

```mermaid
flowchart LR
  client["MCP client or agent"] -- "MCP (stdio or streamable HTTP)" --> server["granite-switch-mcp"]
  client -- "its own retrieval" --> docs[("your documents")]
  server -- "OpenAI compatible chat completions\nwith adapter_name" --> switch["Granite Switch endpoint\n(vLLM or a hosted endpoint)"]
```

The server calls the endpoint through
[Mellea](https://github.com/generative-computing/mellea), which formats each
adapter's input and parses its output, using the adapter configs
(`adapter_index.json` and `io_configs/`) published with each Granite Switch
model.

## 2. Serving Granite Switch

Any OpenAI compatible endpoint that serves a Granite Switch model and passes
`chat_template_kwargs` through to the chat template works. To serve one
yourself with vLLM (a GPU is required), follow the model card:

```bash
git clone https://github.com/generative-computing/granite-switch.git
cd granite-switch
pip install -e ".[vllm]"          # vLLM >= 0.26.0, < 0.33.0

python -m vllm.entrypoints.openai.api_server \
  --model ibm-granite/granite-switch-4.1-8b-preview \
  --port 8000
```

The supported vLLM range is set by the `vllm` extra in granite-switch's
`pyproject.toml` and changes with new releases; the model card may show an
older range. This server was tested against vLLM 0.32.0 on one H100 80GB GPU.

Check that the adapter selector reaches the model. This asks the
answerability adapter, which answers `answerable` or `unanswerable`:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ibm-granite/granite-switch-4.1-8b-preview",
    "messages": [{"role": "user", "content": "What is the square root of 4?"}],
    "documents": [{"doc_id": "1", "text": "The square root of 4 is 2."}],
    "chat_template_kwargs": {"adapter_name": "answerability"},
    "max_completion_tokens": 6
  }'
```

Other sizes, such as `ibm-granite/granite-switch-4.1-3b-preview` and
`ibm-granite/granite-switch-4.1-30b-preview`, are served the same way. A
hosted endpoint works too, as long as it is OpenAI compatible and keeps the
`documents` and `chat_template_kwargs` fields.

## 3. Running the MCP server

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
git clone <this repository> granite-switch-mcp
cd granite-switch-mcp
uv sync

export SWITCH_BASE_URL=http://localhost:8000/v1
uv run granite-switch-mcp serve --transport http      # http://localhost:7860
```

With pip: `pip install .` and then `granite-switch-mcp serve --transport http`.

Open http://localhost:7860 for the checks page: click one of the examples, or enter your own inputs and run each
check, and read the verdict, the summary and the next step. The page runs each
check as a real MCP tool call (a JSON-RPC `tools/call` to `/mcp`, the same
message an MCP client sends), and under each result shows the MCP request, the
MCP response, and the chat completion sent to Granite Switch with its
`adapter_name`. The REST API is
documented at http://localhost:7860/docs, and `GET /health` reports whether
the server is ready.

At startup the server downloads the model's adapter configs (a few small
files, no weights) from the Hugging Face Hub. To run without the Hub, set
`SWITCH_ADAPTER_SOURCE` to a local copy of `adapter_index.json` and
`io_configs/`; the repository has one for the 8b preview in
`tests/fixtures/adapters-8b-preview`.

By default the HTTP server listens on `127.0.0.1` only and, without
`MCP_AUTH_TOKEN`, accepts only `localhost` and `127.0.0.1` as the `Host` of a
request, so other machines and web pages cannot use it. To serve others, set
a token (and `SWITCH_HTTP_HOST=0.0.0.0`; the Docker image already does).

### Settings

| Variable | Default | Purpose |
|---|---|---|
| `SWITCH_BASE_URL` | unset | the OpenAI compatible endpoint, for example `http://localhost:8000/v1`; required except with `--backend fake` |
| `SWITCH_MODEL` | `ibm-granite/granite-switch-4.1-8b-preview` | the model name the endpoint serves |
| `SWITCH_API_KEY` | unset | sent to the endpoint as `Authorization: Bearer` |
| `SWITCH_HEADERS` | unset | extra headers for the endpoint, as JSON: `{"X-Key": "..."}` |
| `SWITCH_ADAPTER_SOURCE` | `SWITCH_MODEL` | a Hugging Face repository or a local directory with the adapter configs |
| `SWITCH_ADAPTER_REVISION` | latest | pins the Hub revision of the configs |
| `SWITCH_MODELS_FILE` | unset | a YAML file of several models; see `config/models.example.yaml` |
| `MCP_AUTH_TOKEN` | unset | when set, `/mcp` and `/v1/tools/*` require it |
| `SWITCH_AUTH_HEADER` | `X-MCP-Token` | the header that may carry the token besides `Authorization: Bearer` |
| `SWITCH_ALLOWED_HOSTS` | localhost only without a token, any with one | `Host` values `/mcp` and `/v1/tools` accept, comma separated; `name:*` allows any port |
| `SWITCH_HTTP_HOST` | `127.0.0.1` | the bind address (`0.0.0.0` in the Docker image) |
| `PORT` | `7860` | the HTTP port |
| `SWITCH_BACKEND` | `mellea_switch` | `fake` gives made up verdicts with no endpoint, for trying the server |
| `SWITCH_MAX_CONCURRENCY` | `4` | the most Switch calls in flight at once |
| `SWITCH_RETRY_TIMEOUTS` | `[60, 90, 180]` | JSON list: one attempt per entry, each allowed the largest value in seconds |
| `SWITCH_RETRY_BACKOFF_SECONDS` | `[15, 30]` | JSON list of seconds to wait between attempts |
| `SWITCH_PROBE_INTERVAL` | `60` | seconds between reachability checks of each endpoint, for `/adapters` |
| `SWITCH_PROBE_TIMEOUT` | `5` | seconds a reachability check waits |

The server also reads a `.env` file in the working directory.

### Several models

With a models file, a caller picks the model per call with the tool's `model`
argument, or per session with the `X-Switch-Model` header; otherwise
`SWITCH_MODEL` is used. Each entry names its endpoint and, through
environment variables, its key (`api_key_env`) or key headers
(`headers_env`, JSON). Every model lists all five tools, but a call to a
check whose adapter the model lacks fails with a message naming the models
that have it, and the page disables that button. `GET /adapters` (the page's Adapters tab) lists every
model, its checks, and whether its endpoint answers right now: `reachable`,
`key_rejected` or `unreachable`, from a `GET /models` made at most once per
`SWITCH_PROBE_INTERVAL` seconds.

### Without a server

`call` runs one check from the command line:

```bash
echo '{"conversation": "When did it open?", "documents": [{"doc_id": "1", "text": "It opened in 1931."}]}' > req.json
uv run granite-switch-mcp call check_answerability --file req.json
```

### Without a GPU

`scripts/mock_switch_endpoint.py` is a small stand in for a Switch endpoint
that answers a few fixed examples. It is enough to try the server, the page
and the clients. With the bundled adapter configs it needs no network at all:

```bash
export SWITCH_ADAPTER_SOURCE=tests/fixtures/adapters-8b-preview
uv run python scripts/mock_switch_endpoint.py --port 8199 --auth none &
SWITCH_BASE_URL=http://127.0.0.1:8199/v1 uv run granite-switch-mcp serve --transport http
```

`--backend fake` runs the server with no endpoint at all, on verdicts made up
from word overlap; it still reads the adapter configs, so keep
`SWITCH_ADAPTER_SOURCE` set as above to run it offline.

### Checking an endpoint

`scripts/check_endpoint.py` reads the same settings and runs every check on a
small example. It tells you whether the endpoint is reachable, whether it
serves the model, and whether each adapter runs:

```bash
SWITCH_BASE_URL=http://localhost:8000/v1 uv run python scripts/check_endpoint.py
```

## 4. Running it in Docker

```bash
docker build -t granite-switch-mcp .
docker run --rm -p 7860:7860 \
  -e SWITCH_BASE_URL=http://host.docker.internal:8000/v1 \
  -e MCP_AUTH_TOKEN="$(openssl rand -hex 24)" \
  granite-switch-mcp
```

The image downloads the adapter configs of the models in the build argument
`PREFETCH_MODELS` (default the 8b preview). At startup the server still asks
the Hub for newer configs and uses the copy in the image when the Hub is
unreachable; add `-e HF_HUB_OFFLINE=1` to use only the copy, or set
`SWITCH_ADAPTER_REVISION` to pin a revision. To prefetch more models:

```bash
docker build -t granite-switch-mcp \
  --build-arg PREFETCH_MODELS="ibm-granite/granite-switch-4.1-8b-preview ibm-granite/granite-switch-4.1-3b-preview" .
```

Pass the endpoint key with `-e SWITCH_API_KEY=...` or `--env-file`; do not
bake it into the image.

## 5. Connecting a client

The MCP endpoint is `http://<host>:7860/mcp` (streamable HTTP, stateless).
When `MCP_AUTH_TOKEN` is set, send it as `Authorization: Bearer <token>`
(or as `X-MCP-Token: <token>`). The "Connect a client" tab of the checks
page shows these snippets with the server's own address.

### Claude Code

```bash
claude mcp add --transport http granite-switch http://localhost:7860/mcp \
  --header "Authorization: Bearer $MCP_AUTH_TOKEN"
```

### Clients that start a local server (stdio)

Desktop clients such as Claude Desktop can start the server themselves. The
default transport is stdio:

```json
{
  "mcpServers": {
    "granite-switch": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/granite-switch-mcp", "granite-switch-mcp", "serve"],
      "env": {"SWITCH_BASE_URL": "http://localhost:8000/v1"}
    }
  }
}
```

### Other MCP clients

Most clients accept a remote server in this shape:

```json
{
  "mcpServers": {
    "granite-switch": {
      "type": "http",
      "url": "https://your-server/mcp",
      "headers": {"Authorization": "Bearer <MCP_AUTH_TOKEN>"}
    }
  }
}
```

### From Python

`examples/mcp_client.py` connects with the MCP Python SDK and calls every
check on one example; it needs no language model:

```bash
MCP_URL=http://localhost:7860/mcp uv run python examples/mcp_client.py
```

`examples/agent_loop.py` is a minimal RAG agent: any OpenAI compatible chat
model with tool calling, a toy retrieval tool, and the checks over MCP. The
server's instructions become its system prompt, so the agent rewrites,
retrieves, checks answerability, drafts, and then checks its draft:

```bash
LLM_BASE_URL=https://api.example.com/v1 LLM_API_KEY=... LLM_MODEL=... \
  uv run python examples/agent_loop.py "What telescope did the Vellmere Lake Observatory open with?"
```

### Over REST

Every tool is also `POST /v1/tools/<tool>`, with the tool's arguments as the
JSON body:

```bash
curl -s http://localhost:7860/v1/tools/check_answerability \
  -H "Authorization: Bearer $MCP_AUTH_TOKEN" -H "Content-Type: application/json" \
  -d '{"conversation": "When did it open?", "documents": [{"doc_id": "1", "text": "It opened in 1931."}]}'
```

## 6. Deploying to a Hugging Face Space

The Dockerfile works as a Hugging Face Docker Space.

1. Create a Space with the Docker SDK (blank template). CPU Basic hardware is
   enough: the model runs on your endpoint, not in the Space.
2. Push this repository to the Space, with `space/README.md` as the Space's
   `README.md` (its front matter sets the Docker SDK and port 7860):

   ```bash
   git clone https://huggingface.co/spaces/<owner>/<space> space-repo
   git archive HEAD | tar -x -C space-repo     # tracked files only: never .env or .venv
   cp space/README.md space-repo/README.md
   cd space-repo && git add -A && git commit -m "Granite Switch MCP" && git push
   ```

3. Under Settings, Variables and secrets, set `SWITCH_BASE_URL` (and
   `SWITCH_MODEL` if it differs) as variables, and `SWITCH_API_KEY` and
   `MCP_AUTH_TOKEN` as secrets.
4. When the Space is running, the page is at `https://<owner>-<space>.hf.space`
   and the MCP endpoint at `https://<owner>-<space>.hf.space/mcp`.

The endpoint must be reachable from the Space over the internet; an endpoint
on your laptop or a private network is not. A private Space also requires a
Hugging Face token from every caller, so for a server meant for others, use a
public Space with `MCP_AUTH_TOKEN` set. A Space without a token refuses MCP
and tool calls (HTTP 421) unless `SWITCH_ALLOWED_HOSTS` names its host, for
example `<owner>-<space>.hf.space`.

## 7. Security notes

- **Set `MCP_AUTH_TOKEN` on any server others can reach.** Without it, anyone
  who finds the URL can spend your endpoint's capacity. The server logs a
  warning at startup when it is unset. The token is compared in constant
  time, and the page and `/auth` never show it.
- **Local by default.** The server binds to `127.0.0.1`, and without a token
  it accepts only localhost `Host` headers, which stops a web page from
  reaching it through DNS rebinding.
- **The endpoint key stays on the server.** Callers never see
  `SWITCH_API_KEY`, `SWITCH_HEADERS` or the endpoint URL: `/adapters` and
  `/health` omit them, error messages name the setting, not its value, and
  the HTTP client libraries are kept from logging request URLs. A local
  adapter config directory is shown by its name only.
- **No content is logged.** Log lines carry the tool, the adapter, the status,
  the latency and sizes (number of turns and documents, character counts),
  never the conversation, the documents or the answer.
- **Load is bounded.** `SWITCH_MAX_CONCURRENCY` caps the Switch calls in
  flight; each call has timeouts and a short retry schedule.
- `/`, `/health`, `/livez`, `/version`, `/adapters`, `/auth` and `/docs` are
  open by design; they reveal no keys and no content.

## 8. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `/health` is 503 with "no adapter configs" | the server could not get the configs: check Hub access, `SWITCH_ADAPTER_SOURCE` and `SWITCH_MODEL` |
| a check returns 502 "the Switch endpoint rejected the key" | `SWITCH_API_KEY` (or `SWITCH_HEADERS`) is wrong for the endpoint |
| a check returns 503 or times out | the endpoint is down, overloaded or waking from zero; retry, or raise the timeouts |
| checks fail to parse, or verdicts are empty | the endpoint drops `chat_template_kwargs` or `documents`; run `scripts/check_endpoint.py` |
| a check fails with "has no ... adapter" | the model's `adapter_index.json` lacks that adapter; the message names the models that have it |
| a call gets HTTP 421 "Host not allowed" | the server has no token and the request's host is not localhost; set `MCP_AUTH_TOKEN` or `SWITCH_ALLOWED_HOSTS` |
| the Adapters tab shows `unreachable` or `key rejected` | the endpoint is down or the key is wrong; the check runs at most once a minute |
| a client gets 401 | the client does not send `MCP_AUTH_TOKEN`, or sends a different value |
| the model is not found | `SWITCH_MODEL` must be the exact name the endpoint serves (see its `/v1/models`) |
