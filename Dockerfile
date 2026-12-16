# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Granite Switch MCP server. Works as is for a Hugging Face Docker Space.
#
#   docker build -t granite-switch-mcp .
#   docker run --rm -p 7860:7860 -e SWITCH_BASE_URL=http://host.docker.internal:8000/v1 granite-switch-mcp
#
# PREFETCH_MODELS names the Switch models whose adapter configs (a few small
# JSON and YAML files, no weights) are downloaded into the image. At
# startup the server still asks the Hub for the newest configs and falls
# back to the copy in the image when the Hub is unreachable; set
# HF_HUB_OFFLINE=1 to use only the copy, or SWITCH_ADAPTER_REVISION to pin.
ARG PYTHON_IMAGE=python:3.12-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.1

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE}
ARG PREFETCH_MODELS="ibm-granite/granite-switch-4.1-8b-preview"
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HF_HOME=/app/.hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md VERSION ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY config ./config
RUN uv sync --frozen --no-dev \
 && for repo in $PREFETCH_MODELS; do \
      /app/.venv/bin/python -c "import sys; from granite_switch_mcp.switch_models import resolve_adapter_source as r; print(r(sys.argv[1])[1])" "$repo"; \
    done \
 && mkdir -p /app/.hf && chmod -R a+rwX /app/.hf

# Hugging Face Spaces run the container as user 1000.
RUN useradd -m -u 1000 user
USER user
EXPOSE 7860
ENV PORT=7860 SWITCH_HTTP_HOST=0.0.0.0
CMD ["/app/.venv/bin/granite-switch-mcp", "serve", "--transport", "http"]
