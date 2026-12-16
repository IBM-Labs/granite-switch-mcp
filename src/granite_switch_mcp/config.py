# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Runtime configuration from environment variables (and a local ``.env`` file).

| Setting | Environment variable |
|---|---|
| ``backend`` | ``SWITCH_BACKEND`` (``mellea_switch``, the default, or ``fake`` for offline demos and tests) |
| ``switch_base_url`` | ``SWITCH_BASE_URL`` (the OpenAI compatible endpoint serving Granite Switch, for example ``http://localhost:8000/v1``) |
| ``switch_model`` | ``SWITCH_MODEL`` (the model name the endpoint serves; default ``ibm-granite/granite-switch-4.1-8b-preview``) |
| ``switch_api_key`` | ``SWITCH_API_KEY`` (sent to the endpoint as ``Authorization: Bearer``; leave unset for an endpoint without a key) |
| ``switch_headers`` | ``SWITCH_HEADERS`` (extra request headers for the endpoint, a JSON object) |
| ``adapter_source`` | ``SWITCH_ADAPTER_SOURCE`` (where the adapter configs come from: a Hugging Face model repository or a local directory; default ``SWITCH_MODEL``) |
| ``adapter_revision`` | ``SWITCH_ADAPTER_REVISION`` (pins the Hugging Face revision of the adapter configs) |
| ``switch_models_file`` | ``SWITCH_MODELS_FILE`` (optional YAML listing several Switch models; see ``config/models.example.yaml``) |
| ``retry_timeouts`` | ``SWITCH_RETRY_TIMEOUTS`` (JSON list: the number of attempts, each allowed the largest of these seconds) |
| ``retry_backoff_seconds`` | ``SWITCH_RETRY_BACKOFF_SECONDS`` (JSON list of seconds between attempts) |
| ``max_concurrency`` | ``SWITCH_MAX_CONCURRENCY`` (adapter calls in flight per process) |
| ``probe_interval`` | ``SWITCH_PROBE_INTERVAL`` (seconds a reachability check of each endpoint is reused, for ``/adapters``) |
| ``probe_timeout`` | ``SWITCH_PROBE_TIMEOUT`` (seconds a reachability check waits) |
| ``mcp_auth_token`` | ``MCP_AUTH_TOKEN`` (HTTP: when set, ``/mcp`` and ``/v1/tools/*`` need it as ``Authorization: Bearer`` or ``X-MCP-Token``) |
| ``auth_header`` | ``SWITCH_AUTH_HEADER`` (HTTP: the header that may carry the token besides ``Authorization``; default ``X-MCP-Token``) |
| ``allowed_hosts`` | ``SWITCH_ALLOWED_HOSTS`` (HTTP: ``Host`` values ``/mcp`` and ``/v1/tools`` accept, comma separated, ``name:*`` for any port; default localhost only without a token, any host with one) |
| ``http_host`` | ``SWITCH_HTTP_HOST`` (HTTP: bind address, default ``127.0.0.1``; the Docker image sets ``0.0.0.0``) |
| ``port`` | ``PORT`` (HTTP: port, default 7860) |
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BackendName = Literal["mellea_switch", "fake"]

DEFAULT_MODEL = "ibm-granite/granite-switch-4.1-8b-preview"

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_version() -> str:
    """Return the service version from the ``VERSION`` file, else package metadata."""
    for path in (PROJECT_ROOT / "VERSION",):
        try:
            text = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if text:
            return text
    try:
        from importlib.metadata import version

        return version("granite-switch-mcp")
    except Exception:  # pragma: no cover - not installed as a distribution
        return "0.0.0"


class Settings(BaseSettings):
    """Settings for the server, the CLI and the backends."""

    model_config = SettingsConfigDict(
        env_prefix="SWITCH_", env_file=".env", extra="ignore", populate_by_name=True
    )

    backend: BackendName = "mellea_switch"

    # The Granite Switch endpoint (any OpenAI compatible server, such as vLLM).
    switch_base_url: str = Field(default="", validation_alias=AliasChoices("SWITCH_BASE_URL", "switch_base_url"))
    switch_model: str = Field(default=DEFAULT_MODEL, validation_alias=AliasChoices("SWITCH_MODEL", "switch_model"))
    switch_api_key: str = Field(
        default="", validation_alias=AliasChoices("SWITCH_API_KEY", "switch_api_key"), repr=False
    )
    switch_headers: Annotated[dict[str, str], NoDecode] = Field(
        default_factory=dict, validation_alias=AliasChoices("SWITCH_HEADERS", "switch_headers"), repr=False
    )

    # Adapter configs (adapter_index.json and io_configs/): a Hugging Face
    # model repository (downloaded once and cached) or a local directory.
    # Empty means the repository named by switch_model.
    adapter_source: str = ""
    adapter_revision: str | None = None

    # Several Switch models a caller can choose between (switch_models.py).
    switch_models_file: Path | None = Field(
        default=None, validation_alias=AliasChoices("SWITCH_MODELS_FILE", "switch_models_file")
    )

    # Retries: a cold adapter load can take a minute or more.
    retry_timeouts: tuple[float, ...] = (60.0, 90.0, 180.0)
    retry_backoff_seconds: tuple[float, ...] = (15.0, 30.0)

    # Concurrent adapter calls per process (the Mellea functions run in threads).
    max_concurrency: int = Field(default=4, ge=1)
    probe_interval: float = Field(default=60.0, ge=0)
    probe_timeout: float = Field(default=5.0, gt=0)

    # HTTP transport.
    mcp_auth_token: str = Field(
        default="", validation_alias=AliasChoices("MCP_AUTH_TOKEN", "mcp_auth_token"), repr=False
    )
    auth_header: str = "X-MCP-Token"
    # Host header values /mcp and /v1/tools accept (DNS rebinding protection). Empty means
    # localhost only when no token is set, and any host when MCP_AUTH_TOKEN is set.
    allowed_hosts: Annotated[tuple[str, ...], NoDecode] = ()
    http_host: str = "127.0.0.1"
    port: int = Field(default=7860, validation_alias=AliasChoices("PORT", "port"))

    @field_validator("switch_models_file", mode="before")
    @classmethod
    def _empty_models_file_is_unset(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("adapter_revision", mode="before")
    @classmethod
    def _empty_revision_is_unset(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("allowed_hosts", mode="before")
    @classmethod
    def _parse_hosts(cls, value: Any) -> Any:
        """Accept a JSON list or a comma separated string."""
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):
                return tuple(json.loads(text))
            return tuple(h.strip() for h in text.split(",") if h.strip())
        return value

    @property
    def effective_allowed_hosts(self) -> tuple[str, ...]:
        if self.allowed_hosts:
            return self.allowed_hosts
        from .auth import LOCAL_HOSTS

        return ("*",) if self.mcp_auth_token else LOCAL_HOSTS

    @field_validator("switch_headers", mode="before")
    @classmethod
    def _parse_headers(cls, value: Any) -> Any:
        """Accept a JSON object of header names to values."""
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}
            try:
                value = json.loads(text)
            except ValueError:
                raise ValueError("SWITCH_HEADERS must be a JSON object of header names to values") from None
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items()}
        return value

    @property
    def effective_adapter_source(self) -> str:
        """Where the default model's adapter configs come from: ``adapter_source``, else ``switch_model``."""
        return self.adapter_source.strip() or self.switch_model.strip()
