# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Whether each model's endpoint answers right now, for ``GET /adapters`` and the page.

A probe is one ``GET <base_url>/models`` with the model's key and headers and
a short timeout. Results are cached per model for ``ttl`` seconds, and
concurrent requests for the same model share one probe, so a busy page costs
at most one request per model per interval. The result names a state only;
it never carries the endpoint URL, the key or the response body.

States:

- ``reachable``: the endpoint answered with the key accepted (any 2xx, or a
  404 from a host that does not serve ``/models``).
- ``key_rejected``: 401 or 403.
- ``unreachable``: no answer within the timeout, a connection error, or a 5xx.
- ``not_checked``: the model has no endpoint.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .switch_models import SwitchModel


@dataclass(frozen=True)
class ProbeResult:
    state: str
    checked_at: float
    latency_ms: int | None = None
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state, "checked_at": round(self.checked_at)}
        if self.latency_ms is not None:
            out["latency_ms"] = self.latency_ms
        if self.detail:
            out["detail"] = self.detail
        return out


class EndpointProbe:
    """Cached reachability per model name."""

    def __init__(self, ttl: float = 60.0, timeout: float = 5.0, transport: httpx.AsyncBaseTransport | None = None):
        self.ttl = ttl
        self.timeout = timeout
        self._transport = transport
        self._cache: dict[str, ProbeResult] = {}
        self._inflight: dict[str, asyncio.Task[ProbeResult]] = {}

    async def check(self, model: SwitchModel) -> ProbeResult:
        cached = self._cache.get(model.name)
        if cached is not None and time.time() - cached.checked_at < self.ttl:
            return cached
        task = self._inflight.get(model.name)
        if task is None:
            task = asyncio.ensure_future(self._probe(model))
            self._inflight[model.name] = task
            task.add_done_callback(lambda _t, name=model.name: self._inflight.pop(name, None))
        result = await asyncio.shield(task)
        self._cache[model.name] = result
        return result

    async def check_all(self, models: list[SwitchModel]) -> dict[str, ProbeResult]:
        results = await asyncio.gather(*(self.check(m) for m in models))
        return {m.name: r for m, r in zip(models, results)}

    async def _probe(self, model: SwitchModel) -> ProbeResult:
        now = time.time()
        if not model.base_url:
            return ProbeResult("not_checked", now)
        headers = dict(model.headers)
        if model.api_key:
            headers["Authorization"] = f"Bearer {model.api_key}"
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
                response = await client.get(model.base_url.rstrip("/") + "/models", headers=headers)
        except httpx.TimeoutException:
            return ProbeResult("unreachable", now, detail=f"no answer within {self.timeout:g}s")
        except Exception as exc:  # noqa: BLE001 - any failure, such as a header httpx cannot encode, is unreachable
            return ProbeResult("unreachable", now, detail=type(exc).__name__)
        latency = int((time.monotonic() - started) * 1000)
        code = response.status_code
        if code in (401, 403):
            return ProbeResult("key_rejected", now, latency, f"HTTP {code}")
        if code < 300 or code == 404:
            return ProbeResult("reachable", now, latency)
        return ProbeResult("unreachable", now, latency, f"HTTP {code}")
