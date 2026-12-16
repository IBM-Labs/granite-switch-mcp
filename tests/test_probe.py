# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The endpoint probe: states, caching, shared probes, and nothing secret in the result."""

from __future__ import annotations

import asyncio

import httpx
from conftest import make_settings
from fastapi.testclient import TestClient

from granite_switch_mcp.probe import EndpointProbe
from granite_switch_mcp.switch_models import load_switch_models

KEY = "probe-key-6610"


def model(base_url="http://endpoint.test/v1", key=KEY):
    return load_switch_models(make_settings(switch_base_url=base_url, switch_api_key=key)).default


def transport(status, calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if status == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        ok = request.headers.get("authorization") == f"Bearer {KEY}"
        return httpx.Response(status if ok else 401, json={"data": []})
    return httpx.MockTransport(handler)


async def test_states():
    for status, key, expected in [(200, KEY, "reachable"), (404, KEY, "reachable"), (200, "wrong", "key_rejected"),
                                  (503, KEY, "unreachable"), ("timeout", KEY, "unreachable")]:
        calls = []
        result = await EndpointProbe(transport=transport(status, calls)).check(model(key=key))
        assert result.state == expected, (status, key)
        assert KEY not in str(result.as_dict()) and "endpoint.test" not in str(result.as_dict())
    assert (await EndpointProbe().check(model(base_url=""))).state == "not_checked"
    odd = load_switch_models(make_settings(switch_base_url="http://endpoint.test/v1",
                                           switch_headers={"X-Key": "caf\u00e9\u2603"})).default
    assert (await EndpointProbe(transport=transport(200, [])).check(odd)).state == "unreachable"


async def test_cached_and_shared():
    calls = []
    probe = EndpointProbe(ttl=60, transport=transport(200, calls))
    m = model()
    await asyncio.gather(*(probe.check(m) for _ in range(5)))
    await probe.check(m)
    assert len(calls) == 1
    probe.ttl = 0
    await probe.check(m)
    assert len(calls) == 2


def test_adapters_reports_the_endpoint():
    from granite_switch_mcp.api import build_app
    from granite_switch_mcp.backends.mellea_switch import MelleaSwitchBackend

    settings = make_settings(switch_base_url="http://127.0.0.1:9/v1", probe_timeout=1)  # nothing listens on port 9
    registry = load_switch_models(settings)
    app = build_app(settings, backend=MelleaSwitchBackend(settings, models=registry))
    with TestClient(app) as client:
        entry = client.get("/adapters").json()["models"][0]
    assert entry["status"] == "available" and entry["endpoint"]["state"] == "unreachable"
    assert "127.0.0.1" not in str(entry)

