# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The real Mellea backend against the local mock endpoint: the full request path, no network."""

from __future__ import annotations

import asyncio

import pytest
from conftest import ADAPTERS, CONVERSATION, DOCS, make_settings
from mock_switch_endpoint import MockConfig, serve_in_thread

from granite_switch_mcp.backends.base import BackendError
from granite_switch_mcp.backends.mellea_switch import MelleaSwitchBackend
from granite_switch_mcp.core import Deps, ToolBackendError, ToolError, run_tool
from granite_switch_mcp.switch_models import caller_switch_model, load_switch_models

KEY = "mock-key-0193"


@pytest.fixture(scope="module")
def mock():
    server = serve_in_thread(MockConfig(auth="bearer", token=KEY))
    yield server
    server.stop()


def deps_for(mock, key=KEY, **kw):
    settings = make_settings(switch_base_url=mock.base_url, switch_api_key=key, retry_timeouts=(30,), **kw)
    registry = load_switch_models(settings)
    return Deps(backend=MelleaSwitchBackend(settings, models=registry), settings=settings, models=registry)


async def test_every_check(mock):
    deps = deps_for(mock)

    async def verdict(tool, **body):
        return (await run_tool(tool, body, deps)).verdict

    assert (await verdict("check_answerability", conversation=CONVERSATION, documents=DOCS))["is_answerable"] is True
    assert (await verdict("check_answerability", conversation="Is there parking at the observatory?",
                          documents=DOCS))["is_answerable"] is False
    assert (await verdict("clarify_query", conversation="Tell me about it."))["is_ambiguous"] is True
    follow_up = [*CONVERSATION[:2], {"role": "user", "content": "And for students?"}]
    assert (await verdict("rewrite_query", conversation=follow_up))["changed"] is True
    response = "Admission costs 12 euros for adults. The telescope was donated by a duke."
    assert (await verdict("detect_hallucination", conversation=CONVERSATION, documents=DOCS,
                          response=response))["num_unfaithful"] == 1
    assert (await verdict("generate_citations", conversation=CONVERSATION, documents=DOCS,
                          response="Admission costs 12 euros for adults."))["num_citations"] >= 1


async def test_request_capture_is_per_call(mock):
    """include_request returns the call's own Switch request, with its selector and no key, even when calls overlap."""
    deps = deps_for(mock)
    questions = [f"How much does admission cost for visitor group {i}?" for i in range(6)]
    outs = await asyncio.gather(*(
        run_tool("check_answerability", {"conversation": q, "documents": DOCS, "include_request": True}, deps)
        for q in questions))
    for q, out in zip(questions, outs):
        sent = str(out.request)
        assert q in sent and "adapter_name" in sent and KEY not in sent
        assert all(other not in sent for other in questions if other != q)


async def test_errors(mock):
    with pytest.raises(ToolBackendError) as err:
        await run_tool("check_answerability", {"conversation": CONVERSATION, "documents": DOCS}, deps_for(mock, key="wrong"))
    assert "SWITCH_API_KEY" in str(err.value) and "wrong" not in str(err.value)
    with pytest.raises(BackendError):
        MelleaSwitchBackend(make_settings())  # no endpoint


async def test_model_argument_wins_over_header(mock, tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(f"models:\n  - name: 8b\n    model_id: ibm-granite/granite-switch-4.1-8b-preview\n"
                    f"  - name: other\n    model_id: example/other\n    base_url: {mock.base_url}\n"
                    f"    adapter_source: {ADAPTERS}\n")
    deps = deps_for(mock, switch_models_file=path)
    body = {"conversation": CONVERSATION, "documents": DOCS}
    token = caller_switch_model.set("other")  # what the X-Switch-Model header sets
    try:
        with pytest.raises(ToolError):  # the header picks "other", which the mock does not serve
            await run_tool("check_answerability", body, deps)
        assert (await run_tool("check_answerability", {**body, "model": "8b"}, deps)).model.endswith("8b-preview")
    finally:
        caller_switch_model.reset(token)
