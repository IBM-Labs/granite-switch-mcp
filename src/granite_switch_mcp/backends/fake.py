# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""A deterministic backend that needs no network, for tests and local trials.

It returns processed outputs in the shapes that Mellea returns from Granite
Switch, computed from word overlap between the inputs and
the documents. The verdicts are plausible, not accurate. Tests can also
script exact outputs or errors per adapter.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from .base import AdapterCall, AdapterResult, BackendError, truncate_documents

DEFAULT_MODEL = "ibm-granite/granite-switch-4.1-8b-preview"
SELECTOR_KEY = "adapter_name"

# Generation parameters per adapter, as Mellea sends them.
MAX_COMPLETION_TOKENS = {
    "answerability": 6,
    "query_clarification": 1024,
    "query_rewrite": 1024,
    "hallucination_detection": 4096,
    "citations": 4096,
}

_STOPWORDS = frozenset(
    "about above after again also been being before both does doing down during each "
    "from further have having here into itself just more most much once only other "
    "over same should some such than that their theirs them then there these they "
    "this those through under until very what when where which while whom with would "
    "your yours tell please could".split()
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)\s*")

Scripted = Any | Callable[[AdapterCall], Any]


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 3 and w not in _STOPWORDS} | {
        w for w in _WORD_RE.findall(text.lower()) if w.isdigit()
    }


def _sentences(text: str) -> list[tuple[int, int, str]]:
    """Split ``text`` into (begin, end, sentence) spans, trailing space included."""
    return [(m.start(), m.end(), m.group(0)) for m in _SENTENCE_RE.finditer(text) if m.group(0).strip()]


def _overlap(words: set[str], other: set[str]) -> float:
    return len(words & other) / len(words) if words else 0.0


class FakeBackend:
    """Fake Switch backend.

    Args:
        outputs: Optional processed output per adapter name, or a callable
            taking the ``AdapterCall``; replaces the computed output.
        errors: Optional exception per adapter name, raised instead of
            answering.
        model: Model name reported in ``info()`` and returned requests when
            the call names no model.
        models: The ``SwitchModelRegistry`` the server resolves model
            names against; when None, ``Deps`` loads one from its settings.
    """

    name = "fake"
    selects_models = True

    def __init__(
        self,
        outputs: dict[str, Scripted] | None = None,
        errors: dict[str, BaseException] | None = None,
        model: str = DEFAULT_MODEL,
        models: Any = None,
    ) -> None:
        self.models = models
        self.outputs = dict(outputs or {})
        self.errors = dict(errors or {})
        self.model = model
        self.calls: list[AdapterCall] = []

    async def call(self, call: AdapterCall) -> AdapterResult:
        """Return a computed or scripted processed output for ``call``."""
        self.calls.append(call)
        if call.adapter in self.errors:
            raise self.errors[call.adapter]
        if call.adapter in self.outputs:
            scripted = self.outputs[call.adapter]
            output = scripted(call) if callable(scripted) else scripted
        else:
            output = self._compute(call)
        request = self._request(call) if call.include_request else None
        return AdapterResult(output=output, request=request, model=self._model_id(call))

    def _model_id(self, call: AdapterCall) -> str:
        return call.model.model_id if call.model is not None else self.model

    def info(self) -> dict[str, Any]:
        """Describe the fake backend for ``switch://adapters``."""
        return {
            "backend": self.name,
            "model": self.model,
            "endpoint": None,
            "revision": None,
            "selector_key": SELECTOR_KEY,
            "adapters": sorted(MAX_COMPLETION_TOKENS),
        }

    async def aclose(self) -> None:
        """Nothing to release."""

    def _request(self, call: AdapterCall) -> dict[str, Any]:
        request: dict[str, Any] = {
            "backend": self.name,
            "model": self._model_id(call),
            "messages": call.messages,
            "chat_template_kwargs": {SELECTOR_KEY: call.adapter},
            "max_completion_tokens": MAX_COMPLETION_TOKENS[call.adapter],
            "temperature": 0.0,
            "note": "Fake backend: messages are shown before the io.yaml rewriting that Mellea applies.",
        }
        if call.documents is not None:
            request["documents"] = truncate_documents(call.documents)
        return request

    def _compute(self, call: AdapterCall) -> Any:
        docs = call.documents or []
        doc_words: set[str] = set()
        for doc in docs:
            doc_words |= _words(doc["text"])
        last = call.messages[-1]["content"]
        if call.adapter == "answerability":
            answerable = bool(docs) and _overlap(_words(last), doc_words) >= 0.5
            return {"answerability": "answerable" if answerable else "unanswerable"}
        if call.adapter == "query_clarification":
            if len(last.split()) < 5 and len(call.messages) == 1:
                return {"clarification": f"Could you say more about what you mean by \"{last.strip()}\"?"}
            return {"clarification": "CLEAR"}
        if call.adapter == "query_rewrite":
            return {"rewritten_question": self._rewrite(call.messages)}
        if call.adapter == "hallucination_detection":
            return [self._assess(b, e, s, doc_words) for b, e, s in _sentences(last)]
        if call.adapter == "citations":
            return self._cite(last, docs)
        raise BackendError(f"The fake backend has no adapter named {call.adapter}.")

    @staticmethod
    def _rewrite(messages: list[dict[str, str]]) -> str:
        """Append the subject of the first user turn when the question leans on earlier turns."""
        last = messages[-1]["content"].strip()
        earlier = [t["content"] for t in messages[:-1] if t["role"] == "user"]
        leans = set(_WORD_RE.findall(last.lower())) & {"it", "its", "they", "them", "there", "that", "this", "those", "one"}
        if not earlier or not leans:
            return last
        subject = re.sub(r"^(i am|i'm|we are|tell me about|what is|planning)\s+", "", earlier[0].strip().rstrip(".?!"), flags=re.I)
        return f"{last.rstrip('?.!')} (regarding: {subject})?"

    @staticmethod
    def _assess(begin: int, end: int, sentence: str, doc_words: set[str]) -> dict[str, Any]:
        words = _words(sentence)
        if not words:
            label, why = "NA", "This sentence makes no factual claim that needs grounding in the documents."
        else:
            ratio = _overlap(words, doc_words)
            if ratio >= 0.8:
                label, why = "faithful", "The claims in this sentence are stated in the provided documents."
            elif ratio >= 0.4:
                label, why = "partial", "Only some of the claims in this sentence appear in the provided documents."
            else:
                label, why = "unfaithful", "The provided documents do not mention the claims in this sentence."
        return {
            "response_begin": begin,
            "response_end": end,
            "response_text": sentence,
            "faithfulness": label,
            "explanation": why,
        }

    @staticmethod
    def _cite(response: str, docs: list[dict[str, str]]) -> list[dict[str, Any]]:
        doc_sentences = [
            (doc["doc_id"], b, e, s, _words(s)) for doc in docs for b, e, s in _sentences(doc["text"])
        ]
        records = []
        for r_begin, r_end, r_text in _sentences(response):
            words = _words(r_text)
            if not words or not doc_sentences:
                continue
            best = max(doc_sentences, key=lambda d: len(words & d[4]))
            if len(words & best[4]) < 2 and _overlap(words, best[4]) < 0.5:
                continue
            doc_id, c_begin, c_end, c_text, _ = best
            records.append({
                "response_begin": r_begin,
                "response_end": r_end,
                "response_text": r_text,
                "citation_doc_id": doc_id,
                "citation_begin": c_begin,
                "citation_end": c_end,
                "citation_text": c_text,
            })
        return records
