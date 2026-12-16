# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Summary tags for a verdict and their one line text form."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Tone = Literal["positive", "warning", "negative", "neutral"]


class DisplayTag(BaseModel):
    """A verdict or status, such as "faithful" or "UNANSWERABLE"."""

    text: str
    tone: Tone = "neutral"


Summary = list[DisplayTag | str] | None


def summary_text(summary: Summary) -> str | None:
    """Return the summary as one line: tags joined by commas, then "TAG: 'subject'"."""
    if summary is None:
        return None
    text = ""
    for i, part in enumerate(summary):
        if isinstance(part, DisplayTag):
            text += (", " if text else "") + part.text
        elif i and isinstance(summary[i - 1], DisplayTag):
            text += f": '{part}'"
        else:
            text += (" " if text else "") + part
    return text
