"""Keyword-overlap decision model for CPU tests of the navigator: no model, deterministic, and it "knows" the answer
when the candidate text shares words with the query."""
from __future__ import annotations

import math
import re

from .base import BinaryRequest, ChoiceRequest, DecisionModel, Result, Usage, render

STOP = {"the", "a", "an", "of", "in", "on", "is", "was", "who", "what", "when", "where", "how", "to", "and", "did",
        "does", "do", "are", "for", "by", "with", "about", "pages"}


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def overlap(query, candidate):
    """Shared content words, counting the candidate's parent heading at half weight."""
    q = words(query)
    own = len(q & words(candidate.text))
    parent = len(q & words(candidate.group)) if candidate.group else 0
    return own + 0.5 * parent


class FakeDecider(DecisionModel):
    name = "fake (keyword overlap)"

    def binary(self, requests: list[BinaryRequest]) -> Result:
        out, usage = [], Usage()
        for r in requests:
            out.append([1 / (1 + math.exp(-(2 * overlap(r.query, c) - 1))) for c in r.candidates])
            usage += Usage(1, len(r.candidates), self.count_tokens(render(r.query, r.candidates)), 0.0)
        return Result(out, usage)

    def choice(self, requests: list[ChoiceRequest]) -> Result:
        out, usage = [], Usage()
        for r in requests:
            e = [math.exp(2 * overlap(r.query, o)) for o in r.options]
            out.append([x / sum(e) for x in e])
            usage += Usage(1, 1, self.count_tokens(render(r.query, r.options)), 0.0)
        return Result(out, usage)
