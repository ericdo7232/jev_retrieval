"""Keyword-overlap decision model for CPU tests of the navigator: no model, deterministic, and it "knows" the answer
when the candidate text shares words with the query."""
from __future__ import annotations

import math
import re

from .base import BinaryRequest, ChoiceRequest, DecisionModel, Result, SharedChoiceRequest, Usage, render, render_options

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

    def choices(self, requests: list[SharedChoiceRequest]) -> Result:
        """Each question picks the options sharing the most content words with it: the question's own text (e.g.
        the page it asks about), plus the text of any option it names ("... similar to Group 3?"), the way a
        model reads that option from the context. Words every question of the request shares (the template) are
        ignored, since they cannot tell the options apart."""
        out, usage = [], Usage()
        for r in requests:
            texts = [" ".join([q, *(o.text for o in r.options if re.search(rf"\b{re.escape(o.label)}\b", q))])
                     for q in r.questions]
            sets = [words(t) for t in texts]
            common = set.intersection(*sets) if len(sets) > 1 else set()
            rows = []
            for qw in sets:
                qw = qw - common
                score = [len(qw & words(o.text)) + 0.5 * len(qw & words(o.group or "")) for o in r.options]
                e = [math.exp(2 * s) for s in score]
                rows.append([x / sum(e) for x in e])
            out.append(rows)
            usage += Usage(1, len(r.questions), self.count_tokens(render_options(r.header, r.options))
                           + sum(self.count_tokens(q) for q in r.questions), 0.0)
        return Result(out, usage)
