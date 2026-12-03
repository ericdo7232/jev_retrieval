"""Jev API backend: to be written once we have API access and its request format.

What it needs to do (the paper's setup, App. B):
  binary(requests)  one API call per request: the rendered context (render(query, candidates)) as the shared
                    state, one yes/no question per candidate (request.questions()); P(yes) normalized over yes/no.
                    Send a stage's requests concurrently (the paper runs the 8 cluster requests in parallel).
  choice(requests)  one call per request with a multiple-choice question over the option labels.
  choices(requests) one call per request: render_options(header, options) as the shared state, one multiple-choice
                    question per entry of request.questions over the option labels (jev_rag's tree building).
  usage             tokens and cost per call from the API response; seconds = wall-clock per stage.
Put shared context first in each request to benefit from prefix caching (proposal, "Self-hosted throughput").
"""
from __future__ import annotations

from .base import DecisionModel


class JevDecider(DecisionModel):
    name = "jev"

    def __init__(self, **settings):
        raise NotImplementedError("The Jev API backend is not written yet (no API access); see deciders/jev.py")

    def binary(self, requests):
        raise NotImplementedError

    def choice(self, requests):
        raise NotImplementedError
