"""The decision-model interface the navigator talks to.

The navigator builds structured requests (query, labelled candidates grouped under parents, question template) and
never formats prompts itself. Each backend turns a request into its own model's format and answers:

  binary(requests)  P(yes) for every candidate of every request (one yes/no question per candidate, answered
                    independently, normalized over yes/no only; scores need not sum to 1)
  choice(requests)  probabilities over the options of each multiple-choice request (sum to 1)
  choices(requests) many multiple-choice questions per request, all over the same options listed once in a shared
                    context (jev_rag's tree building: each page picks a pivot); probabilities per question

A stage sends all its requests in one call, so a backend can parallelize them its own way (GPU packing, concurrent
HTTP calls). Every call returns its usage (requests, questions, tokens, seconds, cost) so runs with different models
are logged the same way.

To add a model: subclass DecisionModel, implement binary() and choice() (and count_tokens() if it has a tokenizer),
and register it in deciders/__init__.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Candidate:
    label: str                 # how the candidate is named in the context and the question, e.g. "Page 12"
    text: str                  # what the model reads: cluster description, page title or paragraph text
    group: str | None = None   # parent heading it is listed under (cluster description, page title), or None


@dataclass
class BinaryRequest:
    query: str
    candidates: list[Candidate]   # in display order
    question: str                 # template with {label}, e.g. "Is the information ... on {label}?"

    def questions(self):
        return [self.question.format(label=c.label) for c in self.candidates]


@dataclass
class ChoiceRequest:
    query: str
    options: list[Candidate]      # in display order; the context lists only these
    question: str                 # e.g. "Which paragraph contains the information needed to answer ...?"


@dataclass
class SharedChoiceRequest:
    header: str                   # the context's first line, e.g. "Reference pages:"
    options: list[Candidate]      # listed once in the context (render_options); every question chooses among them
    questions: list[str]          # one multiple-choice question each; put the part that differs at the end, so
                                  # backends that share the common start (pplx fast) can


@dataclass
class Usage:
    requests: int = 0
    questions: int = 0
    tokens: int = 0
    seconds: float = 0.0
    cost: float | None = None     # in dollars, for paid APIs

    def __add__(self, other):
        cost = None if self.cost is None and other.cost is None else (self.cost or 0) + (other.cost or 0)
        return Usage(self.requests + other.requests, self.questions + other.questions, self.tokens + other.tokens,
                     self.seconds + other.seconds, cost)


@dataclass
class Result:
    p: list                       # per request: P(yes) per candidate (binary), probability per option (choice), or
                                  # per question a list of probabilities over the options (choices)
    usage: Usage = field(default_factory=Usage)


def render(query: str, candidates: list[Candidate]) -> str:
    """The shared context: the query, then the candidates in order, under their parent headings.

    User question: who wrote hey jude

    Topic 3: Songs by the Beatles ...
    Page 1: Hey Jude
    Page 2: Let It Be
    """
    lines = [f"User question: {query}"]
    group = object()
    for c in candidates:
        if c.group != group:
            lines.append("")
            if c.group is not None:
                lines.append(c.group)
            group = c.group
        lines.append(f"{c.label}: {c.text}")
    return "\n".join(lines)


def render_options(header: str, options: list[Candidate]) -> str:
    """The shared context of a SharedChoiceRequest: the header, then the options in order (groups as in render).

    Reference pages:
    Pivot 1: Hey Jude. "Hey Jude" is a song by the English rock band the Beatles.
    Pivot 2: Canberra. Canberra is the capital city of Australia.
    """
    lines = [header]
    group = None
    for c in options:
        if c.group is not None and c.group != group:
            lines += ["", c.group]
            group = c.group
        lines.append(f"{c.label}: {c.text}")
    return "\n".join(lines)


class DecisionModel(ABC):
    name = "decision model"

    @abstractmethod
    def binary(self, requests: list[BinaryRequest]) -> Result:
        """P(yes) per candidate for each request."""

    @abstractmethod
    def choice(self, requests: list[ChoiceRequest]) -> Result:
        """Probabilities over the options of each request."""

    def choices(self, requests: list[SharedChoiceRequest]) -> Result:
        """Per request, per question: probabilities over the request's options (in order). Not abstract, so
        backends written before jev_rag still load; they raise until they implement it."""
        raise NotImplementedError(f"{self.name} does not implement choices() yet")

    def count_tokens(self, text: str) -> int:
        """Tokens of a context, for splitting candidates into requests under a token limit. Override with the
        model's tokenizer; the default is a rough estimate."""
        return len(text) // 4 + 1

    def describe(self) -> dict:
        """Settings to record with a run."""
        return {"name": self.name}
