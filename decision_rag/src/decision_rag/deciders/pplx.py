"""pplx-decider backend: wraps decision_models/pplx/scorer.py (forked or fast scoring, optional FP8), or, with
mode "isolated", the checkpoint's own package with none of our code in the computation.

Works with pplx-decider-v1.2 (27B) and pplx-decider-flash-v1.3 (4B); the checkpoint picks the model, and its name is
recorded in describe() (so runs with different models never mix). Needs the pplx environment ($WORK_DIR/pplx/.venv
from decision_models/pplx/setup.sh) and the checkpoint.

Modes:
  fast, forked  our scorer (decision_models/README.md): one cached state per request, every question a branch.
  isolated      the package's Decider(mode="isolated", fast=True) as shipped (protocol v4 checkpoints only): each
                request is one sequence, state then all its questions; each question sees the state and itself, the
                state sees every question (the training layout, and what the hosted API does). Requests over
                max_length are split into halves until they fit, each part re-reading the
                whole state. The baseline for what our shortcuts cost. We raise max_length to 65,536 (the
                paragraph stage's state alone is ~46k tokens); the model was trained up to 30,720, and so are
                fast and forked past it on that stage. The package's attention copies the state's keys once per
                question (memory ~ questions x state tokens: 49.5 GiB for one stage-3 request), so we also split a
                request's questions into parts of at most key_budget / state tokens questions: the package's own
                split rule (each part re-reads the whole state), triggered by memory as well as length.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from .base import BinaryRequest, ChoiceRequest, DecisionModel, Result, Usage, render

PPLX_DIR = Path(__file__).resolve().parents[4] / "decision_models" / "pplx"
MODES = ("fast", "forked", "isolated")


def _checkpoint(checkpoint):
    checkpoint = checkpoint or os.environ.get("PPLX_CKPT")
    if not checkpoint:
        raise ValueError("no checkpoint: set decider.pplx.checkpoint or $PPLX_CKPT")
    return Path(checkpoint)


class PplxDecider(DecisionModel):
    name = "pplx-decider"

    def __init__(self, checkpoint=None, mode="fast", fp8=False, devices=None, budget=16384, scorer=None,
                 package=None, compile="layer", readout_fp32=True, max_length=65536, key_budget=3_000_000):
        """mode: "fast", "forked" or "isolated" (see the module docstring). scorer: a built Scorer (for tests);
        otherwise one is loaded from `checkpoint` (default $PPLX_CKPT). package: a built package Decider for
        "isolated" (for tests). compile: the package fast path's torch.compile setting for "isolated" ("layer",
        "sub" or null for eager, if compiling fails). readout_fp32: the final readout in float32 (default; bf16
        logits round thousands of page scores into exact ties); false keeps the package's bf16 readout.
        max_length: the package's per-sequence limit for "isolated" (its default, 32,768, rejects the paragraph
        stage, whose state alone is ~46k tokens; our scorer has no limit, so this keeps the inputs the same).
        key_budget: "isolated" only, state keys copied per sequence (questions x state tokens; 2 KiB each for K and
        again for V on Flash, so 3M is ~12 GiB); a request over it is split into parts by question."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}: the other scorer modes are for checking only")
        self.mode, self.fp8, self.readout_fp32, self.key_budget = mode, fp8, readout_fp32, key_budget
        self.scorer = self.package = None
        if str(PPLX_DIR) not in sys.path:
            sys.path.insert(0, str(PPLX_DIR))
        if mode == "isolated":
            if fp8:
                raise ValueError("isolated runs the package as shipped, in bf16: set pplx.fp8=false")
            if package is None:
                checkpoint = _checkpoint(checkpoint)
                from scorer import import_package
                import_package(checkpoint)
                from pplx_decider.protocol import PROTOCOL
                if int(PROTOCOL["version"]) < 4:
                    raise ValueError("isolated mode needs a protocol v4 checkpoint (pplx-decider-*-v1.3)")
                from pplx_decider import Decider, FastOptions
                device = (devices or ["cuda"])[0]
                package = Decider.from_pretrained(checkpoint, device=device, fast=FastOptions(compile=compile),
                                                  mode="isolated", max_length=max_length)
                package.model_name = checkpoint.resolve().name
            if readout_fp32:
                from scorer import fp32_readout
                fp32_readout(package.readout)
            self.package = package
            self.tok = package.processor.tokenizer
            self.max_length = package.max_length
            self.name = getattr(package, "model_name", None) or self.name
            return
        if scorer is None:
            from scorer import Scorer
            scorer = Scorer(_checkpoint(checkpoint), devices=devices, budget=budget, fp8=fp8,
                            readout_fp32=readout_fp32)
        self.scorer = scorer
        self.readout_fp32 = getattr(scorer, "readout_fp32", readout_fp32)
        self.tok = scorer.tok
        self.name = getattr(scorer, "model_name", None) or self.name

    # ------------------------------------------------------------------ requests in the package's format

    @staticmethod
    def binary_request(r: BinaryRequest) -> dict:
        return {"state": render(r.query, r.candidates),
                "questions": {f"q{i}": {"type": "noul", "instructions": t} for i, t in enumerate(r.questions())}}

    @staticmethod
    def choice_request(r: ChoiceRequest) -> dict:
        return {"state": render(r.query, r.options),
                "questions": {"q": {"type": "choice", "criteria": {o.label: None for o in r.options},
                                    "instructions": r.question}}}

    def _parts(self, request):
        """The request's questions in parts of at most key_budget / state-tokens questions, each with the whole
        state (see the module docstring)."""
        per = max(1, self.key_budget // max(1, self.count_tokens(request["state"])))
        items = list(request["questions"].items())
        return [{**request, "questions": dict(items[i:i + per])} for i in range(0, len(items), per)]

    def _decide(self, requests):
        """One package call for all requests (split into parts); per request, the merged answers and token count."""
        parts = [self._parts(r) for r in requests]
        t0 = time.perf_counter()
        responses = self.package.decide([p for ps in parts for p in ps])
        seconds = time.perf_counter() - t0
        out, it = [], iter(responses)
        for ps in parts:
            got = [next(it) for _ in ps]
            out.append({"answers": {k: v for g in got for k, v in g["answers"].items()},
                        "usage": {"input_tokens": sum(g["usage"]["input_tokens"] for g in got),
                                  "sequences": sum(g["usage"].get("sequences", 1) for g in got)}})
        return out, seconds

    # ------------------------------------------------------------------ interface

    def binary(self, requests: list[BinaryRequest]) -> Result:
        out, usage = [], Usage()
        if self.package is not None:  # all requests in one call: the package packs them together
            responses, seconds = self._decide([self.binary_request(r) for r in requests])
            for r, resp in zip(requests, responses, strict=True):
                out.append([resp["answers"][f"q{i}"]["noul"] for i in range(len(r.candidates))])
                usage += Usage(1, len(r.candidates), resp["usage"]["input_tokens"], seconds / len(requests))
            return Result(out, usage)
        for r in requests:
            s = self.scorer.score(render(r.query, r.candidates), r.questions(), self.mode)
            out.append(s["p"])
            usage += Usage(1, len(r.candidates), s["tokens"], s["seconds"])
        return Result(out, usage)

    def choice(self, requests: list[ChoiceRequest]) -> Result:
        out, usage = [], Usage()
        if self.package is not None:
            responses, seconds = self._decide([self.choice_request(r) for r in requests])
            for r, resp in zip(requests, responses, strict=True):
                probs = resp["answers"]["q"]["probabilities"]
                out.append([probs[o.label] for o in r.options])
                usage += Usage(1, 1, resp["usage"]["input_tokens"], seconds / len(requests))
            return Result(out, usage)
        for r in requests:
            s = self.scorer.choice(render(r.query, r.options), r.question, [o.label for o in r.options])
            out.append(s["p"])
            usage += Usage(1, 1, s["tokens"], s["seconds"])
        return Result(out, usage)

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def describe(self) -> dict:
        readout = "fp32" if self.readout_fp32 else "bf16"
        if self.package is not None:
            return {"name": self.name, "mode": self.mode, "fp8": False, "implementation": "package",
                    "readout": readout, "max_length": self.max_length, "key_budget": self.key_budget,
                    "devices": [str(getattr(self.package, "device", "?"))]}
        return {"name": self.name, "mode": self.mode, "fp8": self.fp8, "readout": readout,
                "fp8_kernel": getattr(self.scorer, "fp8_mode", None),
                "devices": [str(d) for d in getattr(self.scorer, "devices", [])]}
