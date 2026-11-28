"""pplx-decider backend: wraps decision_models/pplx/scorer.py (forked or fast scoring, optional FP8).

Works with pplx-decider-v1.2 (27B) and pplx-decider-flash-v1.3 (4B); the checkpoint picks the model, and its name is
recorded in describe() (so runs with different models never mix). Needs the pplx environment ($WORK_DIR/pplx/.venv
from decision_models/pplx/setup.sh) and the checkpoint.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from .base import BinaryRequest, ChoiceRequest, DecisionModel, Result, Usage, render

PPLX_DIR = Path(__file__).resolve().parents[4] / "decision_models" / "pplx"


class PplxDecider(DecisionModel):
    name = "pplx-decider"

    def __init__(self, checkpoint=None, mode="fast", fp8=False, devices=None, budget=16384, scorer=None):
        """mode: "fast" (shortened branches) or "forked" (see decision_models/README.md). scorer: a built Scorer
        (for tests); otherwise one is loaded from `checkpoint` (default $PPLX_CKPT)."""
        if mode not in ("fast", "forked"):
            raise ValueError("mode must be 'fast' or 'forked': the other modes are for checking only")
        self.mode, self.fp8 = mode, fp8
        if scorer is None:
            if str(PPLX_DIR) not in sys.path:
                sys.path.insert(0, str(PPLX_DIR))
            from scorer import Scorer
            checkpoint = checkpoint or os.environ.get("PPLX_CKPT")
            if not checkpoint:
                raise ValueError("no checkpoint: set decider.pplx.checkpoint or $PPLX_CKPT")
            scorer = Scorer(checkpoint, devices=devices, budget=budget, fp8=fp8)
        self.scorer = scorer
        self.name = getattr(scorer, "model_name", None) or self.name

    def binary(self, requests: list[BinaryRequest]) -> Result:
        out, usage = [], Usage()
        for r in requests:
            s = self.scorer.score(render(r.query, r.candidates), r.questions(), self.mode)
            out.append(s["p"])
            usage += Usage(1, len(r.candidates), s["tokens"], s["seconds"])
        return Result(out, usage)

    def choice(self, requests: list[ChoiceRequest]) -> Result:
        out, usage = [], Usage()
        for r in requests:
            s = self.scorer.choice(render(r.query, r.options), r.question, [o.label for o in r.options])
            out.append(s["p"])
            usage += Usage(1, 1, s["tokens"], s["seconds"])
        return Result(out, usage)

    def count_tokens(self, text: str) -> int:
        return len(self.scorer.tok(text, add_special_tokens=False)["input_ids"])

    def describe(self) -> dict:
        return {"name": self.name, "mode": self.mode, "fp8": self.fp8,
                "fp8_kernel": getattr(self.scorer, "fp8_mode", None),
                "devices": [str(d) for d in getattr(self.scorer, "devices", [])]}
