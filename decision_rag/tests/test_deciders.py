import os
import sys
from pathlib import Path

import pytest

from decision_rag.deciders import (BinaryRequest, Candidate, ChoiceRequest, Usage, load_decider, render)

PAGE_Q = "Is the information needed to answer the user's question on {label}?"


def page_request():
    return BinaryRequest(
        query="who wrote hey jude",
        candidates=[Candidate("Page 1", "Hey Jude", "Topic 3: Songs by the Beatles"),
                    Candidate("Page 2", "Let It Be", "Topic 3: Songs by the Beatles"),
                    Candidate("Page 3", "Canberra", "Topic 8: Capital cities")],
        question=PAGE_Q)


def test_render_groups_candidates_under_their_parents():
    assert render("who wrote hey jude", page_request().candidates) == (
        "User question: who wrote hey jude\n"
        "\nTopic 3: Songs by the Beatles\nPage 1: Hey Jude\nPage 2: Let It Be\n"
        "\nTopic 8: Capital cities\nPage 3: Canberra")
    assert render("q", [Candidate("Topic 1", "Rivers")]) == "User question: q\n\nTopic 1: Rivers"


def test_questions_fill_in_the_label():
    assert page_request().questions()[2] == "Is the information needed to answer the user's question on Page 3?"


def test_usage_adds_up():
    u = Usage(1, 3, 100, 0.5) + Usage(2, 4, 50, 0.25)
    assert (u.requests, u.questions, u.tokens, u.seconds, u.cost) == (3, 7, 150, 0.75, None)
    assert (Usage(cost=0.01) + Usage(cost=0.02)).cost == pytest.approx(0.03)


def test_load_decider_picks_the_backend(cfg):
    assert load_decider(cfg, backend="fake").name.startswith("fake")
    with pytest.raises(ValueError):
        load_decider(cfg, backend="nope")
    with pytest.raises(NotImplementedError):
        load_decider(cfg, backend="jev")


def test_fake_decider_prefers_matching_candidates(cfg):
    d = load_decider(cfg, backend="fake")
    r = d.binary([page_request(), page_request()])
    assert len(r.p) == 2 and r.p[0][0] > r.p[0][2] and r.usage.requests == 2 and r.usage.questions == 6
    c = d.choice([ChoiceRequest("who wrote hey jude", page_request().candidates, "Which page?")])
    assert abs(sum(c.p[0]) - 1) < 1e-9 and max(range(3), key=c.p[0].__getitem__) == 0


# ---------------------------------------------------------------- pplx backend on a tiny random model

CKPTS = [c for c in os.environ.get("PPLX_TEST_CKPT", "").split(os.pathsep) if c]


PPLX_CHECK = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3]]
from test_fp8 import tiny_scorer
from test_deciders import page_request
from decision_rag.deciders import ChoiceRequest, render
from decision_rag.deciders.pplx import PplxDecider
s = tiny_scorer(sys.argv[4])
d = PplxDecider(scorer=s, mode="fast")
assert d.describe()["name"] == s.model_name
req = page_request()
r = d.binary([req])
direct = s.score(render(req.query, req.candidates), req.questions(), "fast")
assert r.p[0] == direct["p"] and r.usage.tokens == direct["tokens"] and r.usage.questions == 3
c = d.choice([ChoiceRequest(req.query, req.candidates, "Which page has the answer?")])
assert len(c.p[0]) == 3 and abs(sum(c.p[0]) - 1) < 1e-5
assert d.count_tokens("Hey Jude") > 0 and d.describe()["mode"] == "fast"
try:
    PplxDecider(scorer=s, mode="exact")
    raise AssertionError("exact mode accepted")
except ValueError:
    pass
print("ok")
"""


@pytest.mark.skipif(not CKPTS, reason="set PPLX_TEST_CKPT to the checkpoint's small files")
@pytest.mark.parametrize("ckpt", CKPTS, ids=lambda c: Path(c).name)
def test_pplx_decider_matches_the_scorer(ckpt):
    """In a subprocess: torch can deadlock on macOS after faiss (other tests) has used OpenMP in this process."""
    import subprocess
    here = Path(__file__).resolve().parent
    paths = [str(here.parents[1] / "decision_models" / "tests"), str(here), str(here.parent / "src")]
    r = subprocess.run([sys.executable, "-c", PPLX_CHECK, *paths, ckpt], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"})
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
