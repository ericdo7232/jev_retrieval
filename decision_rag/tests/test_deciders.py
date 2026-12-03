import os
import sys
from pathlib import Path

import pytest

from decision_rag.deciders import (BinaryRequest, Candidate, ChoiceRequest, SharedChoiceRequest, Usage, load_decider,
                                   render, render_options)

PAGE_Q = "Is the information needed to answer the user's question on {label}?"
ASSIGN_Q = "Which reference page is this page most similar to in topic? Page: {page}"


def assign_request():
    """jev_rag's assign step in miniature: pages pick their most similar pivot."""
    return SharedChoiceRequest(
        header="Reference pages:",
        options=[Candidate("Pivot 1", "Hey Jude. A song by the Beatles."),
                 Candidate("Pivot 2", "Canberra. The capital city of Australia."),
                 Candidate("Pivot 3", "Mercury. The smallest planet.")],
        questions=[ASSIGN_Q.format(page=p) for p in ["Let It Be. A song by the Beatles.",
                                                     "Sydney. The largest city of Australia.",
                                                     "Venus. The second planet from the Sun."]])


def test_render_options_lists_the_options_under_the_header():
    assert render_options("Reference pages:", assign_request().options) == (
        "Reference pages:\nPivot 1: Hey Jude. A song by the Beatles.\n"
        "Pivot 2: Canberra. The capital city of Australia.\nPivot 3: Mercury. The smallest planet.")
    grouped = [Candidate("Category 1", "Hey Jude", "Music"), Candidate("Category 2", "Canberra", "Places")]
    assert render_options("Categories:", grouped) == "Categories:\n\nMusic\nCategory 1: Hey Jude\n\nPlaces\nCategory 2: Canberra"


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
    m = d.choices([assign_request()])
    assert len(m.p) == 1 and len(m.p[0]) == 3 and all(abs(sum(p) - 1) < 1e-9 for p in m.p[0])
    assert [max(range(3), key=p.__getitem__) for p in m.p[0]] == [0, 1, 2]  # Beatles, Australia, planet
    assert m.usage.requests == 1 and m.usage.questions == 3 and m.usage.tokens > 0


# ---------------------------------------------------------------- pplx backend on a tiny random model

CKPTS = [c for c in os.environ.get("PPLX_TEST_CKPT", "").split(os.pathsep) if c]


PPLX_CHECK = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3]]
from test_fp8 import tiny_scorer
from test_deciders import page_request, assign_request
from decision_rag.deciders import ChoiceRequest, render, render_options
from decision_rag.deciders.pplx import PplxDecider
s = tiny_scorer(sys.argv[4])
for mode in ("fast", "forked"):  # choices: the scorer's shared-context multiple choice, per request
    a = assign_request()
    m = PplxDecider(scorer=s, mode=mode).choices([a, a])
    ref = s.choices(render_options(a.header, a.options), a.questions, ["Pivot 1", "Pivot 2", "Pivot 3"], mode)
    assert m.p == [ref["p"], ref["p"]] and m.usage.tokens == 2 * ref["tokens"] and m.usage.questions == 6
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


ISOLATED_CHECK = """
import sys
sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3]]
from test_fp8 import tiny_scorer, tiny_package
from test_deciders import page_request
from decision_rag.deciders import BinaryRequest, ChoiceRequest, render
from decision_rag.deciders.pplx import PplxDecider
s = tiny_scorer(sys.argv[4])
if s.protocol < 4:
    try:
        PplxDecider(checkpoint=sys.argv[4], mode="isolated")
        raise AssertionError("isolated accepted on a v3 checkpoint")
    except ValueError:
        print("ok")
    sys.exit()
pkg = tiny_package(sys.argv[4])
d = PplxDecider(package=pkg, mode="isolated")
desc = d.describe()
assert desc["name"] == s.model_name and desc["mode"] == "isolated" and desc["implementation"] == "package"
req = page_request()
one = BinaryRequest(req.query, req.candidates[:1], req.question)

# One question: isolated is the evaluated computation (separate), so it equals our exact mode.
r = d.binary([one])
exact = s.score(render(one.query, one.candidates), one.questions(), "exact")
assert abs(r.p[0][0] - exact["p"][0]) < 1e-4, (r.p, exact["p"])

# Several questions: one sequence per request; the answers are the package's own.
r = d.binary([req, one])
direct = pkg.decide([PplxDecider.binary_request(req), PplxDecider.binary_request(one)])
assert r.p[0] == [direct[0]["answers"][f"q{i}"]["noul"] for i in range(3)] and len(r.p[1]) == 1
assert r.usage.requests == 2 and r.usage.questions == 4
assert r.usage.tokens == sum(x["usage"]["input_tokens"] for x in direct)
assert direct[0]["usage"]["sequences"] == 1
# ... and they differ from the separate answers (the state sees every question), but only through the state.
exact3 = s.score(render(req.query, req.candidates), req.questions(), "exact")
assert max(abs(a - b) for a, b in zip(r.p[0], exact3["p"])) > 1e-6

# Over max_length: the package splits the questions into halves, each part re-reading the whole state.
first = PplxDecider.binary_request(req)
first["questions"] = {"q0": first["questions"]["q0"]}
small = tiny_package(sys.argv[4], max_length=len(s.request_ids(first)) + 2)   # room for one question only
split = PplxDecider(package=small, mode="isolated").binary([req])
resp = small.decide(PplxDecider.binary_request(req))
assert resp["usage"]["sequences"] == 3 and len(split.p[0]) == 3
assert max(abs(a - b) for a, b in zip(split.p[0], exact3["p"])) < 1e-4  # one question per part: separate

# Over key_budget (questions x state tokens): our split, same rule; one question per part here, so separate again.
n_state = d.count_tokens(first["state"])
kb = PplxDecider(package=pkg, mode="isolated", key_budget=n_state)
parts = kb._parts(PplxDecider.binary_request(req))
assert [len(p["questions"]) for p in parts] == [1, 1, 1] and all(p["state"] == first["state"] for p in parts)
by_keys = kb.binary([req, one])
assert max(abs(a - b) for a, b in zip(by_keys.p[0], exact3["p"])) < 1e-4 and len(by_keys.p[1]) == 1
assert by_keys.usage.tokens > r.usage.tokens  # each part re-reads the state
assert PplxDecider(package=pkg, mode="isolated", key_budget=2 * n_state)._parts(PplxDecider.binary_request(req))[0]["questions"].keys() == {"q0", "q1"}

# isolated-fast with key_budget null: the whole request is one sequence, the package's answers.
# (On CPU the package runs its reference path; the merged attention itself is tested in decision_models.)
mf = PplxDecider(package=pkg, mode="isolated-fast", key_budget=None)
assert mf.key_budget is None and mf.describe()["mode"] == "isolated-fast" and mf.describe()["key_budget"] is None
assert mf._parts(PplxDecider.binary_request(req)) == [PplxDecider.binary_request(req)]
whole = mf.binary([req, one])
assert whole.p == r.p and whole.usage.tokens == r.usage.tokens
import iso_merged
assert not iso_merged.enabled()  # switched off again after each call
# ... and with a key_budget, the same parts as isolated (so the same computation).
mk = PplxDecider(package=pkg, mode="isolated-fast", key_budget=n_state)
assert mk._parts(PplxDecider.binary_request(req)) == kb._parts(PplxDecider.binary_request(req))
assert mk.binary([req, one]).p == by_keys.p
try:
    PplxDecider(package=pkg, mode="isolated", key_budget=None)
    raise AssertionError("isolated without key_budget accepted")
except ValueError:
    pass

# Multiple choice: one question, so the package and our scorer compute the same thing.
c = d.choice([ChoiceRequest(req.query, req.candidates, "Which page has the answer?")])
ours = s.choice(render(req.query, req.candidates), "Which page has the answer?", ["Page 1", "Page 2", "Page 3"])
assert max(abs(a - b) for a, b in zip(c.p[0], ours["p"])) < 1e-4 and abs(sum(c.p[0]) - 1) < 1e-5
# Shared-context multiple choice through the package: one question is the one-request choice() again; several are
# the package's own answers, one sequence per request.
from test_deciders import assign_request
from decision_rag.deciders import SharedChoiceRequest, render_options
a = assign_request()
labels = [o.label for o in a.options]
single = SharedChoiceRequest(a.header, a.options, a.questions[:1])
m1 = d.choices([single])
ours = s.choice(render_options(a.header, a.options), a.questions[0], labels)
assert max(abs(x - y) for x, y in zip(m1.p[0][0], ours["p"])) < 1e-4
m = d.choices([a])
direct = pkg.decide(PplxDecider.choices_request(a))
assert m.p[0] == [[direct["answers"][f"q{i}"]["probabilities"][o] for o in labels] for i in range(3)]
assert m.usage.questions == 3 and all(abs(sum(p) - 1) < 1e-5 for p in m.p[0])
assert d.count_tokens("Hey Jude") > 0
try:
    PplxDecider(package=pkg, mode="isolated", fp8=True)
    raise AssertionError("fp8 accepted")
except ValueError:
    pass
print("ok")
"""


def run_check(script, ckpt):
    """In a subprocess: torch can deadlock on macOS after faiss (other tests) has used OpenMP in this process."""
    import subprocess
    here = Path(__file__).resolve().parent
    paths = [str(here.parents[1] / "decision_models" / "tests"), str(here), str(here.parent / "src")]
    r = subprocess.run([sys.executable, "-c", script, *paths, ckpt], capture_output=True, text=True, timeout=600,
                       env={**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE"})
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]


@pytest.mark.skipif(not CKPTS, reason="set PPLX_TEST_CKPT to the checkpoint's small files")
@pytest.mark.parametrize("ckpt", CKPTS, ids=lambda c: Path(c).name)
def test_pplx_decider_matches_the_scorer(ckpt):
    run_check(PPLX_CHECK, ckpt)


@pytest.mark.skipif(not CKPTS, reason="set PPLX_TEST_CKPT to the checkpoint's small files")
@pytest.mark.parametrize("ckpt", CKPTS, ids=lambda c: Path(c).name)
def test_isolated_mode_runs_the_package_as_shipped(ckpt):
    run_check(ISOLATED_CHECK, ckpt)
