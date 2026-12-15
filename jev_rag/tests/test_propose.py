"""CPU tests of option B for splits (PILOT_V3.md, "LLM-proposed subcategories")."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from jev_rag.config import load_config
from jev_rag.propose import leaves_to_split, n_topics, parse_topics, propose
from jev_rag.split import leaves, split_jev
from decision_rag.deciders import load_decider
from test_build import TOPICS, config, corpus

ROOT = Path(__file__).resolve().parents[1]
quiet = lambda *_: None  # noqa: E731
TOPIC_TEXT = [f"{t.title()}: pages about {' '.join(v)}" for t, v in TOPICS.items()]


@pytest.fixture
def fake():
    return load_decider(load_config(), backend="fake")


def test_parse_topics_formats():
    raw = """<think>x</think>Here are the subcategories:
1. **Film actors**: actors known mainly for film roles.
2) Television actors - actors known for TV series.
- Stage actors: theatre performers
Other: everything else
Film actors: a duplicate
Voice actors: anime and animation dubbing."""
    got = parse_topics(raw, 10)
    assert [t.split(":")[0] for t in got] == ["Film actors", "Television actors", "Stage actors", "Voice actors"]
    assert parse_topics(raw, 2) == got[:2]
    assert parse_topics("no list here", 5) == []


def two_category_tree(pages, topic_of):
    music_space = [p for p in pages if topic_of[p] in ("music", "space")]
    rest = [p for p in pages if topic_of[p] not in ("music", "space")]
    cat = lambda i, ids: {"id": i, "pivot": ids[0], "exemplars": ids[:3], "label": f"Label {i}",  # noqa: E731
                          "members": {str(p): 1.0 for p in ids}, "size": len(ids)}
    return {"categories": [cat(0, rest), cat(1, music_space)], "stats": {}}


def test_propose_asks_for_every_leaf_over_max_leaf():
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)                     # sizes 90 and 60
    cfg = copy.deepcopy(load_config()["build"])
    cfg["proposer"].update(pages_per_topic=20, min_topics=2, max_topics=4, sample_titles=10)
    assert [p for p, _ in leaves_to_split(tree, 50)] == [(0,), (1,)]
    assert n_topics(90, cfg) == 4 and n_topics(30, cfg) == 2
    seen = []

    def generate(prompts):
        seen.extend(prompts)
        return ["Alpha: first kind\nBeta: second kind\nGamma: third kind\nDelta: fourth\nEpsilon: fifth"] * len(prompts)

    res = propose(tree, {p: pages[p].title for p in pages}, cfg, generate, max_leaf=70, log=quiet)
    assert [r["path"] for r in res["categories"]] == [[0]] and res["max_leaf"] == 70
    r = res["categories"][0]
    assert r["b"] == 4 and len(r["topics"]) == 4                  # capped at b
    assert "Label 0" in seen[0] and "at most 4 subcategories" in seen[0]
    shown = seen[0].split("Sample of the page titles:\n")[1].splitlines()
    assert len(shown) == 10 and all(t in {pg.title for pg in pages.values()} for t in shown)   # sample_titles


def test_split_from_proposed_subcategories(fake):
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    cfg = config()
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3], TOPIC_TEXT[4]]}       # australia, sport, chemistry
    out, log = split_jev(tree, fake, cfg, pages, max_leaf=50, say=quiet, proposals=proposals, floor_ratio=0.5)
    kids = out["categories"][0]["children"]
    assert len(kids["categories"]) == 3
    for k in kids["categories"]:                                  # each child one topic
        assert len({topic_of[int(m)] for m in k["members"]}) == 1 and k["size"] == 30
    st = kids["stats"]
    assert st["proposed"]["topics"] == proposals[(0,)] and st["proposed"]["none_share"] == 0
    assert st["min_clusters"] == 2                                # round(3 * 0.5)
    assert "children" not in out["categories"][1]                 # over max_leaf, but no proposal
    assert out["stats"]["split"]["not_split"] == [{"path": [1], "size": 60, "reason": "no proposal"}]
    assert out["stats"]["split"]["proposals"] is True
    assert any(r["step"] == "assign_topic" and r["options"][-1] == "None" for r in log.rows)
    assert len(leaves(out)["categories"]) == 4


class SaysNoneForChemistry:
    """The fake model, except that a chemistry page asked to pick a subcategory puts its mass on "None" (the fake
    model alone ties when a page shares no words with any option, and a tie goes to the first option)."""
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, k):
        return getattr(self.inner, k)

    def choices(self, requests):
        res = self.inner.choices(requests)
        for r, rows in zip(requests, res.p):
            if r.options[-1].label != "None" or not r.options[0].label.startswith("Subcategory"):
                continue
            for i, q in enumerate(r.questions):
                if any(w in q for w in TOPICS["chemistry"]):
                    rows[i] = [0.0] * (len(r.options) - 1) + [1.0]
        return res


def test_none_pages_are_placed_by_the_final_membership(fake):
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}               # nothing for the chemistry pages
    out, _ = split_jev(tree, SaysNoneForChemistry(fake), config(), pages, max_leaf=50, say=quiet,
                       proposals=proposals)
    kids = out["categories"][0]["children"]
    assert kids["stats"]["proposed"]["none_share"] == pytest.approx(1 / 3)   # the 30 chemistry pages of 90
    placed = {m for k in kids["categories"] for m in k["members"]}
    assert placed == set(out["categories"][0]["members"])         # yet every page ends in a child


def test_diagnose_reads_a_proposal_split(fake, tmp_path):
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    cfg = config()
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3], TOPIC_TEXT[4]], (1,): [TOPIC_TEXT[0], TOPIC_TEXT[2]]}
    out, log = split_jev(tree, fake, cfg, pages, max_leaf=50, say=quiet, proposals=proposals)
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree_splitt.json").write_text(json.dumps(out))
    (run / "calls_splitt.jsonl").write_text("\n".join(json.dumps(r) for r in log.rows) + "\n")
    res = subprocess.run([sys.executable, "scripts/split_diagnose.py", "--run", "t", "--name", "splitt", "--tau",
                          str(cfg["merge"]["tau"])], cwd=ROOT, env={**os.environ, "JEV_DIR": str(tmp_path / "jev")},
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "mean over 2 splits" in res.stdout, res.stdout


@pytest.mark.parametrize("raw", [
    "Name: Film actors\nActors known for film roles.\n\nName: TV actors\nActors known for series.",
    "Name: Film actors\nDescription: actors known for film roles.\nName: TV actors\nDescription: series.",
    "Name: Film actors: actors known for film roles.\nName: TV actors: actors known for series.",
    "**Name:** Film actors\n**Description:** film roles\n\n**Name:** TV actors\n**Description:** series",
    "Here are the subcategories:\nFilm actors: actors known for film roles.\nTV actors: actors known for series.",
])
def test_parse_topics_when_the_model_copies_the_format(raw):
    """Qwen copied the prompt's "Name: ..." template literally (pilot30k-pp, 2026-12-14): every name was "Name"."""
    assert [t.split(":")[0] for t in parse_topics(raw, 10)] == ["Film actors", "TV actors"]


def test_topic_sim_labels_children_by_proposals(fake, tmp_path):
    """scripts/topic_sim.py: the children become the proposed subcategories, labelled by their text, placed by the
    logged first step (None dropped, so "None" pages go to their best subcategory); every page stays under its
    parent; topics_single gives one child per page; the tree says its children are text-labelled."""
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}               # chemistry pages answer None
    out, log = split_jev(tree, SaysNoneForChemistry(fake), config(), pages, max_leaf=50, say=quiet,
                         proposals=proposals)
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree_splitt.json").write_text(json.dumps(out))
    (run / "calls_splitt.jsonl").write_text("\n".join(json.dumps(r) for r in log.rows) + "\n")
    (run / "proposals_splitt.json").write_text(json.dumps(
        {"categories": [{"path": list(p), "topics": t} for p, t in proposals.items()]}))
    res = subprocess.run([sys.executable, "scripts/topic_sim.py", "--run", "t", "--name", "splitt", "--variants",
                          "topics", "topics_single"], cwd=ROOT, env={**os.environ, "JEV_DIR": str(tmp_path / "jev")},
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "None  33%" in res.stdout, res.stdout
    parent = {int(m) for m in out["categories"][0]["members"]}
    for v in ("topics", "topics_single"):
        t = json.loads((run / f"tree_splitt_{v}.json").read_text())
        assert t["stats"]["child_label_kind"] == "description"
        assert t["categories"][1] == out["categories"][1]              # no proposal: kept as built
        kids = t["categories"][0]["children"]["categories"]
        assert [k["label"] for k in kids] == proposals[(0,)]
        assert {int(m) for k in kids for m in k["members"]} == parent
        for k in kids:                                                # each topic's own pages are in it
            want = "australia" if k["label"] == TOPIC_TEXT[1] else "sport"
            assert {p for p in parent if topic_of[p] == want} <= {int(m) for m in k["members"]}
            assert k["size"] == len(k["members"])
        if v == "topics_single":
            assert all(sum(str(p) in k["members"] for k in kids) == 1 for p in parent)
