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
    # topics_exemplars: the same partition, labelled by exemplar pages of each child's own pages (a stand-in labeler
    # here; e5 centroids on the cluster); the subcategory text is kept for the record only
    sys.path.insert(0, str(ROOT / "scripts"))
    import resplit_sim
    import topic_sim
    segs = resplit_sim.match_nodes(out, [run / "calls_splitt.jsonl"])
    by_text = json.loads((run / "tree_splitt_topics.json").read_text())

    def labeler(own):
        assert len({topic_of[p] for p in own} - {"chemistry"}) == 1    # a child's own pages: one topic (+ None pages)
        return sorted(own)[:3], "pages " + " ".join(map(str, sorted(own)[:3]))
    t, done, _ = topic_sim.rebuild(out, segs, proposals, config(), single=False, exemplar_label=labeler)
    kids, ref = t["categories"][0]["children"]["categories"], by_text["categories"][0]["children"]["categories"]
    assert [k["members"] for k in kids] == [k["members"] for k in ref]  # same partition as topics
    assert all(k["label"].startswith("pages ") and k["topic"] in proposals[(0,)] for k in kids)
    assert all("label_kind" not in k and k["exemplars"] == sorted(k["exemplars"]) for k in kids)
    # topics_other: the None pages (chemistry) form a third child, Other, instead of joining a subcategory
    t, done, _ = topic_sim.rebuild(out, segs, proposals, config(), single=False,
                                   exemplar_label=lambda own: (sorted(own)[:3], "x"), other=True)
    kids = t["categories"][0]["children"]["categories"]
    assert len(kids) == 3 and kids[-1]["topic"].startswith("Other")
    chem = {p for p in parent if topic_of[p] == "chemistry"}
    assert chem <= {int(m) for m in kids[-1]["members"]} and all(topic_of[x] == "chemistry" for x in kids[-1]["exemplars"])
    assert not chem & {int(m) for k in kids[:2] for m in k["members"]}
    assert {int(m) for k in kids for m in k["members"]} == parent and done[0][5] == pytest.approx(1 / 3)


def test_parse_topics_pipe_separated_names_with_dashes():
    """[114, 13] in split2t2: one line, " | " between items, a dash inside each name; all names parsed as the shared
    prefix and deduplicated to one."""
    raw = ("Twenty One Pilots songs - Albums: albums such as Trench.   | Twenty One Pilots songs - Singles: singles "
           "such as Ride.   | Twenty One Pilots songs - Collaborations: songs featuring other artists.")
    got = parse_topics(raw, 10)
    assert [t.split(":")[0] for t in got] == ["Twenty One Pilots songs - Albums", "Twenty One Pilots songs - Singles",
                                             "Twenty One Pilots songs - Collaborations"]


def test_split_topics_final_two_label_channels(fake):
    """split_jev(topics_final=True): the proposed subcategories are the children; the first step is final (no
    represent / merge / membership calls); None pages go to their best subcategory; children carry the subcategory
    text as qwen_label and are labelled by exemplar pages from exemplar_pick."""
    from jev_rag.build import label_text
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}               # chemistry pages answer None (1/3)
    cfg = config()
    cfg["topic_guard"] = {"none_max": 0.5, "largest_max": 0.8}
    picked = []

    def pick(own):
        picked.append(sorted(own))
        return sorted(own)[:cfg["e"]]
    out, log = split_jev(tree, SaysNoneForChemistry(fake), cfg, pages, max_leaf=50, say=quiet, proposals=proposals,
                         topics_final=True, exemplar_pick=pick)
    assert {r["step"] for r in log.rows} == {"assign_topic"}           # nothing after the first step
    kids = out["categories"][0]["children"]["categories"]
    assert [k["qwen_label"] for k in kids] == proposals[(0,)]
    parent = {int(m) for m in out["categories"][0]["members"]}
    assert {int(m) for k in kids for m in k["members"]} == parent        # None pages placed too
    for k in kids:
        want = "australia" if k["qwen_label"] == TOPIC_TEXT[1] else "sport"
        assert {p for p in parent if topic_of[p] == want} <= {int(m) for m in k["members"]}
        assert k["exemplars"] == sorted(k["exemplars"]) and k["label"] == label_text(pages, k["exemplars"], cfg)
        assert k["size"] == len(k["members"])
    assert len(picked) == 2 and out["stats"]["split"]["topics_final"] is True
    st = out["categories"][0]["children"]["stats"]
    assert st["mode"] == "topics_final" and st["proposed"]["none_share"] == pytest.approx(1 / 3)


def test_split_topics_final_exemplars_from_flash_represent(fake):
    """Default (as split_tree runs it): each child's exemplars come from Flash's represent step over the child's own
    pages (parent label pages barred only with bar_parent, as in every split); no merge / membership calls."""
    from jev_rag.build import label_text
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    cfg = config()
    cfg["topic_guard"] = {"none_max": 0.5, "largest_max": 0.8}
    out, log = split_jev(tree, SaysNoneForChemistry(fake), cfg, pages, max_leaf=50, say=quiet,
                         proposals={(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}, topics_final=True)
    assert {r["step"] for r in log.rows} == {"assign_topic", "represent"}
    for k in out["categories"][0]["children"]["categories"]:
        want = "australia" if k["qwen_label"] == TOPIC_TEXT[1] else "sport"
        assert k["exemplars"] and all(topic_of[x] == want for x in k["exemplars"])
        assert k["pivot"] == k["exemplars"][0] and set(k["exemplars"]) <= {int(m) for m in k["members"]}
        assert k["label"] == label_text(pages, k["exemplars"], cfg)


def test_split_topics_final_other_child(fake):
    """topics_other: pages whose top choice is None form an Other child (Flash-picked exemplars from its own pages);
    its qwen_label names the parent and the subcategories it is not; the none_max guard does not apply."""
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    tree["categories"][0]["qwen_label"] = "Pages about Australia, sport and chemistry."
    cfg = config()
    cfg["topic_guard"] = {"none_max": 0.2, "largest_max": 0.8}         # 1/3 None: would fail without Other
    proposals = {(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}
    out, log = split_jev(tree, SaysNoneForChemistry(fake), cfg, pages, max_leaf=50, say=quiet, proposals=proposals,
                         topics_final=True, topics_other=True)
    kids = out["categories"][0]["children"]["categories"]
    assert len(kids) == 3 and kids[-1].get("other") and not any(k.get("other") for k in kids[:2])
    assert kids[-1]["qwen_label"].startswith("Pages about Australia, sport and chemistry, that fit none of")
    assert all(TOPIC_TEXT[i].split(":")[0] in kids[-1]["qwen_label"] for i in (1, 3))
    chem = {p for p in map(int, out["categories"][0]["members"]) if topic_of[p] == "chemistry"}
    assert chem <= {int(m) for m in kids[-1]["members"]}
    assert not chem & {int(m) for k in kids[:2] for m in k["members"]}
    assert all(topic_of[x] == "chemistry" for x in kids[-1]["exemplars"])
    st = out["categories"][0]["children"]["stats"]
    assert st["mode"] == "topics_final_other" and st["proposed"]["other"] == pytest.approx(1 / 3)
    assert out["stats"]["split"]["topics_other"] is True


def test_split_topics_final_guard_leaves_a_leaf(fake):
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    cfg = config()
    cfg["topic_guard"] = {"none_max": 0.2, "largest_max": 0.8}         # 1/3 None: over the cap
    out, _ = split_jev(tree, SaysNoneForChemistry(fake), cfg, pages, max_leaf=50, say=quiet,
                       proposals={(0,): [TOPIC_TEXT[1], TOPIC_TEXT[3]]}, topics_final=True)
    assert "children" not in out["categories"][0]
    ns = out["stats"]["split"]["not_split"]
    assert ns[0]["path"] == [0] and ns[0]["reason"].startswith("proposal failed: None for 33%")


def test_propose_with_qwen_labels():
    """--qwen-labels: a category's qwen_label is shown instead of its exemplar label, with the partition prompt; a
    category without one is described first, from its most typical titles."""
    pages, topic_of = corpus(per_topic=30)
    tree = two_category_tree(pages, topic_of)
    tree["categories"][1]["qwen_label"] = "Music and space: pages about bands and planets"
    for i, p in enumerate(sorted(tree["categories"][0]["members"], key=int)):
        tree["categories"][0]["members"][p] = 1.0 - i / 1000            # typical order = page order
    cfg = copy.deepcopy(load_config()["build"])
    cfg["proposer"].update(pages_per_topic=20, min_topics=2, max_topics=4, sample_titles=10)
    seen, described = [], []

    def generate(prompts):
        seen.extend(prompts)
        return ["Alpha: first kind\nBeta: second kind"] * len(prompts)

    def describe(title_lists):
        described.extend(title_lists)
        return ["Australia, sport and chemistry: a mixed group"] * len(title_lists)
    titles = {p: pages[p].title for p in pages}
    res = propose(tree, titles, cfg, generate, max_leaf=50, log=quiet, qwen_labels=True, describe=describe)
    rows = {tuple(r["path"]): r for r in res["categories"]}
    assert rows[(0,)]["qwen_label_source"] == "described" and rows[(1,)]["qwen_label_source"] == "tree"
    first = sorted(tree["categories"][0]["members"], key=int)[:10]
    assert described == [[titles[int(p)] for p in first]]                # most typical titles, at most sample_titles
    assert "Australia, sport and chemistry" in seen[0] and "Label 0" not in seen[0]
    assert "Music and space" in seen[1] and "Label 1" not in seen[1]
    assert all("partition them" in s for s in seen)
    with pytest.raises(ValueError):
        propose(tree, titles, cfg, generate, max_leaf=50, log=quiet, qwen_labels=True)
