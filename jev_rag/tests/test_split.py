"""CPU tests of version 3 (PILOT_V3.md): splitting large categories and routing through two levels."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jev_rag.build import build_tree
from jev_rag.config import load_config
from jev_rag.route import gold_categories, gold_positions
from jev_rag.split import (categories_at, child_accuracy, child_settings, default_max_leaf, flash_child_scores, leaves,
                           matched_leaf_size, path_scores, split_jev, split_kmeans)
from decision_rag.deciders import load_decider
from test_build import config, corpus
from test_route import QUESTIONS, topic_tree

ROOT = Path(__file__).resolve().parents[1]
quiet = lambda *_: None  # noqa: E731


@pytest.fixture
def fake():
    return load_decider(load_config(), backend="fake")


def test_child_settings_scale_with_the_node():
    cfg = load_config()["build"]
    assert (child_settings(cfg, 300)["r"], child_settings(cfg, 300)["merge"]["min_clusters"]) == (6, 2)
    assert (child_settings(cfg, 1000)["r"], child_settings(cfg, 1000)["merge"]["min_clusters"]) == (20, 5)
    assert child_settings(cfg, 50)["r"] == 4 and child_settings(cfg, 10 ** 6)["r"] == 200
    assert cfg["r"] == 200 and cfg["merge"]["min_clusters"] == 50                  # the root's settings untouched
    c = child_settings(cfg, 758, pages_per_pivot=25, floor_ratio=0.5)            # split2: more pivots, less merging
    assert (c["r"], c["merge"]["min_clusters"]) == (30, 15)


def test_child_settings_fixed_fan_out():
    cfg = load_config()["build"]
    for n in (300, 758, 1800, 10 ** 5):                                       # the same whatever the node's size
        c = child_settings(cfg, n, children=6)
        assert (c["r"], c["merge"]["min_clusters"]) == (12, 6)
    c = child_settings(cfg, 1800, pages_per_pivot=25, floor_ratio=0.5, children=10)   # children wins
    assert (c["r"], c["merge"]["min_clusters"]) == (20, 10)
    c = child_settings(cfg, 7, children=6)                                    # never more pivots than pages
    assert c["r"] == 7 and c["merge"]["min_clusters"] == 6
    with pytest.raises(ValueError):
        child_settings(cfg, 300, children=1)


def test_split_jev_fixed_fan_out(fake):
    pages, _ = corpus(per_topic=30)
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    out, _ = split_jev(root, fake, cfg, pages, 12, say=quiet, max_depth=4, children=3)
    st = out["stats"]["split"]
    assert st["children"] == 3 and st["pages_per_pivot"] is None and st["floor_ratio"] is None
    splits = [c["children"] for c in categories_at(out).values() if c.get("children")]
    assert splits
    for ch in splits:
        assert ch["stats"]["r"] <= 6 and ch["stats"]["min_clusters"] <= 3
        assert len(ch["categories"]) <= 6                                   # merging stops at the floor or above
    with pytest.raises(ValueError):
        split_jev(root, fake, cfg, pages, 12, say=quiet, proposals={}, children=3)


def test_second_split_names_resolve():
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    route = importlib.import_module("route")
    assert route.tree_file("jev_split2") == "tree_split2.json"
    assert route.tree_file("embedding_split2") == "embedding_tree_split2.json"
    assert route.baseline_for("jev_split2") == "embedding_split2" and route.baseline_for("jev_split") == "embedding_split"
    assert route.tree_file("embedding_flat_split2") == "embedding_tree_flat_split2.json"
    names = {"jev", "embedding", "jev_split", "embedding_split", "jev_split2", "embedding_split2", "embedding_flat_split2",
             "embedding_split2_matched"}
    assert route.comparisons(names) == [
        ("jev", "embedding"), ("jev_split", "embedding_split"), ("jev_split", "jev"),
        ("jev_split2", "embedding_split2"), ("jev_split2", "embedding_split2_matched"),
        ("jev_split2", "embedding_flat_split2"), ("jev_split2", "jev"), ("jev_split2", "jev_split")]


def test_split_jev_splits_only_large_categories(fake):
    pages, topic_of = corpus(per_topic=30)
    for p in [p for p in pages if topic_of[p] == "chemistry"][:15]:             # one small topic: 15 pages
        del pages[p]
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    max_leaf = 25
    out, log = split_jev(root, fake, cfg, pages, max_leaf, say=quiet)
    big = [c for c in out["categories"] if c["size"] > max_leaf]
    assert big and all(c.get("children") and c["children"]["level"] == 2 for c in big)
    assert all("children" not in c for c in out["categories"] if c["size"] <= max_leaf)
    for c in big:                                         # every member of a split category is in some child
        kids = {p for k in c["children"]["categories"] for p in k["members"]}
        assert kids == set(c["members"])
    leaf = leaves(out)
    assert out["stats"]["split"]["leaves"] == len(leaf["categories"]) > len(root["categories"])
    assert "children" not in root["categories"][0]                                # input not modified
    assert default_max_leaf(root) == round(2 * np.mean([c["size"] for c in root["categories"]]))


def split_topic_tree():
    """topic_tree with the music category (pages 0..3) split into two children: {0, 1} and {2, 3}."""
    t = topic_tree()
    t["categories"][0]["children"] = {"level": 2, "stats": {}, "categories": [
        {"id": 0, "pivot": 0, "exemplars": [0], "label": "Beatles. beatles album lennon.", "members": {"0": 1, "1": 1},
         "size": 2},
        {"id": 1, "pivot": 2, "exemplars": [2], "label": "Guitar. guitar song lyrics.", "members": {"2": 1, "3": 1},
         "size": 2}]}
    return t


def test_leaves_and_two_level_scores():
    t = split_topic_tree()
    leaf = leaves(t)
    assert [(c["parent"], c["child"]) for c in leaf["categories"]] == [(0, 0), (0, 1), (1, None), (2, None)]
    assert gold_categories(leaf, QUESTIONS) == [[0], [2], [3], [1, 2]]
    root = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    s = path_scores(t, root, {(0,): {0: np.array([0.75, 0.25])}})               # question 1 was not asked
    assert np.allclose(s, path_scores(t, root, {0: {0: np.array([0.75, 0.25])}}))   # a root index = its path
    assert np.allclose(s, [[0.45, 0.15, 0.3, 0.1], [0.1, 0.1, 0.5, 0.3]])
    assert np.allclose(s.sum(1), 1)
    pos = gold_positions(s, gold_categories(leaf, QUESTIONS[:2]), leaf)          # pages read count leaves
    assert pos[0] == pytest.approx(1.5 / 12)                                       # first leaf: 2 pages


def test_children_asked_only_for_top_parents(fake):
    t = split_topic_tree()
    cfg = load_config()["build"]
    root = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9], [0.9, 0.05, 0.05]])
    got = flash_child_scores(fake, t, QUESTIONS, root, cfg, child_top=1, say=quiet)
    assert set(got) == {(0,)} and set(got[(0,)]) == {0, 3}                         # music is top 1 for q0 and q3
    acc = child_accuracy(t, QUESTIONS, got)
    assert acc["pairs"] == 2 and acc["top1"] is not None and acc["by_depth"]["1"]["pairs"] == 2


def test_split_kmeans_matches_the_leaf_size():
    pages, topic_of = corpus(per_topic=30)
    ids = sorted(pages)
    rng = np.random.default_rng(0)
    centers = {t: rng.normal(size=16) for t in set(topic_of.values())}
    x = {p: centers[topic_of[p]] + 0.3 * rng.normal(size=16) for p in ids}
    x = {p: v / np.linalg.norm(v) for p, v in x.items()}
    tree = {"categories": [                                   # two categories: one big (3 topics), one small
        {"id": 0, "label": "a", "members": {str(p): 1 for p in ids if topic_of[p] in ("music", "space", "sport")},
         "size": 90},
        {"id": 1, "label": "b", "members": {str(p): 1 for p in ids if topic_of[p] not in ("music", "space", "sport")},
         "size": 60}], "stats": {"memberships_per_page": 1.0}}
    cfg = copy.deepcopy(load_config()["build"])
    out = split_kmeans(tree, lambda p: x[p], pages, cfg, max_leaf=80, leaf_size=30, say=quiet)
    assert len(out["categories"][0]["children"]["categories"]) == 3 and "children" not in out["categories"][1]
    assert out["stats"]["split"]["leaves"] == 4
    L = matched_leaf_size([300, 120, 60, 40], 10)
    assert sum(max(1, round(s / L)) for s in [300, 120, 60, 40]) == 10
    tree["categories"][1]["size"] = 60
    m = split_kmeans(tree, lambda p: x[p], pages, cfg, max_leaf=None, leaf_size=None, say=quiet, leaves_target=5)
    assert m["stats"]["split"]["leaves"] == 5 and m["stats"]["split"]["leaves_target"] == 5
    w = split_kmeans(tree, lambda p: x[p], pages, cfg, max_leaf=None, leaf_size=None, say=quiet, leaves_target=5,
                     memberships_target=180)                              # 150 pages -> 1.2 memberships per page
    assert w["stats"]["split"]["leaves"] == 5 and abs(w["stats"]["split"]["leaf_size_mean"] * 5 - 180) <= 2


def test_route_script_two_levels_end_to_end(tmp_path):
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree.json").write_text(json.dumps(topic_tree()))
    (run / "tree_split.json").write_text(json.dumps(split_topic_tree()))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits)}
    cmd = [sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake"]
    early = subprocess.run(cmd + ["--tree", "jev_split"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert early.returncode != 0 and "route the unsplit tree first" in early.stderr
    for tree in ("jev", "jev_split"):
        out = subprocess.run(cmd + ["--tree", tree], cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    res = json.loads((run / "routing" / "jev_split__flash-choice.json").read_text())
    assert res["summary"]["categories"] == 4 and len(res["per_question"][0]["scores"]) == 4
    assert res["child_accuracy"]["pairs"] >= 1
    assert "jev_split" in out.stdout and "% pages" in out.stdout
    flat = topic_tree()                                   # a flat tree with as many categories as jev_split's leaves
    flat["categories"].append({**flat["categories"][0], "id": 3, "members": {"0": 1, "1": 1}, "size": 2})
    (run / "embedding_tree_flat_split.json").write_text(json.dumps(flat))
    out = subprocess.run(cmd + ["--tree", "embedding_flat_split"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "jev_split    vs embedding_flat_split" in out.stdout and "jev_split    vs jev " in out.stdout

    (splits / "nq_tune_confirm.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS[:3]))
    for tree in ("jev", "jev_split"):                     # held-out split: its own folder, its own root scores
        out = subprocess.run(cmd + ["--tree", tree, "--split", "tune_confirm"], cwd=ROOT, env=env, capture_output=True,
                             text=True)
        assert out.returncode == 0, out.stderr
    held = json.loads((run / "routing_tune_confirm" / "jev_split__flash-choice.json").read_text())
    assert held["settings"]["split"] == "tune_confirm" and held["summary"]["questions"] == 3
    assert json.loads((run / "routing" / "jev__flash-choice.json").read_text())["summary"]["questions"] == 4


def test_compare_runs_across_builds(tmp_path):
    """compare_runs.py reads the same tree's routing in several runs (different builds) and pairs them by question."""
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits),
           "JEV_RESULTS_DIR": str(tmp_path / "results")}
    for name in ("a", "b"):
        run = tmp_path / "jev" / "runs" / name
        run.mkdir(parents=True)
        (run / "tree.json").write_text(json.dumps(topic_tree()))
        (run / "embedding_tree.json").write_text(json.dumps(topic_tree()))
        for tree in ("jev", "embedding"):
            out = subprocess.run([sys.executable, "scripts/route.py", "--run", name, "--backend", "fake", "--tree", tree],
                                 cwd=ROOT, env=env, capture_output=True, text=True)
            assert out.returncode == 0, out.stderr
    cmd = [sys.executable, "scripts/compare_runs.py", "--trees", "a:jev", "b:jev", "a:embedding",
           "--groups", "x=0,1", "y=2", "--baseline", "embedding", "--out", "t"]
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "4 questions common to all" in out.stdout and "0 vs 1" in out.stdout and "x - y" in out.stdout
    assert "gap to the baseline" in out.stdout
    assert (tmp_path / "results" / "compare" / "t.txt").exists()
    bad = subprocess.run([sys.executable, "scripts/compare_runs.py", "--trees", "a:jev_missing"], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    assert bad.returncode != 0 and "route jev_missing in a first" in bad.stderr


def test_rescore_variants_matches_routing_the_variant(tmp_path):
    """rescore_variants.py: a membership variant scored with the source's Flash scores gives the same gold positions as
    routing the variant itself (leaf scores depend on labels, not members); an emptied, dropped child is matched by
    label; a variant with another structure is refused."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import rescore_variants as rv
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    src = split_topic_tree()
    moved = split_topic_tree()                     # page 1 moves to the guitar child, page 2 also joins the beatles one
    kids = moved["categories"][0]["children"]["categories"]
    kids[0]["members"] = {"0": 1, "2": 0.5}
    kids[1]["members"] = {"1": 1, "2": 1, "3": 1}
    for k in kids:
        k["size"] = len(k["members"])
    dropped = split_topic_tree()                   # the guitar child emptied and dropped: all music in one child
    dk = dropped["categories"][0]["children"]["categories"]
    dk[0]["members"], dk[0]["size"] = {str(i): 1 for i in range(4)}, 4
    del dk[1]
    for name, t in (("", topic_tree()), ("_split", src), ("_split_single", moved), ("_split_hub", dropped)):
        (run / f"tree{name}.json").write_text(json.dumps(t))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits),
           "JEV_RESULTS_DIR": str(tmp_path / "results")}
    for tree in ("jev", "jev_split", "jev_split_single"):
        out = subprocess.run([sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake", "--tree", tree],
                             cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr

    assert rv.leaf_map(src, moved) == [0, 1, 2, 3]
    assert rv.leaf_map(src, dropped) == [0, 2, 3]
    other = split_topic_tree()
    other["categories"][1]["children"] = copy.deepcopy(other["categories"][0]["children"])
    with pytest.raises(ValueError):
        rv.leaf_map(src, other)

    qs = json.loads((run / "routing" / "jev_split__flash-choice.json").read_text())["per_question"]
    own = json.loads((run / "routing" / "jev_split_single__flash-choice.json").read_text())["per_question"]
    got = rv.rescore(qs, rv.leaf_map(src, moved), leaves(moved))
    want = dict(zip((q["id"] for q in own), gold_positions(np.array([q["scores"] for q in own]),
                                                          [q["gold_categories"] for q in own], leaves(moved))))
    assert got == pytest.approx(want)
    assert got != rv.rescore(qs, [0, 1, 2, 3], leaves(src))          # the move changes something

    out = subprocess.run([sys.executable, "scripts/rescore_variants.py", "--run", "t", "--source", "split",
                          "--baseline", "jev"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "jev_split~single" in out.stdout and "jev_split~hub" in out.stdout and "1 empty leaves dropped" in out.stdout
    assert "jev_split~single" in out.stdout.split("McNemar p")[1]
    assert (tmp_path / "results" / "t" / "rescore_split.txt").exists()


def test_relabel_more_exemplars_and_pairings():
    import importlib
    from jev_rag.build import Page
    from jev_rag.relabel import more_exemplars, relabel
    sys.path.insert(0, str(ROOT / "scripts"))
    route = importlib.import_module("route")
    t = split_topic_tree()
    t["categories"][0]["members"] = {"0": 0.9, "1": 0.2, "2": 0.7, "3": 0.5}
    assert more_exemplars(t["categories"][0], 3) == [0, 2, 3]          # build's exemplar first, then by score
    pages = {i: Page(i, f"Title {i}", f"Sentence {i}.") for i in range(12)}
    cfg = {"label_format": "pivot_sentence", "sentence_max_words": 60}
    new = relabel(t, pages, cfg, 3)
    assert new["categories"][0]["label"] == "Title 0. Sentence 0. Also: Title 2; Title 3"
    assert new["categories"][0]["children"]["categories"][1]["exemplars"][0] == 2     # children relabelled too
    assert new["categories"][0]["members"] == t["categories"][0]["members"]         # memberships unchanged
    assert t["categories"][0]["exemplars"] == [0]                                    # input not modified
    names = {"jev", "embedding", "jev_e15", "embedding_e15", "jev_split2", "jev_split2_e15",
             "embedding_split2_matched", "embedding_split2_matched_e15"}
    pairs = route.comparisons(names)
    for x in [("jev_e15", "jev"), ("jev_e15", "embedding_e15"), ("embedding_e15", "embedding"),
              ("jev_split2_e15", "jev_split2"), ("jev_split2_e15", "embedding_split2_matched_e15"),
              ("embedding_split2_matched_e15", "embedding_split2_matched")]:
        assert x in pairs
    assert route.tree_file("embedding_split2_matched_e15") == "embedding_tree_split2_matched_e15.json"
    names |= {"embedding_root100_e15", "jev_splitf6_e15", "embedding_splitf6_matched_root100",
              "embedding_splitf6_matched_root100_e15", "embedding_splitf6_matched_e15"}
    pairs = route.comparisons(names)
    for x in [("jev_splitf6_e15", "embedding_splitf6_matched_e15"),
              ("jev_splitf6_e15", "embedding_splitf6_matched_root100_e15"),
              ("embedding_splitf6_matched_root100_e15", "embedding_splitf6_matched_root100")]:
        assert x in pairs
    assert ("jev_splitf6_e15", "embedding_splitf6_matched_root100") not in pairs     # labels never mixed
    assert route.tree_file("embedding_splitf6_matched_root100_e15") == \
        "embedding_tree_splitf6_matched_root100_e15.json"


def test_split_tree_routes_with_a_given_root(tmp_path):
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree_e3.json").write_text(json.dumps(topic_tree()))
    (run / "tree_split_e3.json").write_text(json.dumps(split_topic_tree()))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits)}
    cmd = [sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake"]
    for extra in (["--tree", "jev_e3"], ["--tree", "jev_split_e3", "--root", "jev_e3"]):
        out = subprocess.run(cmd + extra, cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    res = json.loads((run / "routing" / "jev_split_e3__flash-choice.json").read_text())
    assert res["root_scores"] == "jev_e3__flash-choice.json"


def test_kmeans_shapes_pair_and_route_with_their_own_root(tmp_path):
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    route = importlib.import_module("route")
    names = {"jev", "embedding", "jev_split2r", "embedding_split2r_matched", "embedding_split2r_matched_root100",
             "embedding_split2r_matched_root25", "embedding_root25", "embedding_split2_matched_root25"}
    pairs = [p for p in route.comparisons(names) if p[0] == "jev_split2r"]
    assert pairs == [("jev_split2r", "embedding_split2r_matched"), ("jev_split2r", "embedding_split2r_matched_root25"),
                     ("jev_split2r", "embedding_split2r_matched_root100"), ("jev_split2r", "jev")]
    assert route.tree_file("embedding_split2r_matched_root25") == "embedding_tree_split2r_matched_root25.json"

    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "embedding_tree.json").write_text(json.dumps(topic_tree()))
    other = topic_tree()                                   # a different root: the split must use its scores
    other["categories"] = other["categories"][:2] + [{**other["categories"][2], "id": 2}]
    (run / "embedding_tree_root3.json").write_text(json.dumps(other))
    shaped = split_topic_tree()
    shaped["stats"] = {"split": {"root_tree": "embedding_root3"}}
    (run / "embedding_tree_split_matched_root3.json").write_text(json.dumps(shaped))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits)}
    cmd = [sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake"]
    out = subprocess.run(cmd + ["--tree", "embedding"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    early = subprocess.run(cmd + ["--tree", "embedding_split_matched_root3"], cwd=ROOT, env=env, capture_output=True,
                           text=True)                      # embedding's scores exist, but not its own root's
    assert early.returncode != 0 and "embedding_root3__flash-choice.json missing" in early.stderr
    for tree in ("embedding_root3", "embedding_split_matched_root3"):
        out = subprocess.run(cmd + ["--tree", tree], cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    res = json.loads((run / "routing" / "embedding_split_matched_root3__flash-choice.json").read_text())
    assert res["root_scores"] == "embedding_root3__flash-choice.json" and res["summary"]["categories"] == 4


def test_split_diagnose_replays_every_split(fake, tmp_path):
    pages, _ = corpus(per_topic=30)
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    out, log = split_jev(root, fake, cfg, pages, 25, say=quiet, max_depth=3)
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree_split.json").write_text(json.dumps(out))
    with open(run / "calls_split.jsonl", "w") as f:
        for r in log.rows:
            f.write(json.dumps(r) + "\n")
    n_splits = sum(1 for c in categories_at(out).values() if c.get("children"))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev")}
    res = subprocess.run([sys.executable, "scripts/split_diagnose.py", "--run", "t", "--name", "split",
                          "--tau", str(cfg["merge"]["tau"])], cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert f"mean over {n_splits} splits" in res.stdout, res.stdout
    assert "differ" not in res.stdout and "do not match" not in res.stdout and "no logged split" not in res.stdout


def deep_topic_tree():
    """split_topic_tree with its first child (pages {0, 1}) split again: {0} and {1}. Leaves: [0,0,0], [0,0,1],
    [0,1], [1], [2]."""
    t = split_topic_tree()
    t["categories"][0]["children"]["categories"][0]["children"] = {"level": 3, "stats": {}, "categories": [
        {"id": 0, "pivot": 0, "exemplars": [0], "label": "Beatles. beatles album.", "members": {"0": 1}, "size": 1},
        {"id": 1, "pivot": 1, "exemplars": [1], "label": "Lennon. lennon.", "members": {"1": 1}, "size": 1}]}
    return t


def test_leaves_and_scores_at_any_depth(fake):
    t = deep_topic_tree()
    leaf = leaves(t)
    assert [c["path"] for c in leaf["categories"]] == [[0, 0, 0], [0, 0, 1], [0, 1], [1], [2]]
    assert [(c["parent"], c["child"]) for c in leaf["categories"]] == [(0, 0), (0, 0), (0, 1), (1, None), (2, None)]
    root = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    s = path_scores(t, root, {(0,): {0: np.array([0.75, 0.25])}, (0, 0): {0: np.array([0.2, 0.8])}})
    assert np.allclose(s, [[0.09, 0.36, 0.15, 0.3, 0.1], [0.05, 0.05, 0.1, 0.5, 0.3]])   # q1: uniform at each level
    cfg = load_config()["build"]
    top = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9], [0.9, 0.05, 0.05]])
    got = flash_child_scores(fake, t, QUESTIONS, top, cfg, child_top=1, say=quiet)
    assert set(got) <= {(0,), (0, 0)} and set(got[(0,)]) == {0, 3}
    # depth 2: (0, 0) is asked for the questions where it beats (0, 1) on path score
    s2 = path_scores(t, top, {(0,): got[(0,)]})
    want = {q for q in range(4) if s2[q, 0] + s2[q, 1] >= s2[q, 2]}
    assert set(got.get((0, 0), {})) == want
    two = split_topic_tree()                               # with two levels, the same answers as before
    assert set(flash_child_scores(fake, two, QUESTIONS, top, cfg, child_top=1, say=quiet)) == {(0,)}
    acc = child_accuracy(t, QUESTIONS, got)
    assert set(acc["by_depth"]) <= {"1", "2"} and acc["by_depth"]["1"]["pairs"] == 2


def test_split_jev_recursive(fake):
    pages, topic_of = corpus(per_topic=30)
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    once, _ = split_jev(root, fake, cfg, pages, 12, say=quiet)                  # max_depth 2: one level, as before
    assert once["stats"]["split"]["depth"] <= 2
    deep, _ = split_jev(once, fake, cfg, pages, 12, say=quiet, max_depth=4)    # from the split tree, again
    st = deep["stats"]["split"]
    assert st["depth"] > 2 and st["leaves"] > once["stats"]["split"]["leaves"]
    left = {tuple(x["path"]) for x in st["not_split"]}
    for p, c in categories_at(deep).items():
        if c.get("children"):                                                # children cover the parent
            assert {m for k in c["children"]["categories"] for m in k["members"]} == set(c["members"])
            assert c["children"]["level"] == len(p) + 1
        elif c["size"] > 12:
            assert p in left                                                 # over max_leaf only if listed
    for p, c in categories_at(once).items():                                 # the first split is kept as is
        if c.get("children"):
            assert categories_at(deep)[p]["children"]["categories"][0]["members"] == \
                c["children"]["categories"][0]["members"]
    assert "children" not in root["categories"][0]


def test_recursive_split_pairs_with_its_source():
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    route = importlib.import_module("route")
    names = {"jev", "jev_split", "jev_split2", "jev_split2r", "embedding_split2r_matched", "embedding_split2_matched"}
    pairs = route.comparisons(names)
    for x in [("jev_split2r", "embedding_split2r_matched"), ("jev_split2r", "jev"), ("jev_split2r", "jev_split"),
              ("jev_split2r", "jev_split2"), ("jev_split2", "jev_split")]:
        assert x in pairs
    assert ("jev_split2", "jev_split2r") not in pairs


def test_route_script_three_levels_end_to_end(tmp_path):
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree.json").write_text(json.dumps(topic_tree()))
    (run / "tree_split.json").write_text(json.dumps(split_topic_tree()))
    (run / "tree_splitr.json").write_text(json.dumps(deep_topic_tree()))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits)}
    cmd = [sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake"]
    for tree in ("jev", "jev_split", "jev_splitr"):
        out = subprocess.run(cmd + ["--tree", tree], cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    res = json.loads((run / "routing" / "jev_splitr__flash-choice.json").read_text())
    assert res["summary"]["categories"] == 5 and np.allclose([sum(q["scores"]) for q in res["per_question"]], 1,
                                                             atol=1e-3)
    assert "jev_splitr   vs jev_split" in out.stdout
    saved = Path(os.environ["JEV_RESULTS_DIR"]) / "t" / "routing.txt"     # the table is also written to a file
    assert "jev_splitr   vs jev_split" in saved.read_text() and saved.read_text().startswith("# scripts/route.py")


def test_parent_aware_child_settings():
    from jev_rag.split import CONTEXT_HEADERS
    cfg = load_config()["build"]
    label = 'History of the United States. A {braced} label. Also: Jamestown'
    c = child_settings(cfg, 300, parent_label=label)
    for k in CONTEXT_HEADERS:                                   # parent label first, then the usual header
        assert c["headers"][k].startswith("All pages below belong to this category: " + label)
        assert c["headers"][k].endswith(cfg["headers"][k])
    assert c["questions"]["assign"] == cfg["parent_context"]["questions"]["assign"]
    assert c["questions"]["assign"].format(page="P").endswith("Page: P")      # still formats with braces in the label
    assert c["questions"]["route_choice"] == cfg["questions"]["route_choice"]  # routing questions unchanged
    assert cfg["headers"]["assign"] == "Reference pages:"                      # input untouched
    plain = child_settings(cfg, 300)
    assert plain["headers"] == cfg["headers"] and plain["questions"] == cfg["questions"]


class Recorder:
    """Wraps a decider and keeps every request's header."""
    def __init__(self, d):
        self.d, self.headers = d, []

    def choices(self, requests):
        self.headers += [r.header for r in requests]
        return self.d.choices(requests)


def test_split_with_parent_context_and_barred_label_pages(fake):
    from jev_rag.split import core_stats
    pages, topic_of = corpus(per_topic=30)
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    plain, _ = split_jev(root, fake, cfg, pages, 25, say=quiet)
    rec = Recorder(fake)
    pc, _ = split_jev(root, rec, cfg, pages, 25, say=quiet, parent_context=True, bar_parent=True)
    big = [c for c in pc["categories"] if c.get("children")]
    assert big and pc["stats"]["split"]["parent_context"] and pc["stats"]["split"]["bar_parent"]
    assert rec.headers and all(h.startswith("All pages below belong to this category: ") for h in rec.headers)
    for c in big:
        barred = {int(x) for x in c["exemplars"]}
        assert c["children"]["stats"]["barred"] == sorted(barred)
        for k in c["children"]["categories"]:
            if set(int(m) for m in k["members"]) - barred:          # unless it holds only barred pages
                assert not barred & {int(x) for x in k["exemplars"]}
        assert {m for k in c["children"]["categories"] for m in k["members"]} == set(c["members"])
    s = core_stats(pc)
    assert s["splits"] == len(big) and 0 < s["largest_share_mean"] <= 1 and s["keeps_parent_pivot"] == 0
    assert core_stats(plain)["splits"] == sum(1 for c in plain["categories"] if c.get("children"))
    assert core_stats(root) == {"splits": 0}


def test_other_split_methods_pair_with_the_reference_split():
    import importlib
    sys.path.insert(0, str(ROOT / "scripts"))
    route = importlib.import_module("route")
    pairs = route.comparisons({"jev", "jev_split2", "jev_split2r", "jev_split2rc", "jev_split2t", "jev_split2t2"})
    for x in [("jev_split2rc", "jev_split2r"), ("jev_split2t", "jev_split2r"), ("jev_split2t2", "jev_split2r"),
              ("jev_split2t2", "jev_split2t"), ("jev_split2r", "jev_split2")]:
        assert x in pairs
    assert ("jev_split2", "jev_split2r") not in pairs and ("jev_split2r", "jev_split2r") not in pairs


def test_resplit_sim_replays_and_rebuilds(fake, tmp_path):
    """scripts/resplit_sim.py: the replay gives back the built tree exactly; merged / hub / sample keep the structure
    and labels and only move pages between siblings; a parent's change reaches the children's logs or the fallback."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import resplit_sim as rs
    pages, _ = corpus(per_topic=30)
    cfg = config()
    root, _ = build_tree(fake, cfg, pages)
    out, log = split_jev(root, fake, cfg, pages, 25, say=quiet, max_depth=3)
    f = tmp_path / "calls.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in log.rows))
    segs = rs.match_nodes(out, [f])
    cats = categories_at(out)
    split = [p for p, c in cats.items() if c.get("children")]
    assert split and set(segs) == set(split)
    infos = {}
    for p in split:
        st = cats[p]["children"]["stats"]
        inf, err = rs.node_info(segs[p], st, cfg, cfg["merge"]["tau"], len(cats[p]["children"]["categories"]))
        assert err is None and inf["note"] is None, (p, err, inf and inf["note"])
        infos[p] = inf
    calls = []

    def fb(pid, path, orig):
        calls.append(pid)
        return 0
    check, n = rs.rebuild(out, infos, "replay", cfg, fb)
    assert rs.differences(out, check) == 0 and n["moved"] == 0 and n["fallback"] == 0 and not calls
    all_pages = {int(p) for c in out["categories"] for p in c["members"]}
    for v, kw in (("single", {}), ("merged", {}), ("hub", {"alpha": 1.0}), ("sample", {"seed": 1})):
        t, n = rs.rebuild(out, infos, v, cfg, fb, **kw)
        assert [c["label"] for c in t["categories"]] == [c["label"] for c in out["categories"]]
        for p, c in categories_at(t).items():
            if c.get("children"):
                kids = c["children"]["categories"]
                got = {int(x) for k in kids for x in k["members"]}
                assert got == {int(x) for x in c["members"]}, (v, p)          # every page stays under its parent
                assert all(k["size"] == len(k["members"]) > 0 for k in kids)
                assert all(1 <= sum(str(x) in k["members"] for k in kids) <= cfg["overlap"]["m"] for x in got)
        assert {int(x) for c in leaves(t)["categories"] for x in c["members"]} == all_pages
    # merged: a page's main child is its merged group, so the largest child is no larger than the merged groups allow
    t, n = rs.rebuild(out, infos, "merged", cfg, fb)
    for p in split:
        g = infos[p]["group"]
        kids = categories_at(t)[p]["children"]["categories"] if p in categories_at(t) else []
        for pid, j in g.items():
            if j is not None and len(kids) == len(cats[p]["children"]["categories"]):
                assert str(pid) in kids[j]["members"]

    # single: one child per page at every split
    t, _ = rs.rebuild(out, infos, "single", cfg, fb)
    for p, c in categories_at(t).items():
        if c.get("children"):
            kids = c["children"]["categories"]
            assert all(sum(str(x) in k["members"] for k in kids) == 1 for x in c["members"])


def test_miss_analysis_classes_and_factors():
    sys.path.insert(0, str(ROOT / "scripts"))
    import miss_analysis as ma
    paths = [(0, 0), (0, 1), (0, 2, 0), (0, 2, 1), (1,)]
    infos = {(0,): {"p": {7: [0.6, 0.3, 0.1]}}, (0, 2): {"p": {}}}
    rows = [{"page_idx": 7, "gold_categories": [0], "scores": [0.1, 0.9, 0.0, 0.0, 0.0]},   # sibling miss at k=1
            {"page_idx": 7, "gold_categories": [0], "scores": [0.0, 0.0, 0.9, 0.1, 0.0]},   # same root, deeper
            {"page_idx": 8, "gold_categories": [4], "scores": [0.9, 0.0, 0.0, 0.0, 0.1]},   # other root
            {"page_idx": 9, "gold_categories": [3], "scores": [0.0, 0.0, 0.0, 0.9, 0.0]},   # hit
            {"page_idx": 9, "gold_categories": [], "scores": [0.2] * 5}]                    # gold not in tree
    res = ma.analyse(paths, rows, infos, ks=(1, 5))
    r = res[1]
    assert (r["questions"], r["misses"]) == (4, 3)
    assert (r["same split"], r["same root"], r["other root"]) == (1, 1, 1)
    got = sorted(r["factors"])                                                     # 0.6/0.1 and 0.6/0.3
    assert [c for c, _ in got] == ["same root", "same split"]
    assert [f for _, f in got] == pytest.approx([6.0, 2.0])
    assert res[5]["misses"] == 0
    cfg = load_config()["build"]
    cur, by_f = ma.membership_cost({(0,): {"p": {7: [0.55, 0.35, 0.1]}}}, cfg, factors=(1.5, 2, 10))
    assert cur == 2 and by_f == {1.5: 1, 2: 2, 10: 3}
