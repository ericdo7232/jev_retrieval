"""CPU tests of the routing evaluation: metrics by hand, the fake decider on a topic tree, the script end to end."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jev_rag.config import load_config
from jev_rag.route import (budget_recall, e5_scores, flash_scores, gold_categories, gold_positions, mcnemar, ranks,
                           summarize)
from decision_rag.deciders import load_decider

ROOT = Path(__file__).resolve().parents[1]
TOPICS = {"music": "beatles song album lennon guitar", "space": "planet orbit solar moon comet",
          "sport": "basketball court player season coach"}


def topic_tree():
    """Three categories of 4 pages each (page 0..11); page 3 is also in category 1 (overlap)."""
    cats = []
    for i, (t, words) in enumerate(TOPICS.items()):
        members = {str(4 * i + j): 0.9 for j in range(4)}
        if i == 1:
            members["3"] = 0.3
        cats.append({"id": i, "pivot": 4 * i, "exemplars": [4 * i], "label": f"{t.title()}. {words}.",
                     "members": members, "size": len(members)})
    return {"categories": cats, "stats": {}}


QUESTIONS = [{"id": "q0", "text": "which beatles album had the song", "page_idx": 1},
             {"id": "q1", "text": "when does the comet orbit the moon", "page_idx": 5},
             {"id": "q2", "text": "which coach won the basketball season", "page_idx": 9},
             {"id": "q3", "text": "who played guitar with lennon", "page_idx": 3}]


def test_gold_categories_follow_memberships():
    assert gold_categories(topic_tree(), QUESTIONS) == [[0], [1], [2], [0, 1]]


def test_ranks_and_summary_by_hand():
    tree = topic_tree()
    scores = np.array([[0.9, 0.5, 0.1], [0.9, 0.5, 0.1], [0.2, 0.2, 0.1], [0.1, 0.9, 0.5]])
    golds = [[0], [1], [2], [0, 1]]
    assert ranks(scores, golds) == [1, 2, 3, 1]       # q3: best gold category (1) is first
    s, _ = summarize(scores, golds, tree)
    assert s["recall@1"] == 0.5 and s["recall@3"] == 1.0
    assert s["pages"] == 12 and s["pages_kept@3"] == 1.0
    assert s["pages_kept@1"] == pytest.approx(np.mean([4, 4, 4, 5]) / 12)   # category 1 has 5 members
    assert ranks(np.array([[0.5, 0.5, 0.1]]), [[1]]) == [1]                   # ties do not count against gold


def test_gold_positions_charge_for_big_categories():
    tree = topic_tree()                          # 12 pages; category 1 holds 5 (page 3 is also in category 0)
    scores = np.array([[0.9, 0.5, 0.1],          # q0: gold in category 0, read first: (0 + (4 + 1) / 2) / 12
                       [0.9, 0.5, 0.1],          # q1: gold in 1, after category 0 (4 pages); 1 adds 4 new pages
                       [0.1, 0.9, 0.5]])         # q3: gold in 0 and 1; 1 is first, 5 new pages
    pos = gold_positions(scores, [[0], [1], [0, 1]], tree)
    assert pos == pytest.approx([2.5 / 12, (4 + 2.5) / 12, 3 / 12])
    assert budget_recall(pos, (0.25, 0.5, 0.6)) == {0.25: pytest.approx(2 / 3), 0.5: pytest.approx(2 / 3), 0.6: 1.0}
    assert gold_positions(scores[:1], [[]], tree) == [None]


def test_mcnemar():
    assert mcnemar([1, 1, 0], [1, 1, 0]) == (0, 0, 1.0)
    x, y, p = mcnemar([1] * 10 + [0] * 10, [0] * 10 + [0] * 10)
    assert (x, y) == (10, 0) and p == pytest.approx(2 / 2 ** 10)


@pytest.mark.parametrize("method", ["binary", "choice"])
def test_fake_decider_routes_topic_questions(method):
    cfg = load_config()
    decider = load_decider(cfg, backend="fake")
    scores, usage = flash_scores(decider, topic_tree(), QUESTIONS, cfg["build"], method, log=lambda *_: None)
    assert scores.shape == (4, 3) and usage.tokens > 0
    s, r = summarize(scores, gold_categories(topic_tree(), QUESTIONS), topic_tree())
    assert r == [1, 1, 1, 1] and s["recall@1"] == 1.0


def test_e5_centroid_and_label_scores():
    tree = topic_tree()
    rng = np.random.default_rng(0)
    centers = 3 * np.eye(3, 8)                            # one direction per topic, pages scattered around it
    page_x = (np.repeat(centers, 4, axis=0) + 0.3 * rng.normal(size=(12, 8))).astype(np.float32)
    q = page_x[[1, 5, 9]]
    s = e5_scores(q, tree, page_x=page_x)
    assert s.shape == (3, 3) and list(s.argmax(1)) == [0, 1, 2]
    assert np.allclose(e5_scores(q, tree, label_x=np.eye(3, 8)), q[:, :3])


def test_script_end_to_end_with_fake_decider(tmp_path):
    run = tmp_path / "jev" / "runs" / "t"
    run.mkdir(parents=True)
    (run / "tree.json").write_text(json.dumps(topic_tree()))
    emb = topic_tree()
    emb["categories"] = list(reversed(emb["categories"]))
    (run / "embedding_tree.json").write_text(json.dumps(emb))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "nq_dev.jsonl").write_text("\n".join(json.dumps(q) for q in QUESTIONS + [
        {"id": "q9", "text": "not in the tree", "page_idx": 99}]))
    env = {**os.environ, "JEV_DIR": str(tmp_path / "jev"), "JEV_SPLITS_DIR": str(splits)}
    for tree in ("jev", "embedding"):
        out = subprocess.run([sys.executable, "scripts/route.py", "--run", "t", "--tree", tree, "--backend", "fake"],
                             cwd=ROOT, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    res = json.loads((run / "routing" / "jev__flash-choice.json").read_text())   # multiple choice is the default
    assert res["summary"]["questions"] == 4 and len(res["per_question"]) == 4
    assert "jev          vs embedding" in out.stdout and "recall@k" in out.stdout
    again = subprocess.run([sys.executable, "scripts/route.py", "--run", "t", "--backend", "fake"],
                           cwd=ROOT, env=env, capture_output=True, text=True)
    assert again.returncode != 0 and "--force" in again.stderr
