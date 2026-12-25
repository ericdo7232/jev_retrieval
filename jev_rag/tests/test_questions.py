"""CPU tests of membership by routed questions (J5i; PILOT_V3.md, "Membership by routed questions")."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jev_rag.config import load_config
from jev_rag.questions import (assign, moves, page_scores, page_text, parse_questions, question_prompt,
                               route_questions, shape, source_memberships, variant_leaves)
from jev_rag.route import flash_scores
from jev_rag.split import flash_child_scores, leaves, path_scores
from decision_rag.deciders import load_decider

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake():
    return load_decider(load_config(), backend="fake")


def cat(label, members, children=None):
    c = {"label": label, "members": {str(p): 0.9 for p in members}, "size": len(members),
         "exemplars": [members[0]], "pivot": members[0]}
    if children:
        c["children"] = {"categories": children}
    return c


def split_tree():
    """music (pages 0-5) split into beatles (0-2) and opera (3-5); space (6-8) and sport (9-11) are leaves. Page 2 is
    misplaced: its questions are about opera."""
    music = cat("Music. lennon guitar soprano aria verdi", list(range(6)), [
        cat("Beatles. lennon guitar band", [0, 1, 2]), cat("Opera. soprano aria verdi", [3, 4, 5])])
    return {"categories": [music, cat("Space. planet orbit comet", [6, 7, 8]),
                           cat("Sport. basketball coach season", [9, 10, 11])], "stats": {}}


QS = [{"id": "0-0", "text": "which lennon guitar riff", "page_idx": 0, "qno": 0},
      {"id": "2-0", "text": "which soprano sang the verdi aria", "page_idx": 2, "qno": 0},
      {"id": "2-1", "text": "who wrote the lennon guitar song", "page_idx": 2, "qno": 1},
      {"id": "7-0", "text": "when does the comet orbit", "page_idx": 7, "qno": 0}]


def test_parse_questions_formats():
    raw = """<think>x</think>Here are three questions:
1. **Who wrote the opera Aida?**
2) When was Aida first performed?
- Answer: 1871
Question 3: Where did Aida premiere?
Who wrote the opera Aida
short one"""
    assert parse_questions(raw, 5) == ["Who wrote the opera Aida?", "When was Aida first performed?",
                                       "Where did Aida premiere?"]
    assert parse_questions(raw, 2) == parse_questions(raw, 5)[:2]
    assert parse_questions(raw, 5, exclude=["when was aida first performed"]) == [
        "Who wrote the opera Aida?", "Where did Aida premiere?"]


def test_prompt_and_text():
    cfg = load_config()["build"]
    t = page_text("Aida", ["Aida is an opera.", "  ", "It premiered in Cairo."], 5)
    assert t == "Aida is an opera. It …"
    p = question_prompt("Aida", t, cfg)
    assert "Title: Aida" in p and f"Write {cfg['questioner']['n']} questions" in p
    ex = cfg["questioner"]["examples"]
    assert len(ex) >= 3 and all(f"- {e}" in p for e in ex) and "{" not in p


def test_route_questions_matches_route_py(fake):
    cfg, full = load_config()["build"], split_tree()
    idx, p, mass = route_questions(fake, full, QS, cfg, child_top=2, top=3, say=lambda *_: None)
    rs, _ = flash_scores(fake, {"categories": full["categories"], "stats": {}}, QS, cfg, "choice",
                         log=lambda *_: None)
    s = path_scores(full, rs, flash_child_scores(fake, full, QS, rs, cfg, 2, say=lambda *_: None))
    assert idx.shape == (4, 3) and np.allclose(p, np.sort(s, axis=1)[:, ::-1][:, :3], atol=1e-6)
    names = [c["label"].split(".")[0] for c in leaves(full)["categories"]]
    assert [names[i] for i in idx[:, 0]] == ["Beatles", "Opera", "Beatles", "Space"]
    assert np.all(mass <= 1 + 1e-6)


def test_assign_rules_and_shape():
    lt = leaves(split_tree())                         # leaves: beatles 0, opera 1, space 2, sport 3
    own = source_memberships(lt["categories"])
    # page 2: questions top opera then beatles; page 0: beatles; page 7: opera (moves branch); others no questions
    page_idx, qno = np.array([0, 2, 2, 7]), np.array([0, 0, 1, 0])
    top_idx = np.array([[0, 1], [1, 0], [0, 1], [1, 2]])
    top_p = np.array([[0.9, 0.1], [0.6, 0.4], [0.7, 0.3], [0.8, 0.2]])
    sums, tops = page_scores(page_idx, top_idx, top_p)
    assert tops == {0: [0], 2: [1, 0], 7: [1]} and sums[2] == pytest.approx({0: 1.1, 1: 0.9})
    t1 = assign(sums, tops, own, "top1")
    assert set(t1[2]) == {0, 1} and set(t1[7]) == {1} and set(t1[5]) == {1}     # page 5: kept (no questions)
    assert set(assign(sums, tops, own, "top1+own")[7]) == {1, 2}
    total = sum(len(v) for v in own.values())                                    # 12: one leaf per page
    m = assign(sums, tops, own, "matched", total)
    assert sum(len(v) for v in m.values()) == total and set(m[2]) == {0}        # best by sum: beatles
    first, _ = page_scores(page_idx, top_idx, top_p, 1, qno)
    assert set(first) == {0, 2, 7} and first[2] == pytest.approx({1: 0.6, 0: 0.4})
    vl = variant_leaves(lt, t1)
    assert [c["size"] for c in vl["categories"]] == [3, 5, 2, 3]
    s = shape(split_tree(), vl["categories"])
    assert s["largest"] == 5 and s["empty"] == 0 and s["mem_per_page"] == pytest.approx(13 / 12)
    assert s["core"] == pytest.approx(5 / 7)                                     # music: opera holds 5 of 7
    keep, cross = moves(own, t1, lt["categories"])
    assert keep == pytest.approx(11 / 12) and cross == pytest.approx(1 / 12)    # page 7 left space for music


def test_scripts_end_to_end(tmp_path):
    """route_page_questions.py (fake decider, two shards) then question_membership.py on a hand-made run."""
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    full = split_tree()
    (run / "tree_s.json").write_text(json.dumps(full))
    (run / "tree.json").write_text(json.dumps({"categories": [{k: v for k, v in c.items() if k != "children"}
                                                              for c in full["categories"]], "stats": {}}))
    cfg = load_config()["build"]
    lt = leaves(full)
    dev = [{"id": "d0", "page_idx": 2, "gold_categories": [0], "rank": 2, "scores": [0.2, 0.7, 0.05, 0.05]},
           {"id": "d1", "page_idx": 7, "gold_categories": [2], "rank": 1, "scores": [0.1, 0.1, 0.7, 0.1]}]
    (run / "routing").mkdir()
    (run / "routing" / "jev_s__flash-choice.json").write_text(json.dumps(
        {"child_top": 2, "root_scores": "jev__flash-choice.json", "settings": {"question": cfg["questions"]["route_choice"]},
         "per_question": dev}))
    with open(run / "page_questions.jsonl", "w") as f:
        for pg in range(12):
            qs = [q["text"] for q in QS if q["page_idx"] == pg] or [f"which {lt['categories'][0]['label']}"]
            f.write(json.dumps({"page_idx": pg, "title": str(pg), "questions": qs, "raw": ""}) + "\n")
    env = {**os.environ, "JEV_DIR": str(tmp_path), "JEV_RESULTS_DIR": str(tmp_path / "results")}
    for i in (0, 1):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "route_page_questions.py"), "--run", "r",
                            "--tree", "jev_s", "--shard", f"{i}/2", "--backend", "fake", "--top", "3"],
                           env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "question_membership.py"), "--run", "r",
                        "--trees", "jev_s", "--save"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = (tmp_path / "results" / "r" / "qmember_jev_s.txt").read_text()
    assert "jev_s~qtop1 " in out and "jev_s~qmatched@1" in out and "2 dev questions" in out
    saved = json.loads((run / "tree_s_qtop1.json").read_text())
    assert "2" in saved["categories"][1]["members"]          # page 2 now also in opera, where its question went
