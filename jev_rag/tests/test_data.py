"""CPU tests of the split preparation on synthetic DAPR-format lines and corpus tables."""
import json

import pandas as pd

from jev_rag import data


def line(qid, text, gold):
    """gold: [(title, paragraph_no, text)] positive chunks; each question carries its own page copy (DAPR)."""
    return json.dumps({"query": {"id": qid, "text": text}, "judged_chunks": [
        {"chunk": {"id": f"{qid}-{no}", "text": t}, "judgement": 1,
         "belonging_doc": {"id": qid, "title": title, "chunks": []}} for title, no, t in gold]})


PAGES = pd.DataFrame({"page_idx": [0, 1, 2, 3, 4, 5], "title": ["Hey Jude", "Canberra", "Mercury", "A", "B", "C"]})
PARAS = pd.DataFrame({
    "_id": ["p0-0", "p0-1", "p1-0", "p1-1", "p2-0", "p3-0", "p4-0", "p5-0"],
    "page_idx": [0, 0, 1, 1, 2, 3, 4, 5],
    "paragraph_no": [0, 1, 0, 1, 0, 0, 0, 0],
    "text": ["Hey Jude is a song.", "Written by McCartney.", "Canberra is a city.", "Founded 1913.",
             "Mercury is a planet.", "a", "b", "c"]})


def test_parse_keeps_one_page_questions():
    lines = [line("train-1", "who wrote hey jude", [("Hey Jude", 1, "Written by McCartney.")]),
             line("train-2", "two pages", [("Hey Jude", 0, "x"), ("Canberra", 0, "y")]),
             json.dumps({"query": {"id": "train-3", "text": "none"}, "judged_chunks": []}), ""]
    qs, skipped = data.parse(lines)
    assert [q.id for q in qs] == ["train-1"] and qs[0].gold == [(1, "Written by McCartney.")]
    assert skipped == {"gold on several pages": 1, "no positive chunk": 1}


def test_match_by_title_then_paragraph_number_or_text():
    lines = [line("t1", "who wrote hey jude", [("Hey Jude", 1, "Written by  McCartney. ")]),    # number + text
             line("t2", "canberra founded", [("Canberra", 7, "Founded 1913.")]),                # text fallback
             line("t3", "not in corpus", [("Nowhere", 0, "x")]),
             line("t4", "paragraph changed", [("Mercury", 0, "Mercury is a moon.")])]
    qs, _ = data.parse(lines)
    kept, counts = data.match(qs, PAGES, PARAS)
    assert [(q.id, q.page_idx, q.gold_paragraphs) for q in kept] == [("t1", 0, ["p0-1"]), ("t2", 1, ["p1-1"])]
    assert counts["title not in corpus"] == 1 and counts["gold paragraph not on the corpus page"] == 1
    assert counts["paragraph matched by number"] == 1 and counts["paragraph matched by text"] == 1


def questions(n, pages):
    return [data.Question(f"q{i}", f"question {i}", "t", [], page_idx=pages[i % len(pages)]) for i in range(n)]


def test_cut_fills_splits_in_order_and_excludes():
    qs = questions(30, list(range(100)))
    qs.append(data.Question("dup", "Question 3", "t", [], page_idx=50))         # duplicate text (normalized)
    exclude = {"question 5"}
    sizes = {"dev": 5, "tune_fit": 10, "tune_confirm": 3, "build": 100}
    splits, counts = data.cut(qs, sizes, seed=0, exclude=exclude, max_gold_pages=1000)
    assert [len(splits[s]) for s in data.SPLITS] == [5, 10, 3, 11]  # 31 - 1 excluded - 1 duplicate = 29
    ids = [q.id for s in data.SPLITS for q in splits[s]]
    assert len(ids) == len(set(ids)) and "q5" not in ids
    assert counts["text in DAPR test or dev"] == 1 and counts["duplicate text"] == 1
    assert counts["build: ran out of questions"] == 1
    again, _ = data.cut(qs, sizes, seed=0, exclude=exclude, max_gold_pages=1000)
    assert [q.id for q in again["dev"]] == [q.id for q in splits["dev"]]  # deterministic


def test_page_cap_keeps_room_for_random_pages():
    qs = questions(40, list(range(40)))          # every question on its own page
    qs += questions(10, [0])                      # ...plus questions on page 0, which may be in the set
    for i, q in enumerate(qs[40:]):
        q.id, q.text = f"extra{i}", f"extra {i}"
    splits, counts = data.cut(qs, {"dev": 50, "tune_fit": 0, "tune_confirm": 0, "build": 0}, 0, set(), 5)
    assert len({q.page_idx for q in splits["dev"]}) == 5 and counts["skipped: page cap reached"] > 0
    pilot, n_gold = data.pilot_pages(splits, range(100), total=20, seed=0)
    assert n_gold == 5 and len(pilot) == 20 and {q.page_idx for q in splits["dev"]} <= set(pilot)


def test_write_and_read_split(tmp_path):
    q = data.Question("t1", "who wrote hey jude", "Hey Jude", [], page_idx=0, gold_paragraphs=["p0-1"])
    data.write_split(tmp_path / "s.jsonl", [q])
    assert data.read_split(tmp_path / "s.jsonl") == [{"id": "t1", "text": "who wrote hey jude", "page_idx": 0,
                                                     "title": "Hey Jude", "gold_paragraphs": ["p0-1"]}]


def test_extend_pages_is_a_superset():
    from jev_rag.data import extend_pages
    base = [3, 7, 11]
    big = extend_pages(base, range(100), 20, seed=0)
    assert len(big) == 20 and set(base) <= set(big) and big == sorted(big)
    assert big == extend_pages(base, range(100), 20, seed=0)                  # fixed seed
    assert extend_pages(base, range(5), 20, seed=0) == [0, 1, 2, 3, 4, 7, 11]  # capped by the corpus
