"""NQ training questions for jev_rag: match them to the 108k-page corpus, cut the splits, pick the pilot pages.

DAPR's files (UKP server) store each question with its own copy of its page: belonging_doc.id is the question's ID,
not a corpus page ID (corpus pages are named after one question about them). So a question is matched to the corpus
by its page's **title**, and each gold paragraph by its **paragraph number** on that page, checked by text (with a
text search on the page as a fallback).

Splits (IMPLEMENTATION.md, "Data and splits"), all cut from DAPR's NQ train with one seed:
  dev           design choices and the first-pass evaluation
  tune_fit      Part 2: routing loss and choosing edits
  tune_confirm  Part 2: held-out confirmation of an edit
  build         membership mode 2: questions that place pages (never evaluated)
Excluded: questions whose text (normalized) appears in DAPR's test (NQ dev; the 500 test questions come from it) or
dev split, and duplicate texts within train. The pilot pages are the splits' gold pages plus random other pages.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field

SPLITS = ("dev", "tune_fit", "tune_confirm", "build")  # filled in this order


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class Question:
    id: str
    text: str
    title: str                                     # the gold page's title (all gold chunks on one page)
    gold: list[tuple[int, str]]                    # (paragraph number, text) per gold chunk
    page_idx: int | None = None
    gold_paragraphs: list[str] = field(default_factory=list)   # corpus paragraph IDs


def parse(lines):
    """DAPR jsonl lines -> (questions with all positive chunks on one page, counts of what was skipped)."""
    out, skipped = [], Counter()
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        q = r["query"]
        pos = [j for j in r["judged_chunks"] if j.get("judgement", 0) > 0]
        if not pos:
            skipped["no positive chunk"] += 1
            continue
        titles = {j["belonging_doc"]["title"] for j in pos}
        if len(titles) != 1:
            skipped["gold on several pages"] += 1
            continue
        gold = [(int(j["chunk"]["id"].rsplit("-", 1)[1]), j["chunk"]["text"]) for j in pos]
        out.append(Question(q["id"], q["text"], titles.pop(), gold))
    return out, skipped


def query_texts(lines):
    """Normalized question texts of a DAPR jsonl file (for excluding overlaps)."""
    return {norm(json.loads(line)["query"]["text"]) for line in lines if line.strip()}


def match(questions, pages, paragraphs):
    """Set page_idx and gold_paragraphs; return the questions whose page and every gold paragraph were found.

    pages: DataFrame page_idx, title. paragraphs: DataFrame _id, page_idx, paragraph_no, text.
    """
    by_title = {}
    for idx, title in zip(pages["page_idx"], pages["title"]):
        by_title.setdefault(title, []).append(int(idx))
    wanted = {by_title[q.title][0] for q in questions if len(by_title.get(q.title, [])) == 1}
    paras = paragraphs[paragraphs["page_idx"].isin(wanted)]
    on_page = {}
    for pid, idx, no, text in zip(paras["_id"], paras["page_idx"], paras["paragraph_no"], paras["text"]):
        on_page.setdefault(int(idx), {})[int(no)] = (pid, norm(text))
    kept, counts = [], Counter()
    for q in questions:
        hits = by_title.get(q.title, [])
        if len(hits) != 1:
            counts["title not in corpus" if not hits else "title on several pages"] += 1
            continue
        idx = hits[0]
        page = on_page.get(idx, {})
        found = []
        for no, text in q.gold:
            t = norm(text)
            if no in page and page[no][1] == t:
                found.append(page[no][0])
                counts["paragraph matched by number"] += 1
            else:
                same = [pid for pid, pt in page.values() if pt == t]
                if same:
                    found.append(same[0])
                    counts["paragraph matched by text"] += 1
        if len(found) != len(q.gold):
            counts["gold paragraph not on the corpus page"] += 1
            continue
        q.page_idx, q.gold_paragraphs = idx, sorted(set(found))
        kept.append(q)
    counts["matched"] = len(kept)
    return kept, counts


def cut(questions, sizes, seed, exclude, max_gold_pages):
    """Shuffle (seed), drop excluded and duplicate texts, then fill the splits in SPLITS order. Once the splits'
    gold pages reach max_gold_pages, only questions on pages already in the set are taken (so the pilot keeps room
    for random pages). Returns {split: [Question]} and counts."""
    pool = sorted(questions, key=lambda q: q.id)
    random.Random(seed).shuffle(pool)
    counts, seen, pages = Counter(), set(), set()
    splits = {s: [] for s in SPLITS}
    it = iter(pool)
    for s in SPLITS:
        while len(splits[s]) < sizes[s]:
            q = next(it, None)
            if q is None:
                counts[f"{s}: ran out of questions"] += 1
                break
            t = norm(q.text)
            if t in exclude:
                counts["text in DAPR test or dev"] += 1
                continue
            if t in seen:
                counts["duplicate text"] += 1
                continue
            if q.page_idx not in pages and len(pages) >= max_gold_pages:
                counts["skipped: page cap reached"] += 1
                continue
            seen.add(t)
            pages.add(q.page_idx)
            splits[s].append(q)
    return splits, counts


def pilot_pages(splits, all_pages, total, seed):
    """The splits' gold pages, plus random other pages up to `total` (seed), sorted."""
    gold = {q.page_idx for qs in splits.values() for q in qs}
    rest = sorted(set(all_pages) - gold)
    extra = random.Random(seed).sample(rest, max(0, min(total - len(gold), len(rest))))
    return sorted(gold | set(extra)), len(gold)


def extend_pages(base, all_pages, total, seed):
    """A bigger pilot that contains the old one: base plus random other pages up to `total` (seed), sorted. Every
    question whose gold page is in base keeps it, so results on the two compare directly."""
    base = set(base)
    rest = sorted(set(all_pages) - base)
    return sorted(base | set(random.Random(seed).sample(rest, max(0, min(total - len(base), len(rest))))))


def write_split(path, questions):
    with open(path, "w") as f:
        for q in questions:
            f.write(json.dumps({"id": q.id, "text": q.text, "page_idx": q.page_idx, "title": q.title,
                                "gold_paragraphs": q.gold_paragraphs}) + "\n")


def read_split(path):
    return [json.loads(line) for line in open(path) if line.strip()]
