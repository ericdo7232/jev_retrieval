"""Membership by routed questions (TODO J5i; PILOT_V3.md, "Membership by routed questions").

A finished tree keeps its nodes and labels; only which leaves hold which pages changes. Qwen3-8B writes n questions
per page from its title and first paragraphs (write_questions.py); Flash routes each question through the tree exactly
as dev questions are routed (route_page_questions.py: root multiple choice, then children level by level for the
top child_top nodes, path products); a page joins the leaves its questions reach (question_membership.py).

Why: the split's final membership asks "which category does this page belong to?", and pages drift into the broad
child (the core). Questions are routed by a different question about the page's content; a page placed where its
own questions go sits where dev questions about it should go too. Membership also crosses root branches, which the
split's membership cannot do (56-80% of misses are at the root, RESULTS.md).

Scoring is exact without routing the dev questions again: a leaf's Flash score depends on the question and the
labels on its path, never on its members, and every leaf is kept (empty ones too), so the tree's dev routing holds
every variant's scores in the same leaf order.
"""
from __future__ import annotations

import re

import numpy as np

from .route import flash_scores
from .split import categories_at, flash_child_scores, has_children, leaves, path_scores

# ---------------------------------------------------------------- writing


def page_text(title, paragraphs, max_words):
    """The page's first paragraphs (without a leading copy of the title), cut to max_words words."""
    words = " ".join(p.strip() for p in paragraphs if p and p.strip()).split()
    if len(words) > max_words:
        words = words[:max_words] + ["…"]
    return " ".join(words)


def question_prompt(title, text, cfg):
    """The questioner prompt for one page; few-shot style examples (questioner.examples) one per line, as "- ..."."""
    q = cfg["questioner"]
    examples = "\n".join(f"- {e}" for e in q.get("examples") or [])
    return q["prompt"].format(title=title, text=text, n=q["n"], examples=examples)


_NUM = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):]|q\d+[.:)]|question\s*\d*\s*[:.)])\s*", re.I)


def parse_questions(text, n, exclude=()):
    """First n distinct questions, one per line: numbering, bullets, bold and quotes removed; headers ("Here are ...:"),
    answers ("Answer: ...") and lines under three words skipped, as are copies of exclude (the few-shot examples)."""
    out, seen = [], {e.lower().rstrip("?. ") for e in exclude}
    for line in text.split("</think>")[-1].splitlines():
        s = _NUM.sub("", line.strip()).strip(" *\"'“”`")
        s = _NUM.sub("", s).strip()                 # "**1.** Who ..."
        if len(s.split()) < 3 or s.endswith(":") or re.match(r"(answer|a)\s*[:.)-]", s, re.I):
            continue
        key = s.lower().rstrip("?. ")
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) == n:
            break
    return out


# ---------------------------------------------------------------- routing


def root_tree(full, labels=None):
    """The root level of a split tree as a flat tree routing can read; labels: the root labels the dev routing used
    (its root tree's), else the split tree's own."""
    cats = [{**{k: v for k, v in c.items() if k != "children"}} for c in full["categories"]]
    if labels is not None:
        if len(labels) != len(cats):
            raise ValueError(f"{len(labels)} root labels for {len(cats)} root categories")
        for c, lab in zip(cats, labels):
            c["label"] = lab
    return {"categories": cats, "stats": full.get("stats", {})}


def route_questions(decider, full, questions, cfg, child_top=10, top=30, root_labels=None, say=print):
    """Route questions through the split tree full exactly as route.py routes dev questions. Returns (top_idx
    [Q, top] leaf indices in leaves() order, best first; top_p [Q, top] path probabilities; mass [Q] the probability
    the top leaves cover)."""
    root = root_tree(full, root_labels)
    rs, _ = flash_scores(decider, root, questions, cfg, "choice", log=say)
    say(f"root: {len(questions)} questions over {len(root['categories'])} categories")
    child = flash_child_scores(decider, full, questions, rs, cfg, child_top, say=say)
    scores = path_scores(full, rs, child)
    k = min(top, scores.shape[1])
    idx = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    p = np.take_along_axis(scores, idx, axis=1)
    return idx.astype(np.int32), p.astype(np.float32), p.sum(axis=1).astype(np.float32)


# ---------------------------------------------------------------- membership


def page_scores(page_idx, top_idx, top_p, n_questions=None, qno=None):
    """{page: {leaf: summed probability over its questions}} and {page: [top leaf of each question]}; with
    n_questions, only each page's first n questions (qno: question number within its page)."""
    sums, tops = {}, {}
    for r in range(len(page_idx)):
        if n_questions is not None and qno[r] >= n_questions:
            continue
        pg = int(page_idx[r])
        d = sums.setdefault(pg, {})
        for j, v in zip(top_idx[r], top_p[r]):
            d[int(j)] = d.get(int(j), 0.0) + float(v)
        tops.setdefault(pg, []).append(int(top_idx[r][0]))
    return sums, tops


def source_memberships(leaf_cats):
    out = {}
    for j, c in enumerate(leaf_cats):
        for p in c["members"]:
            out.setdefault(int(p), set()).add(j)
    return out


def assign(sums, tops, own, rule, total=None):
    """{page: {leaf: score}} for one rule. Pages without questions keep their own leaves (score 0).
      top1      the leaf each question ranks first, over the page's questions (1..n leaves)
      top1+own  those and the page's leaves in the source tree
      matched   each page's best leaf by summed probability, then the remaining (page, leaf) pairs by probability
                relative to the page's best until all pages together hold total memberships (the source's)"""
    out = {}
    for pg, leaves_ in own.items():
        if pg not in sums:
            out[pg] = {j: 0.0 for j in leaves_}
    if rule in ("top1", "top1+own"):
        for pg, ts in tops.items():
            d = {j: sums[pg].get(j, 0.0) for j in ts}
            if rule == "top1+own":
                for j in own.get(pg, ()):
                    d.setdefault(j, sums[pg].get(j, 0.0))
            out[pg] = d
    elif rule == "matched":
        if total is None:
            raise ValueError("matched needs total")
        extra = []
        for pg, d in sums.items():
            best = max(d, key=lambda j: (d[j], -j))
            out[pg] = {best: d[best]}
            extra += [(v / d[best], pg, j) for j, v in d.items() if j != best and v > 0]
        room = total - sum(len(v) for v in out.values())
        for _, pg, j in sorted(extra, key=lambda x: (-x[0], x[1], x[2]))[:max(0, room)]:
            out[pg][j] = sums[pg][j]
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return out


def variant_leaves(leaf_tree, placed):
    """A copy of the leaves tree (leaves() output) with members from placed {page: {leaf: score}}; every leaf kept,
    empty ones too (their labels still stand in routing)."""
    cats = [{**c, "members": {}} for c in leaf_tree["categories"]]
    for pg, d in placed.items():
        for j, v in d.items():
            cats[j]["members"][str(pg)] = round(float(v), 5)
    for c in cats:
        c["size"] = len(c["members"])
    return {**leaf_tree, "categories": cats}


def shape(full, leaf_cats):
    """Memberships per page, largest leaf, empty leaves, and the mean share of each split node's pages its largest
    child holds (the core) with the given leaf memberships (internal nodes: the union of their leaves' pages)."""
    paths = [tuple(c["path"]) for c in leaf_cats]
    sets = [{int(p) for p in c["members"]} for c in leaf_cats]
    pages = set().union(*sets)
    node = {}
    for pth, s in zip(paths, sets):
        for d in range(1, len(pth) + 1):
            node.setdefault(pth[:d], set()).update(s)
    shares = []
    for pth, c in categories_at(full).items():
        if has_children(c) and node.get(pth):
            kids = [node.get(pth + (i,), set()) for i in range(len(c["children"]["categories"]))]
            shares.append(max(len(k) for k in kids) / len(node[pth]))
    return {"mem_per_page": sum(len(s) for s in sets) / max(1, len(pages)), "largest": max(len(s) for s in sets),
            "empty": sum(not s for s in sets), "core": float(np.mean(shares)) if shares else None}


def moves(own, placed, leaf_cats):
    """Share of pages that keep at least one of their source leaves, and share placed in a root branch they were not
    in before."""
    root = [c["path"][0] for c in leaf_cats]
    keep = cross = n = 0
    for pg, d in placed.items():
        o = own.get(pg, set())
        if not o:
            continue
        n += 1
        keep += bool(o & set(d))
        cross += bool({root[j] for j in d} - {root[j] for j in o})
    return keep / max(1, n), cross / max(1, n)


def check_leaves(full_leaves, routed_leaves):
    """The dev routing's tree must have the same leaves in the same order (labels may differ: a relabelled copy)."""
    a, b = full_leaves["categories"], routed_leaves["categories"]
    if len(a) != len(b) or any(x["path"] != y["path"] for x, y in zip(a, b)):
        raise ValueError("the routed tree's leaves are not the tree's")


__all__ = ["page_text", "question_prompt", "parse_questions", "root_tree", "route_questions", "page_scores",
           "source_memberships", "assign", "variant_leaves", "shape", "moves", "check_leaves", "leaves"]
