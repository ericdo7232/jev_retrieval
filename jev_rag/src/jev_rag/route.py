"""Routing evaluation at one level (IMPLEMENTATION.md, build step 6 and "Evaluation (first pass)").

Each dev question is routed among one tree's root categories; the question succeeds at k if its gold page is a member
of at least one of the k highest-scoring categories. Routers:

  flash choice   the main router (since 2026-12-05): one multiple-choice question per question over the categories,
                 listed once in a shared context (the build's membership format: the tree is routed the way it was built)
  flash binary   the check: one context per question (the question, then every category by its label), one yes/no
                 question per category, as in DecisionRAG's cluster stage
  e5-label       e5 similarity between the question and each label (what the decision model reads)
  e5-centroid    e5 similarity between the question and the mean embedding of each category's members

Recall alone rewards large categories, so every k also reports the share of the pages kept: the union of the top k
categories' members over all the tree's pages (the price of that recall).
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import config  # noqa: F401  (puts decision_rag on the path)
from decision_rag.deciders import BinaryRequest, Candidate, SharedChoiceRequest, Usage

KS = (1, 3, 5, 10)


def gold_categories(tree, questions):
    """Per question, the indices (in tree order) of the categories holding its gold page."""
    holds = {}
    for i, c in enumerate(tree["categories"]):
        for p in c["members"]:
            holds.setdefault(int(p), []).append(i)
    return [holds.get(int(q["page_idx"]), []) for q in questions]


def flash_scores(decider, tree, questions, cfg, method="binary", batch=64, log=print):
    """[questions, categories] scores from the decision model, and its usage."""
    cats = tree["categories"]
    described = tree.get("stats", {}).get("label_kind") == "description"   # LM descriptions (describe_tree.py)
    h = {k: cfg["headers"][f"{k}_described" if described else k] for k in ("route", "membership")}
    usage, rows, t0 = Usage(), [], time.time()
    if method == "binary":
        cands = [Candidate(f"Category {i + 1}", c["label"], h["route"]) for i, c in enumerate(cats)]
        for s in range(0, len(questions), batch):
            res = decider.binary([BinaryRequest(q["text"], cands, cfg["questions"]["route"])
                                  for q in questions[s:s + batch]])
            rows += res.p
            usage += res.usage
            log(f"  routed {s + len(res.p)}/{len(questions)} ({time.time() - t0:.0f} s, {usage.tokens / 1e6:.1f}M tokens)")
    elif method == "choice":
        if len(cats) > cfg.get("max_options", 255):
            raise ValueError(f"{len(cats)} categories: over max_options = {cfg.get('max_options', 255)}; multiple "
                             f"choice cannot route this node (build the tree deeper, or use --method binary)")
        opts =[Candidate(f"Category {i + 1}", c["label"]) for i, c in enumerate(cats)]
        batch = max(batch, 500)   # one shared context per batch of questions; the context is the costly part
        for s in range(0, len(questions), batch):
            qs = [cfg["questions"]["route_choice"].format(query=q["text"]) for q in questions[s:s + batch]]
            res = decider.choices([SharedChoiceRequest(h["membership"], opts, qs)])
            rows += res.p[0]
            usage += res.usage
            log(f"  routed {s + len(qs)}/{len(questions)} ({time.time() - t0:.0f} s)")
    else:
        raise ValueError(f"unknown method {method!r}")
    return np.asarray(rows, dtype=np.float64), usage


def e5_scores(q, tree, label_x=None, page_x=None):
    """Cosine scores [questions, categories]: against label embeddings (label_x, one row per category), or against
    the normalized mean of the members' page embeddings (page_x: page_idx -> row)."""
    if label_x is not None:
        return q @ np.asarray(label_x).T
    cen = np.stack([np.mean([page_x[int(p)] for p in c["members"]], axis=0) for c in tree["categories"]])
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    return q @ cen.T


def ranks(scores, golds):
    """1-based rank of the best-scoring gold category per question (ties count against it); None if the gold page
    is in no category."""
    out = []
    for row, g in zip(scores, golds):
        out.append(None if not g else 1 + int((row > row[g].max()).sum()))
    return out


def summarize(scores, golds, tree, ks=KS):
    """Recall at k and the mean share of the tree's pages kept by the top k categories."""
    members = [set(c["members"]) for c in tree["categories"]]
    total = len(set().union(*members))
    r = ranks(scores, golds)
    order = np.argsort(-scores, axis=1, kind="stable")
    out = {"questions": len(golds), "categories": len(members), "pages": total,
           "gold_in_no_category": sum(x is None for x in r),
           "gold_categories_per_question": float(np.mean([len(g) for g in golds])),
           "median_rank": float(np.median([x if x is not None else len(members) + 1 for x in r]))}
    for k in ks:
        kept = [len(set().union(*(members[j] for j in row[:k]))) / total for row in order]
        out[f"recall@{k}"] = float(np.mean([x is not None and x <= k for x in r]))
        out[f"pages_kept@{k}"] = float(np.mean(kept))
    return out, r


BUDGETS = (0.01, 0.02, 0.05, 0.10)


def gold_positions(scores, golds, tree):
    """Per question, the gold page's expected position (as a share of the tree's pages) when pages are read category by
    category in score order, each category's new pages in random order: the pages of all categories ranked above
    its best gold category, plus half of that category's new pages. Compares trees with uneven category sizes at an
    equal number of pages read (a big category costs its size). None if the gold page is in no category."""
    members = [set(c["members"]) for c in tree["categories"]]
    total = len(set().union(*members))
    out = []
    for row, g in zip(scores, golds):
        if not g:
            out.append(None)
            continue
        gold, seen = set(g), set()
        for j in np.argsort(-np.asarray(row), kind="stable"):
            new = members[j] - seen
            if j in gold:
                out.append((len(seen) + (len(new) + 1) / 2) / total)
                break
            seen |= new
    return out


def budget_recall(positions, budgets=BUDGETS):
    """Share of questions whose gold page is found within each budget (share of the tree's pages read)."""
    return {b: float(np.mean([p is not None and p <= b for p in positions])) for b in budgets}


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired successes: (a only, b only, p-value)."""
    x = sum(1 for u, v in zip(a, b) if u and not v)
    y = sum(1 for u, v in zip(a, b) if v and not u)
    n = x + y
    if n == 0:
        return x, y, 1.0
    tail = sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n
    return x, y, min(1.0, 2 * tail)
