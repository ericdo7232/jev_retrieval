"""Version 3 (PILOT_V3.md): split a built tree's large root categories one level down, and route through both levels.

  split        every root category with more than max_leaf pages is split again by the same procedure on its members
               (jev: split_node with settings scaled to the node; k-means: k-means on its members). One level only.
  leaves       the categories that are not split, plus the children of those that are: the units routing ranks and
               the equal-pages metric reads
  two levels   score(leaf) = P(parent) * P(child | parent); an unsplit category scores P(parent). Children are asked
               only for each question's top `child_top` root categories; other split parents spread P(parent) evenly
               over their children
"""
from __future__ import annotations

import copy

import numpy as np

from . import config  # noqa: F401  (puts decision_rag on the path)
from .baseline import embedding_tree
from .build import Builder
from decision_rag.deciders import Candidate, SharedChoiceRequest

PAGES_PER_PIVOT = 50          # the root's ratio: 10,000 pages / r = 200
MIN_R, FLOOR_RATIO = 4, 0.25  # the root's merge floor: 50 / 200


def default_max_leaf(tree):
    """2 x the root's mean category size (PILOT_V3.md)."""
    sizes = [c["size"] for c in tree["categories"]]
    return int(round(2 * sum(sizes) / len(sizes)))


def child_settings(cfg, n, pages_per_pivot=PAGES_PER_PIVOT, floor_ratio=FLOOR_RATIO):
    """Build settings for a child node of n pages: r = n / pages_per_pivot and the merge floor r * floor_ratio
    (defaults: the root's ratios), one level."""
    c = copy.deepcopy(cfg)
    c["r"] = max(MIN_R, min(cfg["r"], round(n / pages_per_pivot), cfg.get("max_options", 255) - 1))
    c["merge"]["min_clusters"] = max(2, round(c["r"] * floor_ratio))
    c["depth"] = 1
    return c


def split_jev(tree, decider, cfg, pages, max_leaf, log=None, say=print, pages_per_pivot=PAGES_PER_PIVOT,
              floor_ratio=FLOOR_RATIO):
    """A copy of tree with every root category larger than max_leaf split by split_node on its members."""
    out = copy.deepcopy(tree)
    big = [c for c in out["categories"] if c["size"] > max_leaf]
    say(f"splitting {len(big)} of {len(out['categories'])} categories larger than {max_leaf} pages")
    for n, c in enumerate(sorted(big, key=lambda c: -c["size"]), 1):
        ids = sorted(int(p) for p in c["members"])
        cc = child_settings(cfg, len(ids), pages_per_pivot, floor_ratio)
        b = Builder(decider, cc, pages, log)
        log = b.log
        child = b.split_node(ids)
        child["level"] = 2
        child["stats"].update(r=cc["r"], min_clusters=cc["merge"]["min_clusters"])
        c["children"] = child
        say(f"  [{n}/{len(big)}] {len(ids)} pages, r {cc['r']} -> {len(child['categories'])} children, sizes "
            f"{child['stats']['size_min']}/{child['stats']['size_median']}/{child['stats']['size_max']}: "
            f"{c['label'][:80]}")
    out["stats"] = {**out["stats"], "split": {**split_stats(out, max_leaf), "pages_per_pivot": pages_per_pivot,
                                              "floor_ratio": floor_ratio}}
    return out, log


def matched_leaf_size(sizes, target):
    """The leaf size L for which splitting every category into max(1, round(size / L)) children gives the number of
    leaves closest to target (the larger L on ties)."""
    best = None
    for L in np.arange(max(sizes), 1.0, -0.25):
        n = sum(max(1, round(s / L)) for s in sizes)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (float(L), n)
    return best[0]


def split_kmeans(tree, x_of, pages, cfg, max_leaf, leaf_size, seed=0, say=print, leaves_target=None,
                 memberships_target=None):
    """A copy of a k-means tree with every root category larger than max_leaf split by k-means on its members, with
    k = round(size / leaf_size) (leaf_size: the jev split's mean leaf size), at least 2. x_of: page_idx -> unit
    vector. Memberships per page matched to the root k-means tree's.
    leaves_target: instead, split to (about) that many leaves: every category gets k = round(size / L) children,
    with L from matched_leaf_size, and is split where k >= 2 (max_leaf and leaf_size unused). memberships_target
    (with leaves_target): the children's memberships per page are set so all leaves together hold that many
    memberships (the jev split's), so mean leaf sizes match; otherwise overlap compounds at each level."""
    out = copy.deepcopy(tree)
    mpp = tree["stats"].get("memberships_per_page", 1.0)
    if leaves_target:
        leaf_size = matched_leaf_size([c["size"] for c in out["categories"]], leaves_target)
        max_leaf = None
        big = [c for c in out["categories"] if round(c["size"] / leaf_size) >= 2]
        if memberships_target:     # children's overlap set so all leaves hold memberships_target memberships in all
            kept = sum(c["size"] for c in out["categories"] if c not in big)
            mpp = max(1.0, (memberships_target - kept) / sum(c["size"] for c in big))
        say(f"matching {leaves_target} leaves: leaf size {leaf_size:g}, splitting {len(big)} of "
            f"{len(out['categories'])} categories, children's memberships per page {mpp:.3f}")
    else:
        big = [c for c in out["categories"] if c["size"] > max_leaf]
        say(f"splitting {len(big)} of {len(out['categories'])} categories larger than {max_leaf} pages "
            f"(target leaf size {leaf_size:.0f})")
    for c in big:
        ids = sorted(int(p) for p in c["members"])
        k = max(2, min(len(ids), round(len(ids) / leaf_size)))
        x = np.stack([x_of(p) for p in ids]).astype(np.float32)
        child = embedding_tree(x, ids, pages, k, cfg, seed=seed, memberships_per_page=mpp, m=cfg["overlap"]["m"])
        child["level"] = 2
        c["children"] = child
    out["stats"] = {**out["stats"], "split": {**split_stats(out, max_leaf), "leaves_target": leaves_target,
                                              "child_leaf_size": leaf_size}}
    return out


def leaves(tree):
    """The leaf categories in order (a split category is replaced by its children), each with "parent" (index of its
    root category) and "child" (index among the parent's children, or None), as a tree dict routing can read."""
    out = []
    for i, c in enumerate(tree["categories"]):
        kids = (c.get("children") or {}).get("categories")
        if kids:
            out += [{**k, "parent": i, "child": j} for j, k in enumerate(kids)]
        else:
            out.append({**{k: v for k, v in c.items() if k != "children"}, "parent": i, "child": None})
    return {"pages": tree.get("pages"), "categories": out, "stats": tree.get("stats", {})}


def split_stats(tree, max_leaf):
    leaf = leaves(tree)["categories"]
    sizes = sorted(c["size"] for c in leaf)
    return {"max_leaf": max_leaf, "split": sum(1 for c in tree["categories"] if c.get("children")),
            "leaves": len(leaf), "leaf_size_min": sizes[0], "leaf_size_median": sizes[len(sizes) // 2],
            "leaf_size_max": sizes[-1], "leaf_size_mean": sum(sizes) / len(sizes)}


def flash_child_scores(decider, tree, questions, root_scores, cfg, child_top=10, batch=500, say=print):
    """{parent index: {question index: probabilities over its children}} for every split parent among each
    question's top child_top root categories; one shared context per parent (its children as options)."""
    described = tree.get("stats", {}).get("label_kind") == "description"
    header = cfg["headers"]["membership_described" if described else "membership"]
    top = np.argsort(-np.asarray(root_scores), axis=1, kind="stable")[:, :child_top]
    out = {}
    split = [i for i, c in enumerate(tree["categories"]) if c.get("children")]
    for n, i in enumerate(split, 1):
        kids = tree["categories"][i]["children"]["categories"]
        if len(kids) > cfg.get("max_options", 255):
            raise ValueError(f"category {i}: {len(kids)} children, over max_options")
        qi = [q for q in range(len(questions)) if i in top[q]]
        if not qi:
            continue
        opts = [Candidate(f"Category {j + 1}", k["label"]) for j, k in enumerate(kids)]
        got = {}
        for s in range(0, len(qi), batch):
            part = qi[s:s + batch]
            qs = [cfg["questions"]["route_choice"].format(query=questions[q]["text"]) for q in part]
            res = decider.choices([SharedChoiceRequest(header, opts, qs)])
            got.update(zip(part, (np.asarray(p, dtype=np.float64) for p in res.p[0])))
        out[i] = got
        say(f"  children of category {i} ({n}/{len(split)}): {len(kids)} options, {len(qi)} questions")
    return out


def two_level_scores(tree, root_scores, child_scores):
    """[questions, leaves] = P(parent) * P(child | parent); P(child | parent) is uniform where the children were not
    asked. Child probabilities are renormalized over the children (they sum to ~1 already)."""
    root = np.asarray(root_scores, dtype=np.float64)
    cols = []
    for i, c in enumerate(tree["categories"]):
        kids = (c.get("children") or {}).get("categories")
        if not kids:
            cols.append(root[:, i:i + 1])
            continue
        cond = np.full((len(root), len(kids)), 1.0 / len(kids))
        for q, p in child_scores.get(i, {}).items():
            cond[q] = p / max(p.sum(), 1e-12)
        cols.append(root[:, i:i + 1] * cond)
    return np.hstack(cols)


def child_accuracy(tree, questions, child_scores):
    """Given a gold root category that was split and whose children were asked: share of (question, parent) pairs
    where the top child holds the gold page."""
    hits = total = 0
    for i, got in child_scores.items():
        kids = tree["categories"][i]["children"]["categories"]
        for q, p in got.items():
            pid = str(int(questions[q]["page_idx"]))
            gold = [j for j, k in enumerate(kids) if pid in k["members"]]
            if gold:
                total += 1
                hits += int(np.argmax(p)) in gold
    return {"pairs": total, "top1": hits / total if total else None}
