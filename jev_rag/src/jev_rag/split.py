"""Version 3 (PILOT_V3.md): split a built tree's large categories a level down, and route through every level.

  split        every leaf with more than max_leaf pages is split again by the same procedure on its members (jev:
               split_node with settings scaled to the node; k-means: k-means on its members). jev: max_depth = 2 is
               one extra level (split, split2); deeper (J5d, "Recursive splitting") splits the new children again
               while they are over max_leaf, down to max_depth levels
  path         a category's position: (root index, child index, ...)
  leaves       the categories with no children: the units routing ranks and the equal-pages metric reads
  scores       score(leaf) = product of P(child | parent) down its path; P(root category) from the root routing.
               Level by level, a split category's children are asked only for the questions that rank it among their
               top `child_top` categories of its depth (by path score); otherwise its score is spread evenly over its
               children. With two levels this is the top child_top root categories, as before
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


CONTEXT_HEADERS = ("assign", "represent", "candidates", "separate", "member", "membership")


def child_settings(cfg, n, pages_per_pivot=PAGES_PER_PIVOT, floor_ratio=FLOOR_RATIO, parent_label=None,
                   children=None):
    """Build settings for a child node of n pages: r = n / pages_per_pivot and the merge floor r * floor_ratio
    (defaults: the root's ratios), one level. parent_label: parent-aware prompts (cfg.parent_context): the parent's
    label opens every header, and the questions ask about what is left beyond the shared topic.
    children (PILOT_V3.md, "Fixed fan-out"): a fixed fan-out instead of one that grows with n: r = 2 x children
    pivots and the merge floor = children, whatever the node's size. Inside a split, merging runs down to the floor,
    so the floor sets the number of children (cleanup can still drop children under cleanup_min_size); the extra
    pivots let merging choose which groups survive. pages_per_pivot and floor_ratio are then unused."""
    c = copy.deepcopy(cfg)
    if children:
        if children < 2:
            raise ValueError("children must be at least 2")
        c["r"] = max(2, min(cfg["r"], 2 * children, n, cfg.get("max_options", 255) - 1))
        c["merge"]["min_clusters"] = min(children, c["r"])
    else:
        c["r"] = max(MIN_R, min(cfg["r"], round(n / pages_per_pivot), cfg.get("max_options", 255) - 1))
        c["merge"]["min_clusters"] = max(2, round(c["r"] * floor_ratio))
    c["depth"] = 1
    if parent_label is not None:
        pc = cfg["parent_context"]
        intro = pc["header"].replace("{parent}", parent_label)     # headers are used verbatim, never formatted
        for k in CONTEXT_HEADERS:
            c["headers"][k] = f"{intro}\n\n{cfg['headers'][k]}"
        c["questions"].update(pc["questions"])
    return c


MIN_SHRINK = 0.9   # a child over max_leaf is split again only if it holds at most this share of its parent's pages


def split_jev(tree, decider, cfg, pages, max_leaf, log=None, say=print, pages_per_pivot=PAGES_PER_PIVOT,
              floor_ratio=FLOOR_RATIO, max_depth=2, min_shrink=MIN_SHRINK, parent_context=False, bar_parent=False,
              proposals=None, topics_final=False, exemplar_pick=None, topics_other=False, children=None):
    """A copy of tree with every leaf larger than max_leaf split by split_node on its members, largest first. New
    children larger than max_leaf are split again, down to max_depth levels (2: the root's categories only, one
    extra level). A child that kept more than min_shrink of its parent is not split again (the split did not take,
    and repeating it would recurse on nearly the same pages); it is listed in stats.split.not_split, as are leaves
    left over max_leaf at max_depth. tree may already be split (e.g. split2): only its leaves are considered.
    parent_context: build the children with parent-aware prompts (child_settings). bar_parent: the category's own
    exemplars (its label pages) may not become a child's pivot or exemplars.
    proposals: option B (propose.py): {path tuple: [topic, ...]}; only those leaves are split, each from its proposed
    subcategories (merge floor = topics * floor_ratio); new children over max_leaf are listed as not split ("no
    proposal": propose for them from this tree, then split again with --from).
    topics_final: with proposals, Builder.split_topics_final instead of split_node: the subcategories are the
    children, the first step is final, children carry qwen_label and exemplar labels (exemplar_pick). A split that
    fails the guard leaves the category a leaf ("proposal failed: ...", proposed for again at the next level).
    children: a fixed fan-out for every split (child_settings); pages_per_pivot and floor_ratio are then unused."""
    if children and proposals is not None:
        raise ValueError("children is for pivot splits; with proposals the subcategories set the fan-out")
    out = copy.deepcopy(tree)
    queue = sorted(((p, c) for p, c in categories_at(out).items() if not has_children(c) and c["size"] > max_leaf),
                   key=lambda pc: -pc[1]["size"])
    say(f"{len(queue)} leaves larger than {max_leaf} pages; splitting down to {max_depth} levels")
    not_split, n = [], 0
    while queue:
        path, c = queue.pop(0)
        if len(path) >= max_depth:
            not_split.append({"path": list(path), "size": c["size"], "reason": "max_depth"})
            continue
        topics = None
        if proposals is not None:
            topics = proposals.get(tuple(path))
            if not topics:
                not_split.append({"path": list(path), "size": c["size"], "reason": "no proposal"})
                continue
        ids = sorted(int(p) for p in c["members"])
        cc = child_settings(cfg, len(ids), pages_per_pivot, floor_ratio,
                            parent_label=c["label"] if parent_context else None, children=children)
        if topics:
            cc["merge"]["min_clusters"] = max(2, round(len(topics) * floor_ratio))
        b = Builder(decider, cc, pages, log)
        if bar_parent:
            b.barred = {int(x) for x in c["exemplars"]}
        log = b.log
        if topics and topics_final:
            child = b.split_topics_final(ids, topics, exemplar_pick, other=topics_other,
                                         parent_qwen=c.get("qwen_label"))
            if child is None:
                not_split.append({"path": list(path), "size": c["size"],
                                  "reason": f"proposal failed: {b.topic_stats['failed']}", "proposed": b.topic_stats})
                say(f"  depth {len(path)} {list(path)}: {len(ids)} pages, proposal failed "
                    f"({b.topic_stats['failed']}); left a leaf: {c['label'][:80]}")
                continue
        else:
            child = b.split_node(ids, topics=topics)
        child["level"] = len(path) + 1
        child["stats"].update(r=cc["r"], min_clusters=cc["merge"]["min_clusters"], parent_context=parent_context,
                              barred=sorted(b.barred))
        c["children"] = child
        n += 1
        start = f"{len(topics)} proposed subcategories" if topics else f"r {cc['r']}"
        say(f"  [{n}] depth {len(path)} {list(path)}: {len(ids)} pages, {start} -> {len(child['categories'])} "
            f"children, sizes {child['stats']['size_min']}/{child['stats']['size_median']}/"
            f"{child['stats']['size_max']} (largest child {child['stats']['size_max'] / len(ids):.0%} of the "
            f"parent): {c['label'][:80]}")
        for j, k in enumerate(child["categories"]):
            if k["size"] <= max_leaf:
                continue
            if k["size"] > min_shrink * len(ids):
                not_split.append({"path": list(path) + [j], "size": k["size"], "reason": "did not shrink"})
            else:
                queue.append((path + (j,), k))
        queue.sort(key=lambda pc: -pc[1]["size"])
    for x in not_split:
        say(f"  not split: {x['path']} ({x['size']} pages, {x['reason']})")
    out["stats"] = {**out["stats"], "split": {**split_stats(out, max_leaf),
                                              "pages_per_pivot": None if children else pages_per_pivot,
                                              "floor_ratio": None if children else floor_ratio,
                                              "children": children, "max_depth": max_depth,
                                              "parent_context": parent_context, "bar_parent": bar_parent,
                                              "not_split": not_split, "proposals": proposals is not None,
                                              "topics_final": bool(topics_final),
                                              "topics_other": bool(topics_other)}}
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


def core_stats(tree):
    """How much of each split category its largest child keeps (the core parent-aware prompts target), and whether
    that child's label pages include the parent's pivot (the parent's topic came back as a child). Works on any split
    tree, old or new."""
    rows = []
    for p, c in categories_at(tree).items():
        if has_children(c):
            top = max(kids_of(c), key=lambda k: k["size"])
            rows.append({"path": list(p), "size": c["size"], "children": len(kids_of(c)),
                         "largest_share": top["size"] / c["size"],
                         "keeps_pivot": int(c["pivot"]) in {int(x) for x in top["exemplars"]}})
    if not rows:
        return {"splits": 0}
    shares = sorted(r["largest_share"] for r in rows)
    return {"splits": len(rows), "largest_share_mean": sum(shares) / len(shares),
            "largest_share_median": shares[len(shares) // 2],
            "over_half": sum(x > 0.5 for x in shares), "keeps_parent_pivot": sum(r["keeps_pivot"] for r in rows),
            "children_mean": sum(r["children"] for r in rows) / len(rows), "rows": rows}


def has_children(c):
    return bool((c.get("children") or {}).get("categories"))


def kids_of(c):
    return c["children"]["categories"]


def categories_at(tree):
    """{path: category} for every category at every depth, in depth-first order (path: (root index, child index,
    ...))."""
    out = {}

    def walk(node, path):
        for i, c in enumerate(node["categories"]):
            out[path + (i,)] = c
            if has_children(c):
                walk(c["children"], path + (i,))
    walk(tree, ())
    return out


def leaves(tree):
    """The leaf categories in depth-first order (a split category is replaced by its children, recursively), each
    with "path", "parent" (its root category's index) and "child" (index among the root category's children, or
    None), as a tree dict routing can read."""
    out = [{**{k: v for k, v in c.items() if k != "children"}, "path": list(p), "parent": p[0],
            "child": p[1] if len(p) > 1 else None}
           for p, c in categories_at(tree).items() if not has_children(c)]
    return {"pages": tree.get("pages"), "categories": out, "stats": tree.get("stats", {})}


def split_stats(tree, max_leaf):
    leaf = leaves(tree)["categories"]
    sizes = sorted(c["size"] for c in leaf)
    return {"max_leaf": max_leaf, "split": sum(1 for c in categories_at(tree).values() if has_children(c)),
            "depth": max(len(c["path"]) for c in leaf),
            "leaves": len(leaf), "leaf_size_min": sizes[0], "leaf_size_median": sizes[len(sizes) // 2],
            "leaf_size_max": sizes[-1], "leaf_size_mean": sum(sizes) / len(sizes)}


def _key(k):
    return k if isinstance(k, tuple) else (k,)       # a root index stands for its path


def node_scores(tree, root_scores, child_scores, upto=None):
    """{path: [questions] P(path)} for every category down to depth upto (default: all): P(root category) from
    root_scores, times P(child | parent) down the path. P(child | parent) is uniform where the children were not
    asked; asked probabilities are renormalized over the children (they sum to ~1 already)."""
    root = np.asarray(root_scores, dtype=np.float64)
    asked = {_key(k): v for k, v in child_scores.items()}
    cats, out, cond = categories_at(tree), {}, {}
    for p in sorted(cats, key=lambda p: (len(p), p)):
        if upto and len(p) > upto:
            break
        if len(p) == 1:
            out[p] = root[:, p[0]]
            continue
        parent = p[:-1]
        if parent not in cond:
            n = len(kids_of(cats[parent]))
            cond[parent] = c = np.full((len(root), n), 1.0 / n)
            for q, pr in asked.get(parent, {}).items():
                c[q] = pr / max(pr.sum(), 1e-12)
        out[p] = out[parent] * cond[parent][:, p[-1]]
    return out


def path_scores(tree, root_scores, child_scores):
    """[questions, leaves] (leaves in leaves() order): the product of probabilities down each leaf's path. Sums to 1
    over the leaves."""
    s = node_scores(tree, root_scores, child_scores)
    return np.stack([s[p] for p, c in categories_at(tree).items() if not has_children(c)], axis=1)


def flash_child_scores(decider, tree, questions, root_scores, cfg, child_top=10, batch=500, say=print):
    """{path: {question index: probabilities over its children}} for every split category, asked level by level:
    at depth d, a split category's children are asked for the questions that rank it among their top child_top
    categories of depth d by path score (depth 1: the root scores); one shared context per split category (its
    children as options)."""
    st = tree.get("stats", {})              # child_label_kind: children labelled by text, root by pages (topic_sim.py)
    described = "description" in (st.get("label_kind"), st.get("child_label_kind"))
    header = cfg["headers"]["membership_described" if described else "membership"]
    cats = categories_at(tree)
    out = {}
    for d in range(1, max(len(p) for p in cats)):
        level = sorted(p for p in cats if len(p) == d)
        split = [p for p in level if has_children(cats[p])]
        if not split:
            continue
        s = node_scores(tree, root_scores, out, upto=d)
        top = np.argsort(-np.stack([s[p] for p in level], axis=1), axis=1, kind="stable")[:, :child_top]
        col = {p: j for j, p in enumerate(level)}
        for n, p in enumerate(split, 1):
            kids = kids_of(cats[p])
            if len(kids) > cfg.get("max_options", 255):
                raise ValueError(f"category {list(p)}: {len(kids)} children, over max_options")
            qi = [int(q) for q in np.flatnonzero((top == col[p]).any(axis=1))]
            if not qi:
                continue
            opts = [Candidate(f"Category {j + 1}", k["label"]) for j, k in enumerate(kids)]
            got = {}
            for b in range(0, len(qi), batch):
                part = qi[b:b + batch]
                qs = [cfg["questions"]["route_choice"].format(query=questions[q]["text"]) for q in part]
                res = decider.choices([SharedChoiceRequest(header, opts, qs)])
                got.update(zip(part, (np.asarray(x, dtype=np.float64) for x in res.p[0])))
            out[p] = got
            say(f"  depth {d}, children of {list(p)} ({n}/{len(split)}): {len(kids)} options, {len(qi)} questions")
    return out


def child_accuracy(tree, questions, child_scores):
    """Given a split category that holds the gold page and whose children were asked: share of (question, category)
    pairs where the top child holds the gold page, overall and by the split category's depth."""
    cats = categories_at(tree)
    by = {}
    for path, got in child_scores.items():
        kids = kids_of(cats[_key(path)])
        d = by.setdefault(len(_key(path)), [0, 0])
        for q, p in got.items():
            pid = str(int(questions[q]["page_idx"]))
            gold = [j for j, k in enumerate(kids) if pid in k["members"]]
            if gold:
                d[1] += 1
                d[0] += int(np.argmax(p)) in gold
    hits, total = sum(h for h, _ in by.values()), sum(t for _, t in by.values())
    return {"pairs": total, "top1": hits / total if total else None,
            "by_depth": {str(d): {"pairs": t, "top1": h / t if t else None} for d, (h, t) in sorted(by.items())}}
