"""Richer labels without a rebuild (PILOT_V3.md, "More titles"): show each category by e exemplars instead of the
build's 5. The build's exemplars come first, in their order (the pivot first); the rest are the category's other
members by their stored score (jev: Flash's membership probability; k-means: cosine to the centroid), so both trees
are extended by the same rule. Same label_format, so with pivot_sentence a label is the pivot's title and first
sentence, then "Also:" and e - 1 titles. Categories and memberships are unchanged; children are relabelled too.
"""
from __future__ import annotations

import copy

from .build import label_text


def more_exemplars(cat, e):
    ex = [int(x) for x in cat["exemplars"]][:e]
    seen = set(ex)
    rest = sorted(((-float(p), int(m)) for m, p in cat["members"].items() if int(m) not in seen))
    return ex + [m for _, m in rest[:e - len(ex)]]


def relabel(tree, pages, cfg, e):
    """A copy of tree with every category (and child) labelled by e exemplars."""
    out = copy.deepcopy(tree)

    def walk(node):
        for c in node["categories"]:
            c["exemplars"] = more_exemplars(c, e)
            c["label"] = label_text(pages, c["exemplars"], cfg)
            if c.get("children"):
                walk(c["children"])
    walk(out)
    out["stats"] = {**out.get("stats", {}), "label_exemplars": e}
    return out


def label_words(tree):
    """Mean words per label and total words over the root's labels (the largest routing context)."""
    words = [len(c["label"].split()) for c in tree["categories"]]
    return sum(words) / len(words), sum(words)
