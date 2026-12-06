"""PILOT_V2.md v2d, no-loop version: label an existing tree's categories with DecisionRAG's LM descriptions.

The tree's structure (categories and memberships) is unchanged; only each category's label is replaced by one
sentence that Qwen3-8B writes from its members' titles, with DecisionRAG's prompt, model and limits
(decision_rag/describe.py, reused). Titles: all members, at most decision_rag's `typical_titles` (300), "most typical
first" by the score each tree stores per member: Flash's membership probability (jev tree) or cosine to the centroid
(k-means tree), so each tree uses its own notion of typical, as DecisionRAG orders by centroid distance.
"""
from __future__ import annotations

from . import config  # noqa: F401  (puts decision_rag on the path)
from decision_rag.describe import clean, first_line, prompts, shorten_prompts


def typical_titles(tree, titles, limit):
    """Per category: member titles, highest stored score first (ties by page id), at most `limit`."""
    out = []
    for c in tree["categories"]:
        ranked = sorted(c["members"].items(), key=lambda kv: (-kv[1], int(kv[0])))
        out.append([titles[int(p)] for p, _ in ranked[:limit]])
    return out


def describe_trees(trees, titles, drag_cfg, tok, generate, log=print):
    """trees: {name: tree}. One generation pass over every category of every tree (one model load).
    Returns {name: described tree} and {name: per-category rows (description, raw, shortened, truncated)}."""
    limit = drag_cfg["hierarchy"]["typical_titles"]
    texts, keys = [], []
    for name, tree in trees.items():
        for i, ts in enumerate(typical_titles(tree, titles, limit)):
            texts.append(prompts(drag_cfg, tok, [ts])[0])
            keys.append((name, i))
    log(f"{len(texts)} prompts over {len(trees)} trees")
    raw = generate(texts)
    max_words = drag_cfg["describe"]["max_words"]
    long = [i for i, r in enumerate(raw) if len(first_line(r).split()) > max_words]
    short = dict(zip(long, generate(shorten_prompts(drag_cfg, tok, [first_line(raw[i]) for i in long])))) if long else {}
    log(f"{len(long)} descriptions over {max_words} words were shortened by the model")

    described = {n: {**t, "categories": [dict(c) for c in t["categories"]]} for n, t in trees.items()}
    rows = {n: [] for n in trees}
    for j, ((name, i), r) in enumerate(zip(keys, raw)):
        desc, cut = clean(short.get(j, r), max_words)
        c = described[name]["categories"][i]
        c["exemplar_label"], c["label"], c["description"] = c["label"], desc, desc
        rows[name].append({"category": c["id"], "description": desc, "raw": r, "shortened": short.get(j),
                           "truncated": cut})
    for name, t in described.items():
        t["stats"] = {**t["stats"], "label_kind": "description", "description_model": drag_cfg["describe"]["model"],
                      "titles_per_prompt": limit}
    return described, rows
