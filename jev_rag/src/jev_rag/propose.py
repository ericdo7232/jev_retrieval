"""Option B for splits (PILOT_V3.md, "LLM-proposed subcategories"): a generative LLM names a category's subcategories,
the decision model places the pages.

  propose   for every leaf over max_leaf, the LLM (Qwen3-8B, decision_rag's describe model) reads the category's label
            and a random sample of its members' titles and proposes up to b subcategories, each "Name: one sentence on
            which pages belong" (b = size / pages_per_topic, within min_topics..max_topics). Written to
            proposals_<name>.json; scripts/propose_topics.py (GPU, decision_rag's environment)
  split     split_node(topics=...): instead of random pivots, each page picks among the proposed subcategories or
            "None" (Builder.assign_topics); then as option A (represent: exemplar labels, merge, cleanup, final
            membership over every page, "None" pages included). scripts/split_tree.py --proposals <name>

Why: Flash only chooses, so it cannot name the directions a category's pages differ in; asked to set the shared topic
aside ("apart from the topic...") it merged more. A generative model asked for the subtopics of "Actor" names distinct
ones by itself. Labels stay exemplar pages (LLM descriptions as labels hurt Flash, PILOT_V2.md v2d-0).
"""
from __future__ import annotations

import random
import re

from .split import categories_at, has_children


def leaves_to_split(tree, max_leaf):
    """[(path, category)] for every leaf over max_leaf, largest first (the order split_jev uses)."""
    out = [(p, c) for p, c in categories_at(tree).items() if not has_children(c) and c["size"] > max_leaf]
    return sorted(out, key=lambda pc: -pc[1]["size"])


def n_topics(size, cfg):
    p = cfg["proposer"]
    return max(p["min_topics"], min(p["max_topics"], round(size / p["pages_per_topic"])))


def sample_titles(category, titles, k, rng):
    ids = sorted(int(m) for m in category["members"])
    pick = ids if len(ids) <= k else sorted(rng.sample(ids, k))
    return [titles[i] for i in pick]


def prompt_text(label, page_titles, b, cfg):
    return cfg["proposer"]["prompt"].format(parent=label, b=b, titles="\n".join(page_titles))


_LINE = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):]|\d+\s*-)?\s*\**(?P<name>[^:*]{2,80}?)\**\s*[:–—-]\s+(?P<desc>.+)$")


def parse_topics(text, b):
    """'Name: description' lines (numbering, bullets and bold allowed), first b distinct names; a leftover think
    block and a trailing "Other" line are ignored."""
    text = text.split("</think>")[-1]
    out, seen = [], set()
    for line in text.splitlines():
        m = _LINE.match(line.strip())
        if not m:
            continue
        name, desc = m.group("name").strip(), m.group("desc").strip()
        key = name.lower()
        if key in seen or key in {"other", "others", "miscellaneous", "none"}:
            continue
        seen.add(key)
        out.append(f"{name}: {desc}")
        if len(out) == b:
            break
    return out


def propose(tree, titles, cfg, generate, max_leaf, seed=0, log=print):
    """Proposals for every leaf of tree over max_leaf. titles: page_idx -> title. generate(prompts) -> outputs.
    Returns {"max_leaf", "categories": [{"path", "size", "label", "b", "topics", "raw"}]}."""
    rng = random.Random(seed)
    todo = leaves_to_split(tree, max_leaf)
    k = cfg["proposer"]["sample_titles"]
    rows, prompts = [], []
    for path, c in todo:
        b = n_topics(c["size"], cfg)
        prompts.append(prompt_text(c["label"], sample_titles(c, titles, k, rng), b, cfg))
        rows.append({"path": list(path), "size": c["size"], "label": c["label"], "b": b})
    outs = generate(prompts) if prompts else []
    for r, raw in zip(rows, outs):
        r["topics"], r["raw"] = parse_topics(raw, r["b"]), raw
        log(f"  {r['path']} ({r['size']} pages, b {r['b']}): {len(r['topics'])} subcategories: "
            + "; ".join(t.split(':')[0] for t in r["topics"])[:200])
    return {"max_leaf": max_leaf, "categories": rows}
