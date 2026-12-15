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


def prompt_text(label, page_titles, b, cfg, key="prompt"):
    return cfg["proposer"][key].format(parent=label, b=b, titles="\n".join(page_titles))


def typical_titles(category, titles, k):
    """Member titles, highest stored score first (ties by page id), at most k: what a description is written from
    (describe.py's order)."""
    ranked = sorted(category["members"].items(), key=lambda kv: (-kv[1], int(kv[0])))
    return [titles[int(p)] for p, _ in ranked[:k]]


_COLON = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):])?\s*\**(?P<name>[^:*]{2,80}?)\**\s*:\s+(?P<desc>.+)$")
_LINE = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):]|\d+\s*-)?\s*\**(?P<name>[^:*]{2,80}?)\**\s*[:–—-]\s+(?P<desc>.+)$")
_FIELD = re.compile(r"^\s*(?:[-*•]|\(?\d+[.):])?\s*\**(?P<key>name|subcategory|category|title|description|"
                    r"pages|which pages[^:]*|one sentence[^:]*)\**\s*:\s*\**(?P<value>.*?)\**\s*$", re.I)
_SKIP = {"other", "others", "miscellaneous", "none", "name", "subcategory", "category", "description"}


def parse_topics(text, b):
    """The LLM's subcategories as "Name: description", first b distinct names. Accepts one per line
    ("Name: description", numbered, bulleted or bold) and labelled fields over two lines ("Name: X" then
    "Description: Y" or a plain sentence), as models copy the requested format literally. A leftover think block,
    "Other" and lines without a name are ignored."""
    text = text.split("</think>")[-1]
    lines = []
    for ln in text.splitlines():                                # "A - x: ... | A - y: ..." on one line
        lines += ln.split(" | ") if ln.count(" | ") >= 1 else [ln]
    items, cur = [], None
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        f = _FIELD.match(line)
        if f:
            key, value = f.group("key").lower(), f.group("value").strip()
            if key in ("name", "subcategory", "category", "title"):
                inner = _LINE.match(value)                      # "Name: X: description" on one line
                cur = [inner.group("name").strip(), inner.group("desc").strip()] if inner and \
                    inner.group("name").strip().lower() not in _SKIP else [value, ""]
                items.append(cur)
            elif cur is not None and not cur[1]:
                cur[1] = value
            continue
        m = _COLON.match(line) or _LINE.match(line)          # a colon separates the name first, so a dash
        if m:                                                   # inside the name ("A - x: ...") stays in it
            cur = [m.group("name").strip(), m.group("desc").strip()]
            items.append(cur)
        elif cur is not None and not cur[1] and not line.endswith(":"):
            cur[1] = line                                       # the description on the line after the name
    out, seen = [], set()
    for name, desc in items:
        name = name.strip(" *#\"'")
        if not name or name.lower() in _SKIP or name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append(f"{name}: {desc}" if desc else name)
        if len(out) == b:
            break
    return out


def propose(tree, titles, cfg, generate, max_leaf, seed=0, log=print, qwen_labels=False, describe=None):
    """Proposals for every leaf of tree over max_leaf. titles: page_idx -> title. generate(prompts) -> outputs.
    qwen_labels (PILOT_V3.md, "Qwen labels, two channels"): the LLM is shown the category's qwen_label (the
    subcategory text that made it) instead of its exemplar label, with the partition prompt; a category without one
    (the root's) is first described: describe([titles, ...]) -> [description, ...], from its most typical titles.
    Returns {"max_leaf", "categories": [{"path", "size", "label", "b", "topics", "raw", "qwen_label",
    "qwen_label_source"}]}."""
    rng = random.Random(seed)
    todo = leaves_to_split(tree, max_leaf)
    k = cfg["proposer"]["sample_titles"]
    shown = {}
    if qwen_labels:
        missing = [(p, c) for p, c in todo if not c.get("qwen_label")]
        if missing and describe is None:
            raise ValueError(f"{len(missing)} categories have no qwen_label and no describe function was given")
        descs = describe([typical_titles(c, titles, k) for _, c in missing]) if missing else []
        for (p, _), d in zip(missing, descs):
            shown[p] = (d, "described")
        for p, c in todo:
            shown.setdefault(p, (c.get("qwen_label"), "tree"))
        log(f"  qwen labels: {len(missing)} described, {len(todo) - len(missing)} from the tree")
    rows, prompts = [], []
    for path, c in todo:
        b = n_topics(c["size"], cfg)
        label, source = shown.get(path, (c["label"], "exemplars"))
        prompts.append(prompt_text(label, sample_titles(c, titles, k, rng), b, cfg,
                                   "prompt_partition" if qwen_labels else "prompt"))
        rows.append({"path": list(path), "size": c["size"], "label": c["label"], "b": b,
                     **({"qwen_label": label, "qwen_label_source": source} if qwen_labels else {})})
    outs = generate(prompts) if prompts else []
    for r, raw in zip(rows, outs):
        r["topics"], r["raw"] = parse_topics(raw, r["b"]), raw
        log(f"  {r['path']} ({r['size']} pages, b {r['b']}): {len(r['topics'])} subcategories: "
            + "; ".join(t.split(':')[0] for t in r["topics"])[:200])
    return {"max_leaf": max_leaf, "categories": rows}
