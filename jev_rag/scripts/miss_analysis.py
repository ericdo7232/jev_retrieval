"""Where do routing misses land, and which multiple membership would fix them? (RESULTS.md, "Miss analysis"). CPU,
reads routing results and logged calls; no new calls. Diagnostic only (dev questions): it says which kind of
membership to build, not its settings (fit those on tune_fit routing).

  --run NAME        the run ($JEV_DIR/runs/NAME/)
  --trees ...       split trees with a routing result (default: jev_split2r and every k-means tree matched to it)
  --router NAME     default flash-choice
  --calls NAME ...  more call logs (a split made --from another split)

1. For every question whose gold page is not in the router's top k leaves (k = 1, 5, 10): the closest any of
   those top k leaves comes to a leaf holding the gold page, by their lowest common ancestor:
     same split    the two leaves are children of the same split node (siblings): overlap inside a split, as the
                   current dropoff rule does, could have placed the page there
     same root     same root category, different branch: overlap higher up would be needed
     other root    different root categories: only membership across branches fixes it
2. jev trees with logged calls: for each miss, the factor the page's membership would have needed: p(top child) /
   p(the router's child) at the common ancestor node, from the page's logged distribution (the current rule
   joins within a factor 2, at most 3 children). For "same root" misses, a copy at that node is necessary but
   not sufficient (the page must also go down to that leaf), so their counts are an upper bound.
3. The cost of each factor f: memberships at the split nodes if every page joined every child within f of its
   best (no limit on m), against the current rule's.
Writes results/<run>/misses.txt.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, has_children  # noqa: E402
from resplit_sim import argmax, joins, load_infos  # noqa: E402
from route import tree_file  # noqa: E402

KS = (1, 5, 10)
FACTORS = (1.5, 2, 3, 5, 10, 20, 50)
CLASSES = ("same split", "same root", "other root")


def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def relation(a, b):
    """Lowest common ancestor class of two leaf paths (tuples), and its depth (0 = above the root categories)."""
    n = common(a, b)
    if n == 0:
        return "other root", 0
    if n == len(a) - 1 == len(b) - 1:
        return "same split", n
    return "same root", n


def needed_factor(top_leaf, gold_leaf, pid, infos):
    """p(top child) / p(child towards top_leaf) for the page at the two leaves' common ancestor (None when that node
    has no logged distribution for the page, or is the root)."""
    n = common(top_leaf, gold_leaf)
    node = tuple(top_leaf[:n])
    if n == 0 or node not in infos:
        return None
    p = infos[node]["p"].get(pid)
    if p is None:
        return None
    j = top_leaf[n]
    return math.inf if p[j] <= 0 else max(p) / p[j]


def analyse(leaf_paths, per_question, infos=None, ks=KS):
    """leaf_paths: per routed leaf its path tuple (routing column order). per_question: routing rows (scores,
    gold_categories, page_idx). Returns {k: {"questions", "misses", class: count, "factors": [(class, f)]}}."""
    out = {}
    for k in ks:
        r = {"questions": 0, "misses": 0, **{c: 0 for c in CLASSES}, "factors": []}
        for q in per_question:
            gold = q["gold_categories"]
            if not gold:
                continue
            r["questions"] += 1
            s = q["scores"]
            top = sorted(range(len(s)), key=lambda j: (-s[j], j))[:k]
            if set(top) & set(gold):
                continue
            r["misses"] += 1
            best = min((relation(leaf_paths[t], leaf_paths[g]) for t in top for g in gold),
                       key=lambda cr: (CLASSES.index(cr[0]), -cr[1]))
            r[best[0]] += 1
            if infos is not None:
                fs = [(relation(leaf_paths[t], leaf_paths[g])[0], needed_factor(leaf_paths[t], leaf_paths[g],
                                                                                int(q["page_idx"]), infos))
                      for t in top for g in gold]
                fs = [(c, f) for c, f in fs if f is not None]
                if fs:
                    r["factors"].append(min(fs, key=lambda cf: (cf[1], CLASSES.index(cf[0]))))
        out[k] = r
    return out


def membership_cost(infos, cfg, factors=FACTORS):
    """Memberships at the split nodes: the current rule's, and with every child within f of the page's best."""
    cur, by_f = 0, {f: 0 for f in factors}
    for inf in infos.values():
        for p in inf["p"].values():
            cur += len(joins(argmax(p), p, p, cfg))
            top = max(p)
            for f in factors:
                by_f[f] += 1 if top < cfg["flat_flag"] else sum(x > 0 and top / x <= f for x in p)
    return cur, by_f


def report(name, res, cost=None, factors=FACTORS):
    lines = [f"\n== {name}"]
    lines.append(f"{'k':>3} {'misses':>14}  " + "  ".join(f"{c:>12}" for c in CLASSES))
    for k, r in res.items():
        m = max(1, r["misses"])
        lines.append(f"{k:>3} {r['misses']:>5} ({100 * r['misses'] / max(1, r['questions']):4.1f}%)  "
                     + "  ".join(f"{r[c]:>5} ({100 * r[c] / m:3.0f}%)" for c in CLASSES))
    if cost is None:
        return "\n".join(lines)
    cur, by_f = cost
    lines.append("\nmisses a copy at the common ancestor would fix (same split = exact; same root = at most), "
                 "and the memberships it costs at the split nodes:")
    head = f"{'factor':>7} {'memberships':>17}  " + "  ".join(f"{f'k={k}: split + root':>19}" for k in res)
    lines.append(head)
    for f in factors:
        cells = []
        for k, r in res.items():
            a = sum(c == "same split" and x <= f for c, x in r["factors"])
            b = sum(c == "same root" and x <= f for c, x in r["factors"])
            cells.append(f"{a:>8} + {b:<8}")
        lines.append(f"{f:>7g} {by_f[f]:>9} ({by_f[f] / cur:4.2f}x)  " + "  ".join(f"{c:>19}" for c in cells))
    lines.append(f"current rule (factor 2, at most 3): {cur} memberships at the split nodes")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--trees", nargs="*")
    ap.add_argument("--router", default="flash-choice")
    ap.add_argument("--calls", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config()["build"]
    run = data_dir() / "runs" / args.run
    folder = run / "routing"
    trees = args.trees or sorted(
        f.stem.split("__")[0] for f in folder.glob(f"*__{args.router}.json")
        if re.fullmatch(r"jev_split2r|embedding_split2r_matched(_root\d+)?", f.stem.split("__")[0]))
    text = [f"# scripts/miss_analysis.py --run {args.run} --router {args.router} ({time.strftime('%Y-%m-%d %H:%M')})",
            "misses at k: gold page in none of the router's top k leaves; closest top-k leaf to a gold leaf by "
            "common ancestor (same split / same root category / other root category)"]
    for t in trees:
        full = json.loads((run / tree_file(t)).read_text())
        paths = [p for p, c in categories_at(full).items() if not has_children(c)]
        r = json.loads((folder / f"{t}__{args.router}.json").read_text())
        if len(r["per_question"][0]["scores"]) != len(paths):
            raise SystemExit(f"{t}: {len(paths)} leaves, routing has {len(r['per_question'][0]['scores'])} scores")
        infos = None
        if t.startswith("jev_") and (run / f"calls_{t[4:]}.jsonl").exists():
            infos = load_infos(run, t[4:], full, cfg, cfg["merge"]["tau"], args.calls, say=lambda s: None)
        res = analyse(paths, r["per_question"], infos)
        text.append(report(t, res, membership_cost(infos, cfg) if infos else None))
        print(text[-1], flush=True)
    res_dir = Path(os.environ.get("JEV_RESULTS_DIR") or Path(__file__).resolve().parents[1] / "results")
    out = res_dir / args.run / "misses.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(text) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
