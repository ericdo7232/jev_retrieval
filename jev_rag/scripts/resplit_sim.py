"""Simulated fixes for the final membership of jev splits (PILOT_V3.md, "Final membership fixes"). CPU only: no
model calls; every page's distribution over its node's children is already in calls_<name>.jsonl.

  --run NAME        the run ($JEV_DIR/runs/NAME/)
  --name NAME       the jev split to rebuild (tree_NAME.json, calls_NAME.jsonl; e.g. split2r)
  --variants ...    which rebuilt trees to write (default: single merged hub sample)
  --alpha 1.0       hub: strength of the correction
  --seeds 0 1 2     sample: one tree per seed
  --calls NAME ...  more call logs to read (a split made --from another split: its source's calls too)
  --force           overwrite existing outputs

Variants. Each one changes only which children a page joins at every split node, top-down from the root's split
categories. The children, their labels and the root are the same as in the source tree:

  replay   the logged rule again (a check, not written): must give back the source tree exactly
  single   no overlap: every page joins only its top child at every split node (the proposal's single-membership
           ablation, never run): does the overlap rule help at equal pages read?
  merged   fix (a): a page's main child is the group it was in after merge (the children are those groups); the
           membership pass only adds overlap (the usual dropoff rule: up to m - 1 more children within delta of the
           page's best). Pages whose merged group was dropped (cleanup) or that were in none take their top choice
  hub      fix 3 (hub correction): score_j = p_j / mean_j^alpha, mean_j = child j's mean probability over the node's
           pages; top and overlap by the normalized scores. A label every page likes a little is discounted
  sample   not the argmax: the main child is drawn from the page's distribution (seeded); overlap as usual

Pages a node never logged (a parent's change brought them in) join the child whose e5 centroid (of its source
members) is closest, top child only; the count is printed. Writes tree_<name>_<variant>.json (sample:
tree_<name>_sample<seed>.json), routable as --tree jev_<name>_<variant>.
"""
import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, child_settings, core_stats, has_children, kids_of, split_stats  # noqa: E402
from split_diagnose import FIRST, replay_search, segments  # noqa: E402

VARIANTS = ("single", "merged", "hub", "sample")


def passes(rows):
    """The membership passes of one split in order: [(n options, {page: p})]. A pass ends where round /
    final_cleanup changes."""
    out, key = [], object()
    for r in rows:
        if r["step"] != "membership":
            continue
        k = (r.get("round"), r.get("final_cleanup"))
        if k != key:
            out.append((len(r["p"]), {}))
            key = k
        out[-1][1][int(r["about"])] = r["p"]
    return out


def joins(primary, scores, p, cfg):
    """Children a page joins: primary, then (unless its best probability is under flat_flag) the dropoff rule over
    scores, at most m in all (build.Builder.membership with the main child given)."""
    out = [primary]
    o = cfg["overlap"]
    if max(p) < cfg["flat_flag"] or o["rule"] == "none":
        return out
    top = max(scores)
    for j in sorted(range(len(scores)), key=lambda j: (-scores[j], j)):
        if len(out) >= o["m"]:
            break
        if j == primary:
            continue
        if scores[j] > 0 and math.log(top) - math.log(scores[j]) <= o["delta"]:
            out.append(j)
        else:
            break
    return out


def argmax(x):
    return max(range(len(x)), key=lambda j: (x[j], -j))


def node_info(rows, stats, cfg, tau, n_kids):
    """From one split's calls: the last pass's distributions, and each page's merged group as a child index (None
    when the merge replay fails or the group was dropped). Checks that the final cleanup replay ends with n_kids."""
    ps = passes(rows)
    if not ps:
        return None, "no membership rows"
    info = {"p": ps[-1][1], "group": None, "note": None}
    if ps[-1][0] != n_kids:
        return None, f"last pass has {ps[-1][0]} options, the tree {n_kids} children"
    g, err = replay_search(rows, stats, tau, cfg["cleanup_min_size"])
    if err:
        info["note"] = f"merge replay failed ({err}); merged keeps this node as built"
        return info, None
    cats = g["cleanup"]
    if len(cats) != ps[0][0]:
        info["note"] = f"{len(cats)} groups after cleanup, {ps[0][0]} options in the first pass; merged keeps it"
        return info, None
    idx = list(range(len(cats)))                  # which cleanup groups the current pass's options are
    for (n_prev, prev), (n, _) in zip(ps, ps[1:]):
        count = [0] * n_prev
        for p in prev.values():
            for j in joins(argmax(p), p, p, cfg):
                count[j] += 1
        small = {j for j, c in enumerate(count) if c < cfg["cleanup_min_size"]}
        idx = [x for j, x in enumerate(idx) if j not in small]
        if len(idx) != n:
            info["note"] = f"final cleanup replay gives {len(idx)} options, the pass has {n}; merged keeps it"
            return info, None
    child_of = {x: j for j, x in enumerate(idx)}
    info["group"] = {pid: child_of.get(i) for i, m in enumerate(cats) for pid in m}
    return info, None


def match_nodes(tree, call_files):
    """{path: (rows, children stats)} for every split category with a logged split, matched by its exact page set."""
    by_pages = {}
    for f in call_files:
        for seg in segments(f):
            by_pages[frozenset(int(r["about"]) for r in seg if r["step"] in FIRST)] = seg
    out = {}
    for path, c in categories_at(tree).items():
        if has_children(c):
            seg = by_pages.get(frozenset(int(p) for p in c["members"]))
            if seg is not None:
                out[path] = seg
    return out


def load_infos(run, name, tree, cfg, tau, calls=(), say=print):
    """{path: node_info} for every split category of tree_<name>.json with a logged split (calls_<name>.jsonl plus
    calls_<c>.jsonl for c in calls); nodes that cannot be read are reported and left out."""
    chain, t = [name], tree                   # a split made --from another split: its source's calls too
    while (src := (t["stats"].get("split", {}).get("from") or {}).get("tree")):
        n = src[len("tree_"):-len(".json")]
        if n in chain or not (run / src).exists():
            break
        chain.append(n)
        t = json.loads((run / src).read_text())
    files = [run / f"calls_{n}.jsonl" for n in chain + [c for c in calls if c not in chain]]
    segs = match_nodes(tree, [f for f in files if f.exists()])
    cats = categories_at(tree)
    split = [p for p, c in cats.items() if has_children(c)]
    say(f"{run.name} {name}: {len(split)} split categories, {len(segs)} with logged calls")
    infos = {}
    for path in split:
        if path not in segs:
            say(f"  {list(path)}: no logged split (kept as built; --calls for a source split's log)")
            continue
        c = cats[path]
        st = dict(c["children"]["stats"])
        if "min_clusters" not in st:
            sp = tree["stats"]["split"]
            st["min_clusters"] = child_settings(cfg, len(c["members"]), sp.get("pages_per_pivot") or 50,
                                                sp.get("floor_ratio") or 0.25,
                                                children=sp.get("children"))["merge"]["min_clusters"]
        inf, err = node_info(segs[path], st, cfg, tau, len(kids_of(c)))
        if err:
            say(f"  {list(path)}: {err} (kept as built)")
            continue
        if inf["note"]:
            say(f"  {list(path)}: {inf['note']}")
        infos[path] = inf
    return infos


def rebuild(tree, infos, variant, cfg, fallback, alpha=1.0, seed=0):
    """A copy of tree with every split node's children re-membered by variant, top-down. Returns (tree, counts)."""
    out = copy.deepcopy(tree)
    rng = random.Random(seed)
    n = {"pages": 0, "moved": 0, "fallback": 0, "kept_as_built": 0}

    def visit(c, path, members):
        kids = kids_of(c)
        inf = infos.get(path)
        orig = [{int(x) for x in k["members"]} for k in kids]
        prior = None
        if inf and variant == "hub":
            ps = np.array(list(inf["p"].values()), dtype=np.float64)
            prior = np.maximum(ps.mean(axis=0), 1e-12) ** alpha
        new = [dict() for _ in kids]
        for pid in sorted(members):
            n["pages"] += 1
            p = inf["p"].get(pid) if inf else None
            if p is None:
                was = [j for j, m in enumerate(orig) if pid in m]
                if was and not inf:                      # no log for this node: as built
                    for j in was:
                        new[j][pid] = kids[j]["members"][str(pid)]
                    n["kept_as_built"] += 1
                else:
                    new[fallback(pid, path, orig)][pid] = 0.0
                    n["fallback"] += 1
                continue
            scores, primary = p, argmax(p)
            if variant == "hub":
                s = [x / w for x, w in zip(p, prior)]
                tot = sum(s)
                scores = [x / tot for x in s]
                primary = argmax(scores)
            elif variant == "sample":
                primary = rng.choices(range(len(p)), weights=p)[0]
            elif variant == "merged":
                if inf["group"] is None:                 # merge replay failed: as built
                    for j in (j for j, m in enumerate(orig) if pid in m):
                        new[j][pid] = p[j]
                    n["kept_as_built"] += 1
                    continue
                g = inf["group"].get(pid)
                primary = g if g is not None else argmax(p)
            elif variant not in ("replay", "single"):
                raise ValueError(variant)
            n["moved"] += primary != argmax(p)
            for j in ([primary] if variant == "single" else joins(primary, scores, p, cfg)):
                new[j][pid] = p[j]
        for k, m in zip(kids, new):
            k["members"] = {str(pid): round(v, 6) for pid, v in sorted(m.items())}
            k["size"] = len(m)
        for j, k in enumerate(kids):
            if has_children(k):
                visit(k, path + (j,), {int(x) for x in k["members"]})
        keep = [k for k in kids if k["size"] > 0]
        c["children"]["categories"] = keep or kids[:1]

    for i, c in enumerate(out["categories"]):
        if has_children(c):
            visit(c, (i,), {int(x) for x in c["members"]})
    return out, n


def e5_fallback():
    """Nearest child by e5 centroid of its source members (cosine), loaded on first use."""
    cache = {}

    def pick(pid, path, orig):
        if "x" not in cache:
            from decision_rag.config import nq_dir
            cache["x"] = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
        x = cache["x"]
        if path not in cache:
            cents = np.stack([np.asarray(x[sorted(m)], dtype=np.float32).mean(axis=0) if m else
                              np.zeros(x.shape[1], np.float32) for m in orig])
            cache[path] = cents / np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12)
        return int(np.argmax(cache[path] @ np.asarray(x[pid], dtype=np.float32)))
    return pick


def differences(a, b):
    """Pages whose set of leaves differs between two trees with the same structure."""
    def where(t):
        out = {}
        for path, c in categories_at(t).items():
            if not has_children(c):
                for p in c["members"]:
                    out.setdefault(int(p), set()).add(path)
        return out
    x, y = where(a), where(b)
    return sum(x.get(p) != y.get(p) for p in x.keys() | y.keys())


def describe(tree, name, counts=None):
    cs, st = core_stats(tree), split_stats(tree, None)
    pages = len({int(p) for c in tree["categories"] for p in c["members"]})
    mem = st["leaves"] * st["leaf_size_mean"]
    line = (f"{name:<22} leaves {st['leaves']:>4}, sizes {st['leaf_size_min']}/{st['leaf_size_median']}/"
            f"{st['leaf_size_max']}, memberships per page {mem / pages:.2f}; largest child keeps "
            f"{100 * cs.get('largest_share_mean', 0):.0f}% of its parent (median "
            f"{100 * cs.get('largest_share_median', 0):.0f}%, over half in {cs.get('over_half', 0)}/{cs['splits']})")
    if counts:
        line += (f"; main child moved for {100 * counts['moved'] / max(1, counts['pages']):.1f}% of placements, "
                 f"{counts['fallback']} e5 fallbacks, {counts['kept_as_built']} kept as built")
    print(line, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--calls", nargs="*", default=[])
    ap.add_argument("--tau", type=float)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()["build"]
    tau = args.tau if args.tau is not None else cfg["merge"]["tau"]
    run = data_dir() / "runs" / args.run
    tree = json.loads((run / f"tree_{args.name}.json").read_text())
    infos = load_infos(run, args.name, tree, cfg, tau, args.calls)
    fb = e5_fallback()
    check, _ = rebuild(tree, infos, "replay", cfg, fb)
    diff = differences(tree, check)
    print(f"replay check: {diff} pages placed differently from the source tree (must be 0)\n", flush=True)
    if diff:
        raise SystemExit("the replay does not reproduce the source tree; not writing simulated trees")
    describe(tree, args.name)
    todo = [(v, s) for v in args.variants for s in (args.seeds if v == "sample" else [None])]
    for v, s in todo:
        name = f"{args.name}_{v}" + (str(s) if s is not None else "")
        out = run / f"tree_{name}.json"
        if out.exists() and not args.force:
            print(f"{out} exists; --force to redo it")
            continue
        t, counts = rebuild(tree, infos, v, cfg, fb, alpha=args.alpha, seed=s or 0)
        t["stats"]["split"] = {**tree["stats"]["split"], **split_stats(t, tree["stats"]["split"].get("max_leaf")),
                               "simulated": {"source": f"tree_{args.name}.json", "variant": v, "seed": s,
                                             "alpha": args.alpha if v == "hub" else None, **counts}}
        out.write_text(json.dumps(t, indent=1))
        describe(t, name, counts)
    print(f"\nroute each with: scripts/route.py --run {args.run} --router e5 --tree jev_<name>")


if __name__ == "__main__":
    main()
