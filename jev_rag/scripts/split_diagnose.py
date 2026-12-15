"""Where does a split's big child form? (PILOT_V3.md, "Where the core forms"). Light, CPU, reads logs only.

  --run NAME    the run ($JEV_DIR/runs/NAME/)
  --name NAME   the split (tree_NAME.json and calls_NAME.jsonl, e.g. split2 on pilot10k, split2r on pilot30k-pp)
  --tau 0.75    the merge threshold the split ran with (config build.merge.tau by default)

For every split category it rebuilds, from the logged calls, the largest group's share of the category's pages at
each step of split_node:

  assign    each page's top pivot (the first grouping)
  merge     after the merge rounds, replayed from the logged candidate picks and the own-shares stored in the tree
            (checked against the stored number of merges per round)
  cleanup   after groups under cleanup_min_size are dropped (their pages are then unplaced until membership)
  member    each page's top category in the last membership pass (the final grouping, before overlap)
  final     the largest child in the tree (with overlap, as core_stats reports it)

and how much of the final largest child's pages (top choice) came from the largest assign group and the largest
merged group: if most do, the core was already there at that step. The log has no split ids: a split's calls are
consecutive and start with its assign step, and segments are matched to split categories by page count, in the
order the split ran (largest first).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, child_settings, has_children, kids_of  # noqa: E402


FIRST = ("assign", "assign_topic")     # a split's first grouping: random pivots, or proposed subcategories (option B)


def segments(path):
    """The calls of each split, in order: a list of rows per split (a split starts at an assign row that follows a
    non-assign row)."""
    out, prev = [], None
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["step"] in FIRST and prev not in FIRST:
                out.append([])
            if out:
                out[-1].append(r)
            prev = r["step"]
    return out


def argmax(p):
    return max(range(len(p)), key=lambda j: (p[j], -j))


def replay_search(rows, stats, tau, min_size, eps=0.0005, max_flips=2):
    """replay, and when it fails, again with the merge decisions on shares within eps of tau flipped (the tree stores
    shares rounded to 3 decimals, so one at tau may have gone either way): one flip, then two. Returns (groups, err)."""
    from itertools import combinations
    g, err = replay(rows, stats, tau, min_size)
    if not err:
        return g, None
    near = [(rd["round"], k) for rd in stats.get("merge_rounds", []) for k, s in enumerate(rd["own_shares"])
            if abs(s - tau) <= eps]
    for n in range(1, min(max_flips, len(near)) + 1):
        for flips in combinations(near, n):
            g2, err2 = replay(rows, stats, tau, min_size, frozenset(flips))
            if not err2:
                return g2, None
    return None, err


def replay(rows, stats, tau, min_size, flips=frozenset()):
    """Groups (page sets) after assign, after merge and after cleanup, and the last membership's top choices.
    flips: (round, k) merge tests whose stored share is decided the other way (replay_search)."""
    assign = [r for r in rows if r["step"] in FIRST]
    groups = {}
    for r in assign:
        j = argmax(r["p"])
        if r["step"] == "assign_topic" and j == len(r["options"]) - 1:
            continue                            # "None": in no group until the final membership
        groups.setdefault(j, set()).add(int(r["about"]))
    clusters = [(i + 1, groups[k]) for i, k in enumerate(sorted(groups))]       # ids 1.. in pivot order, as assign
    after_assign = [set(m) for _, m in clusters]
    next_id = len(clusters)
    kept, checks = set(), []
    for rd in stats.get("merge_rounds", []):
        cand = [r for r in rows if r["step"] == "candidates" and r.get("round") == rd["round"]]
        ids = [c for c, _ in clusters]
        if [r["about"] for r in cand] != ids:
            return None, (f"round {rd['round']}: candidate rows do not match the replayed clusters (an earlier round's share "
                          f"is stored rounded to 3 decimals; one at tau can flip a merge)")
        top = []
        for i, r in enumerate(cand):
            p = [0.0 if j == i else x for j, x in enumerate(r["p"])]
            top.append(argmax(p))
        n = len(clusters)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if top[i] == j and top[j] == i]
        pairs = [(i, j) for i, j in pairs if frozenset((ids[i], ids[j])) not in kept]
        shares = rd["own_shares"]
        if len(shares) != len(pairs):
            return None, f"round {rd['round']}: {len(pairs)} replayed pairs, {len(shares)} stored shares"
        fails = [(s < tau) != ((rd["round"], k) in flips) for k, s in enumerate(shares)]
        failing = sorted((s, k) for k, s in enumerate(shares) if fails[k])
        kept |= {frozenset((ids[i], ids[j])) for k, ((i, j), s) in enumerate(zip(pairs, shares)) if not fails[k]}
        budget = n - stats["min_clusters"]
        merging = [pairs[k] for _, k in failing[:max(0, budget)]]
        checks.append(len(merging) == rd["merged"])
        gone = {x for pr in merging for x in pr}
        merged = []
        for i, j in merging:
            next_id += 1
            merged.append((next_id, clusters[i][1] | clusters[j][1]))
        clusters = [c for k, c in enumerate(clusters) if k not in gone] + merged
    if not all(checks):
        return None, "replayed merges differ from the stored counts (another tau?)"
    after_merge = [set(m) for _, m in clusters]
    big = [m for m in after_merge if len(m) >= min_size] or [max(after_merge, key=len)]
    member_rows = [r for r in rows if r["step"] == "membership"]
    last = {}
    for r in member_rows:                       # passes in order; the last pass wins (final cleanup re-asks all)
        last[int(r["about"])] = argmax(r["p"])
    top_groups = {}
    for pid, j in last.items():
        top_groups.setdefault(j, set()).add(pid)
    return {"assign": after_assign, "merge": after_merge, "cleanup": big,
            "member": list(top_groups.values())}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tau", type=float)
    args = ap.parse_args()
    cfg = load_config()["build"]
    tau = args.tau if args.tau is not None else cfg["merge"]["tau"]
    min_size = cfg["cleanup_min_size"]
    run = data_dir() / "runs" / args.run
    tree = json.loads((run / f"tree_{args.name}.json").read_text())
    splits = [(p, c) for p, c in categories_at(tree).items() if has_children(c)]
    segs = segments(run / f"calls_{args.name}.jsonl")
    print(f"{args.run} {args.name}: {len(splits)} split categories, {len(segs)} logged splits; tau {tau}, "
          f"cleanup at {min_size} pages\n")
    todo = list(splits)
    rows_out = []
    print("largest group's share of the category's pages after each step; groups: count after assign / merge / "
          "cleanup / in the tree; core from: share of the final largest group's pages that were in the largest "
          "assign / merged group\n")
    print(f"{'split':<14} {'pages':>5} {'groups':>13}  {'assign':>6} {'merge':>6} {'clean':>6} {'member':>6} "
          f"{'final':>6}  {'core from assign':>16} {'merge':>6}  label")
    for seg in segs:
        n = len({int(r["about"]) for r in seg if r["step"] in FIRST})
        match = next((k for k, (_, c) in enumerate(todo) if len(c["members"]) == n), None)
        if match is None:
            print(f"  a logged split of {n} pages matches no split category; skipped")
            continue
        path, c = todo.pop(match)
        st = dict(c["children"]["stats"])
        if "min_clusters" not in st:            # older splits did not store it: the same rule as split_jev
            sp = tree["stats"]["split"]
            st["min_clusters"] = child_settings(cfg, n, sp.get("pages_per_pivot") or 50,
                                                sp.get("floor_ratio") or 0.25,
                                                children=sp.get("children"))["merge"]["min_clusters"]
        g, err = replay_search(seg, st, tau, min_size)
        if err:
            print(f"{str(list(path)):<14} {n:>5}  {err}")
            continue
        if len(g["assign"]) != st.get("clusters_after_assign", len(g["assign"])):
            print(f"{str(list(path)):<14} {n:>5}  assign groups {len(g['assign'])} vs stored "
                  f"{st['clusters_after_assign']}: wrong match?")
            continue
        share = {k: max(len(m) for m in v) / n for k, v in g.items()}
        final = max(len(k["members"]) for k in kids_of(c)) / len(c["members"])
        core = max(g["member"], key=len)
        big_a, big_m = max(g["assign"], key=len), max(g["merge"], key=len)
        from_a, from_m = len(core & big_a) / len(core), len(core & big_m) / len(core)
        counts = f"{len(g['assign'])}/{len(g['merge'])}/{len(g['cleanup'])}/{len(kids_of(c))}"
        print(f"{str(list(path)):<14} {n:>5} {counts:>13}  {100 * share['assign']:>5.0f}% "
              f"{100 * share['merge']:>5.0f}% {100 * share['cleanup']:>5.0f}% {100 * share['member']:>5.0f}% "
              f"{100 * final:>5.0f}%  {100 * from_a:>15.0f}% {100 * from_m:>5.0f}%  {c['label'][:50]}")
        rows_out.append({"path": list(path), "pages": n, **{k: share[k] for k in share}, "final": final,
                         "core_from_assign": from_a, "core_from_merge": from_m})
    if todo:
        print(f"\n{len(todo)} split categories had no logged split (e.g. a log from another run of this split)")
    if rows_out:
        k = len(rows_out)
        mean = {key: sum(r[key] for r in rows_out) / k for key in
                ("assign", "merge", "cleanup", "member", "final", "core_from_assign", "core_from_merge")}
        print(f"\nmean over {k} splits: largest group {100 * mean['assign']:.0f}% after assign, "
              f"{100 * mean['merge']:.0f}% after merge, {100 * mean['cleanup']:.0f}% after cleanup, "
              f"{100 * mean['member']:.0f}% at the final membership (top choice), {100 * mean['final']:.0f}% in the "
              f"tree (with overlap). The final core's pages: {100 * mean['core_from_assign']:.0f}% were in the "
              f"largest assign group, {100 * mean['core_from_merge']:.0f}% in the largest merged group.")


if __name__ == "__main__":
    main()
