"""Compare routing results across runs built on the same pages and routed on the same questions (PILOT_V3.md,
"Seeding check"). CPU, seconds. route.py --table compares trees within one run; this compares the same kind of tree
across runs: different builds (seeds, seeding methods) of one setting.

  --trees RUN:TREE ...   routing results to compare, e.g. pilot30k:jev_splitf6 pilot30k-s1:jev_splitf6
  --groups NAME=i,j ...  optional: label groups of the trees above by position (0-based), e.g. random=0,1 pp=2,3;
                         prints each group's mean and spread (max - min) per budget and the gap between group means
  --router flash-choice  router whose results are read (routing/<tree>__<router>.json)
  --baseline TREE        optional: also report each run's gap to this tree in the same run (e.g.
                         embedding_splitf6_matched): jev minus k-means, per budget
  --out NAME             also write results/compare/NAME.txt

Recall at an equal share of pages read (1 / 2 / 5 / 10%), as in route.py. Pairs: McNemar on the same questions
(any two systems answering the same questions can be paired, even different trees). Reading a seeding gap: compare
it with the spread between seeds of the same method; a gap no larger than that spread is not evidence either way.
"""
import argparse
import contextlib
import io
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir  # noqa: E402
from jev_rag.route import BUDGETS, budget_recall, gold_positions, mcnemar  # noqa: E402
from route import RESULTS, load_tree  # noqa: E402  (scripts/route.py)


def positions(run, tree, router):
    """{question id: gold position (share of the tree's pages)} for one routing result."""
    folder = data_dir() / "runs" / run
    f = folder / "routing" / f"{tree}__{router}.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: route {tree} in {run} first")
    qs = json.loads(f.read_text())["per_question"]
    t = load_tree(folder, tree)
    pos = gold_positions(np.array([q["scores"] for q in qs]), [q["gold_categories"] for q in qs], t)
    return dict(zip((q["id"] for q in qs), pos))


def recall(pos, ids):
    return budget_recall([pos[i] for i in ids])


def fmt(rec):
    return " ".join(f"{100 * rec[b]:>8.1f}" for b in BUDGETS)


def parse_groups(specs, n):
    out = {}
    for s in specs:
        name, _, idx = s.partition("=")
        ix = [int(x) for x in idx.split(",") if x != ""]
        if not name or not ix or any(i < 0 or i >= n for i in ix):
            raise SystemExit(f"--groups {s!r}: use NAME=i,j with positions 0..{n - 1}")
        out[name] = ix
    return out


def report(keys, pos, groups, base_pos=None):
    ids = sorted(set.intersection(*(set(p) for p in pos)))
    head = " ".join(f"{f'{100 * b:g}%':>8}" for b in BUDGETS)
    print(f"recall at an equal share of pages read, {len(ids)} questions common to all\n")
    print(f"{'#':>2}  {'run:tree':<40} {head}")
    recs = []
    for i, (k, p) in enumerate(zip(keys, pos)):
        recs.append(recall(p, ids))
        print(f"{i:>2}  {k:<40} {fmt(recs[-1])}")
    if base_pos:
        print(f"\ngap to the baseline in the same run (tree minus baseline, points)\n{'#':>2}  {'run:tree':<40} {head}")
        gaps = []
        for i, (k, b) in enumerate(zip(keys, base_pos)):
            rb = recall(b, ids)
            gaps.append({c: recs[i][c] - rb[c] for c in BUDGETS})
            print(f"{i:>2}  {k:<40} " + " ".join(f"{100 * gaps[-1][c]:>+8.1f}" for c in BUDGETS))
    if groups:
        print(f"\ngroups: mean (spread = max - min across its builds)\n{'group':<12} {'builds':>6}  " +
              " ".join(f"{f'{100 * b:g}%':>15}" for b in BUDGETS))
        means = {}
        for name, ix in groups.items():
            means[name] = {c: float(np.mean([recs[i][c] for i in ix])) for c in BUDGETS}
            spread = {c: max(recs[i][c] for i in ix) - min(recs[i][c] for i in ix) for c in BUDGETS}
            print(f"{name:<12} {len(ix):>6}  " +
                  " ".join(f"{100 * means[name][c]:>7.1f} ({100 * spread[c]:4.1f})" for c in BUDGETS))
        for a, b in combinations(groups, 2):
            print(f"{a + ' - ' + b:<20} " + " ".join(f"{100 * (means[a][c] - means[b][c]):>+15.1f}" for c in BUDGETS))
    print("\npaired at equal pages read: first only / second only, McNemar p")
    for i, j in combinations(range(len(keys)), 2):
        cells = []
        for c in BUDGETS:
            x, y, p = mcnemar([pos[i][q] is not None and pos[i][q] <= c for q in ids],
                              [pos[j][q] is not None and pos[j][q] <= c for q in ids])
            cells.append(f"{100 * c:g}%: {x}/{y} p={p:.3f}")
        print(f"  {i} vs {j}  " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trees", nargs="+", required=True)
    ap.add_argument("--groups", nargs="*", default=[])
    ap.add_argument("--router", default="flash-choice")
    ap.add_argument("--baseline")
    ap.add_argument("--out")
    args = ap.parse_args()
    keys = []
    for s in args.trees:
        run, _, tree = s.partition(":")
        if not run or not tree:
            raise SystemExit(f"--trees {s!r}: use RUN:TREE")
        keys.append((run, tree))
    pos = [positions(r, t, args.router) for r, t in keys]
    base = [positions(r, args.baseline, args.router) for r, _ in keys] if args.baseline else None
    groups = parse_groups(args.groups, len(keys))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"# compare_runs.py --router {args.router}" + (f" --baseline {args.baseline}" if args.baseline else ""))
        report([f"{r}:{t}" for r, t in keys], pos, groups, base)
    text = buf.getvalue()
    print(text, end="")
    if args.out:
        out = RESULTS / "compare" / f"{args.out}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
