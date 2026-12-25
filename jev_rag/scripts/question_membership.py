"""J5i, step 3 (PILOT_V3.md, "Membership by routed questions"): new memberships from the routed page questions, scored
with Flash by reusing each tree's dev routing. CPU, a minute (slurm/qmember.sub).

  --run NAME        the build
  --trees ...       split trees as route.py names them, each routed on dev and with every qroute shard
                    (route_page_questions.py), e.g. jev_splitf6_e15 embedding_splitf6_matched_root100_e15
  --rules ...       default: top1 top1+own matched (questions.assign), each with all of a page's questions and, as
                    "<rule>@1", with its first question only
  --baseline ...    other trees of the run, with their own dev routing (e.g. embedding_splitf6_matched_e15)
  --out NAME        results/RUN/<NAME>.txt (default qmember_<first tree>)
  --save            also write each variant as a tree file next to its tree (<tree file stem>_q<rule>.json), leaves only

Exact, not an approximation: every leaf is kept with its label (empty ones too), and a leaf's Flash score never
depends on its members, so each variant's dev scores are its tree's, in the same order.
Pairs: each variant vs its own tree as routed, and the same variant across trees (jev vs k-means, both re-placed by
the same rule).
"""
import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir  # noqa: E402
from jev_rag.questions import assign, check_leaves, moves, page_scores, shape, source_memberships  # noqa: E402
from jev_rag.questions import variant_leaves  # noqa: E402
from jev_rag.route import BUDGETS, budget_recall, gold_categories, gold_positions, mcnemar  # noqa: E402
from jev_rag.split import leaves  # noqa: E402
from route import RESULTS, load_tree, tree_file  # noqa: E402


def load_shards(run, tree):
    files = sorted((run / "qroute").glob(f"{tree}.*of*.npz"))
    files = [f for f in files if re.fullmatch(rf"{re.escape(tree)}\.\d+of\d+\.npz", f.name)]
    if not files:
        raise SystemExit(f"no qroute shards for {tree}: run route_page_questions.py first")
    ns = {int(re.search(r"of(\d+)", f.name).group(1)) for f in files}
    if len(ns) != 1 or len(files) != next(iter(ns)):
        raise SystemExit(f"{tree}: shards {[f.name for f in files]} are not one complete set")
    parts = [np.load(f) for f in files]
    cat = {k: np.concatenate([x[k] for x in parts]) for k in ("page_idx", "qno", "top_idx", "top_p", "mass")}
    cat["seconds"] = sum(json.loads(str(x["meta"]))["seconds"] for x in parts)
    return cat


def positions(per_question, leaf_tree):
    scores = np.array([q["scores"] for q in per_question])
    golds = gold_categories(leaf_tree, per_question)
    return dict(zip((q["id"] for q in per_question), gold_positions(scores, golds, leaf_tree)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--trees", nargs="+", required=True)
    ap.add_argument("--rules", nargs="*", default=["top1", "top1+own", "matched", "top1@1", "matched@1"])
    ap.add_argument("--baseline", nargs="*", default=[])
    ap.add_argument("--out")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run

    rows, info = [], []          # rows: (name, tree label, rule, leaf tree, {id: position}, shape dict, note)
    for t in args.trees:
        full = json.loads((run / tree_file(t)).read_text())
        lt = leaves(full)
        rf = run / "routing" / f"{t}__flash-choice.json"
        qs = json.loads(rf.read_text())["per_question"]
        check_leaves(lt, load_tree(run, t))
        if len(qs[0]["scores"]) != len(lt["categories"]):
            raise SystemExit(f"{rf.name}: {len(qs[0]['scores'])} scores, {len(lt['categories'])} leaves")
        sh = load_shards(run, t)
        own = source_memberships(lt["categories"])
        total = sum(len(v) for v in own.values())
        nq = int(sh["qno"].max()) + 1
        asked = len(set(sh["page_idx"].tolist()))
        info.append(f"{t}: {len(lt['categories'])} leaves, {len(own)} pages ({asked} with questions), "
                    f"{len(sh['page_idx'])} routed questions (up to {nq} per page) in {sh['seconds'] / 3600:.1f} "
                    f"GPU-hours; top-{sh['top_idx'].shape[1]} leaves hold a median {np.median(sh['mass']):.3f} of "
                    f"each question's probability")
        rows.append((t, t, "as routed", lt, positions(qs, lt), shape(full, lt["categories"]), ""))
        for rule in args.rules:
            base, _, first = rule.partition("@")
            sums, tops = page_scores(sh["page_idx"], sh["top_idx"], sh["top_p"],
                                     int(first) if first else None, sh["qno"])
            placed = assign(sums, tops, own, base, total)
            vl = variant_leaves(lt, placed)
            keep, cross = moves(own, placed, lt["categories"])
            rows.append((f"{t}~q{rule}", t, rule, vl, positions(qs, vl), shape(full, vl["categories"]),
                         f"keep {100 * keep:.0f}%, new branch {100 * cross:.0f}%"))
            if args.save:
                f = run / tree_file(t)
                (f.with_name(f"{f.stem}_q{rule.replace('+', 'plus').replace('@', 'at')}.json")
                 ).write_text(json.dumps({**vl, "stats": {**vl["stats"], "qmember": rule}}))
    for b in args.baseline:
        lt = load_tree(run, b)
        qs = json.loads((run / "routing" / f"{b}__flash-choice.json").read_text())["per_question"]
        rows.append((b, b, "baseline", lt, positions(qs, lt), None, "own routing"))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"# question_membership.py --run {args.run} --trees {' '.join(args.trees)} --rules {' '.join(args.rules)}"
              + (f" --baseline {' '.join(args.baseline)}" if args.baseline else ""))
        print("# variants: same nodes and labels as their tree, leaves re-filled from the routed page questions; dev "
              "scores reused (exact)")
        for x in info:
            print(f"# {x}")
        ids = sorted(set.intersection(*(set(r[4]) for r in rows)))
        head = " ".join(f"{f'{100 * b:g}%':>7}" for b in BUDGETS)
        print(f"\nrecall at an equal share of pages read, {len(ids)} dev questions common to all\n")
        print(f"{'tree':<52} {'mem/pg':>6} {'largest':>7} {'empty':>5} {'core':>5} {head}  note")
        for name, _, _, _, pos, s, note in rows:
            rec = budget_recall([pos[i] for i in ids])
            cols = (f"{s['mem_per_page']:>6.2f} {s['largest']:>7} {s['empty']:>5} "
                    + (f"{100 * s['core']:>4.0f}%" if s["core"] is not None else f"{'':>5}")) if s else " " * 26
            print(f"{name:<52} {cols} " + " ".join(f"{100 * rec[b]:>7.1f}" for b in BUDGETS) + f"  {note}")
        print("\npaired at equal pages read: first only / second only, McNemar p")
        by = {(r[1], r[2]): r for r in rows}
        pairs = [(r[0], by[(r[1], "as routed")][0]) for r in rows if r[2] not in ("as routed", "baseline")]
        for i, a in enumerate(args.trees):                      # the same rule across trees
            for b in args.trees[i + 1:]:
                pairs += [(by[(a, rule)][0], by[(b, rule)][0]) for rule in ["as routed"] + args.rules]
        pairs += [(r[0], b) for r in rows if r[2] != "baseline" for b in args.baseline]
        pos = {r[0]: r[4] for r in rows}
        for a, b in pairs:
            cells = []
            for c in BUDGETS:
                x, y, p = mcnemar([pos[a][q] is not None and pos[a][q] <= c for q in ids],
                                  [pos[b][q] is not None and pos[b][q] <= c for q in ids])
                cells.append(f"{100 * c:g}%: {x}/{y} p={p:.3f}")
            print(f"  {a:<50} vs {b:<50} " + "  ".join(cells))
    text = buf.getvalue()
    print(text, end="")
    out = RESULTS / args.run / f"{args.out or 'qmember_' + args.trees[0]}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
