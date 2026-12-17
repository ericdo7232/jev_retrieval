"""Flash recall of the final-membership variants without routing them (PILOT_V3.md, "Final membership fixes with
Flash"). CPU, seconds.

resplit_sim.py's variants (single / merged / hub / sample) keep the source split tree's nodes, labels and root and
change only which leaves hold which pages. Flash's score for a leaf depends on the question and the labels on its
path, never on its members, so the source tree's Flash routing already holds every variant's scores. Per variant this
recomputes the gold leaves from the variant's memberships and the gold position at equal pages read (route.py's
gold_positions), with the source's scores.

  --run NAME          the run ($JEV_DIR/runs/NAME/)
  --source NAME       the jev split the variants were made from (tree_NAME.json; e.g. splitf6)
  --variants ...      variant suffixes (default: every tree_<source>_{single,merged,hub,sample<seed>}.json present)
  --scores TREE       the routing result whose leaf scores are reused (default jev_<source>; jev_<source>_e15 for the
                      relabelled tree: same leaves and members as the source, other labels; the variants then carry
                      those labels too)
  --router NAME       default flash-choice (routing/<scores>__<router>.json)
  --baseline TREE ... trees in the same run to compare with (their own routing results), e.g.
                      embedding_splitf6_matched embedding_splitf6_matched_root100
  --out NAME          output name (default rescore_<source>[_<scores suffix>]): writes results/RUN/<out>.txt

Leaves are matched to the source's by label within each parent (resplit_sim drops children left empty, which shifts
indices); a dropped leaf held no pages, so leaving its column out changes no position. The one approximation: Flash's
real distribution at that node would renormalize over the remaining options; the number of dropped leaves is printed.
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
from jev_rag.route import BUDGETS, budget_recall, gold_categories, gold_positions, mcnemar  # noqa: E402
from jev_rag.split import categories_at, has_children, kids_of, leaves  # noqa: E402
from route import RESULTS, load_tree  # noqa: E402  (scripts/route.py)

VARIANT = re.compile(r"(single|merged|hub|sample\d+)")


def leaf_map(source, variant):
    """For each leaf of variant (leaves() order), the index of the same leaf among the source's leaves. Children are
    matched by label, in order, within each parent (a variant's children are the source's minus the empty ones).
    Raises ValueError when the variant is not the source's structure."""
    src_index = {tuple(c["path"]): i for i, c in enumerate(leaves(source)["categories"])}
    vpath_to_spath = {}

    def walk(scats, vcats, spath, vpath):
        if len(vcats) > len(scats):
            raise ValueError(f"{list(vpath) or 'root'}: {len(vcats)} children, the source has {len(scats)}")
        j = 0
        for vi, vc in enumerate(vcats):
            while j < len(scats) and scats[j]["label"] != vc["label"]:
                j += 1
            if j == len(scats):
                raise ValueError(f"{list(vpath + (vi,))}: label not among the source's children at {list(spath)}")
            s, v = spath + (j,), vpath + (vi,)
            vpath_to_spath[v] = s
            if has_children(vc):
                if not has_children(scats[j]):
                    raise ValueError(f"{list(v)} has children, the source's {list(s)} is a leaf")
                walk(kids_of(scats[j]), kids_of(vc), s, v)
            elif has_children(scats[j]):
                raise ValueError(f"{list(v)} is a leaf, the source's {list(s)} has children")
            j += 1

    if len(variant["categories"]) != len(source["categories"]):
        raise ValueError("the root differs from the source's")
    walk(source["categories"], variant["categories"], (), ())
    return [src_index[vpath_to_spath[tuple(c["path"])]] for c in leaves(variant)["categories"]]


def check_scores_tree(src_leaves, scored):
    """The scored tree must be the source's leaves (same paths and members; labels may differ: a relabelled copy)."""
    a, b = src_leaves["categories"], scored["categories"]
    if len(a) != len(b):
        raise ValueError(f"the scored tree has {len(b)} leaves, the source {len(a)}")
    for x, y in zip(a, b):
        if x.get("path") != y.get("path") or set(x["members"]) != set(y["members"]):
            raise ValueError(f"leaf {x.get('path')}: the scored tree's leaves are not the source's")


def rescore(per_question, idx, variant_leaves):
    """{question id: gold position} for a variant: the source's scores in the variant's leaf order, gold leaves from the
    variant's members."""
    scores = np.array([q["scores"] for q in per_question])[:, idx]
    golds = gold_categories(variant_leaves, per_question)
    return dict(zip((q["id"] for q in per_question), gold_positions(scores, golds, variant_leaves)))


def membership(t):
    cats = t["categories"]
    pages = {int(p) for c in cats for p in c["members"]}
    return len(cats), sum(len(c["members"]) for c in cats) / max(1, len(pages)), max(len(c["members"]) for c in cats)


def report(rows, base_names):
    """rows: [(name, leaves tree or None, {id: position}, note)]."""
    ids = sorted(set.intersection(*(set(p) for _, _, p, _ in rows)))
    head = " ".join(f"{f'{100 * b:g}%':>8}" for b in BUDGETS)
    print(f"recall at an equal share of pages read, {len(ids)} questions common to all\n")
    print(f"{'tree':<34} {'leaves':>6} {'mem/page':>8} {'largest':>7} {head}  note")
    for name, t, pos, note in rows:
        rec = budget_recall([pos[i] for i in ids])
        shape = "{:>6} {:>8.2f} {:>7}".format(*membership(t)) if t else f"{'':>6} {'':>8} {'':>7}"
        print(f"{name:<34} {shape} " + " ".join(f"{100 * rec[b]:>8.1f}" for b in BUDGETS) + f"  {note}")
    print("\npaired at equal pages read: first only / second only, McNemar p")
    names = [r[0] for r in rows]
    pos = {r[0]: r[2] for r in rows}
    source, variants = names[0], [n for n in names[1:] if n not in base_names]
    pairs = [(v, source) for v in variants] + [(v, b) for v in [source] + variants for b in base_names]
    for a, b in pairs:
        cells = []
        for c in BUDGETS:
            x, y, p = mcnemar([pos[a][q] is not None and pos[a][q] <= c for q in ids],
                              [pos[b][q] is not None and pos[b][q] <= c for q in ids])
            cells.append(f"{100 * c:g}%: {x}/{y} p={p:.3f}")
        print(f"  {a:<30} vs {b:<34} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--scores")
    ap.add_argument("--router", default="flash-choice")
    ap.add_argument("--baseline", nargs="*", default=[])
    ap.add_argument("--out")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    scores_tree = args.scores or f"jev_{args.source}"
    src_file = run / f"tree_{args.source}.json"
    if not src_file.exists():
        raise SystemExit(f"{src_file} missing")
    source = json.loads(src_file.read_text())
    if args.variants is None:
        found = sorted(f.stem[len(f"tree_{args.source}_"):] for f in run.glob(f"tree_{args.source}_*.json"))
        args.variants = [v for v in found if VARIANT.fullmatch(v)]
    if not args.variants:
        raise SystemExit(f"no variants of {args.source} in {run}: run resplit_sim.py --name {args.source} first")
    rf = run / "routing" / f"{scores_tree}__{args.router}.json"
    if not rf.exists():
        raise SystemExit(f"{rf} missing: route {scores_tree} first")
    qs = json.loads(rf.read_text())["per_question"]
    src_leaves = leaves(source)
    scored = load_tree(run, scores_tree)
    check_scores_tree(src_leaves, scored)
    if len(qs[0]["scores"]) != len(src_leaves["categories"]):
        raise SystemExit(f"{rf.name}: {len(qs[0]['scores'])} scores per question, {len(src_leaves['categories'])} leaves")

    rows = [(scores_tree, scored, rescore(qs, list(range(len(src_leaves["categories"]))), scored), "as routed")]
    for v in args.variants:
        vt = json.loads((run / f"tree_{args.source}_{v}.json").read_text())
        idx = leaf_map(source, vt)
        vl = leaves(vt)
        for c, i in zip(vl["categories"], idx):          # the scored tree's labels (e.g. e15), for the record
            c["label"] = scored["categories"][i]["label"]
        dropped = len(src_leaves["categories"]) - len(idx)
        rows.append((f"{scores_tree}~{v}", vl, rescore(qs, idx, vl), f"{dropped} empty leaves dropped" if dropped else ""))
    from compare_runs import positions                    # baselines: their own routing results
    for b in args.baseline:
        rows.append((b, load_tree(run, b), positions(args.run, b, args.router), "own routing"))

    suffix = scores_tree[len(f"jev_{args.source}"):] if scores_tree.startswith(f"jev_{args.source}") else f"_{scores_tree}"
    out = RESULTS / args.run / f"{args.out or f'rescore_{args.source}{suffix}'}.txt"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print(f"# rescore_variants.py --run {args.run} --source {args.source} --scores {scores_tree} "
              f"--router {args.router}" + (f" --baseline {' '.join(args.baseline)}" if args.baseline else ""))
        print(f"# variants reuse {rf.name}'s leaf scores (same nodes and labels); gold leaves from each variant's "
              f"members\n")
        report(rows, args.baseline)
    text = buf.getvalue()
    print(text, end="")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
