"""Routing evaluation at the root of a built tree (J5). See src/jev_rag/route.py for the routers and metrics.

  --run NAME             the build ($JEV_DIR/runs/NAME/); results go to its routing/ folder
  --tree jev             jev (tree.json) | embedding (embedding_tree.json) | embedding_hard (embedding_tree_hard.json)
                         | jev_round<n> (tree_round<n>.json: the jev tree after refinement round n; 0 = version 1)
                         | jev_split / embedding_split (PILOT_V3.md: large categories split a level down; routed over
                         the leaves, reusing the root's scores from routing/jev__flash-choice.json)
                         | jev_split2r etc. (split_tree.py --from split2: leaves split again, any depth; routed the
                         same way, level by level)
                         | embedding_flat_<suffix> (baseline_tree.py --match jev_<suffix>: flat k-means with as many
                         categories as that tree has leaves; e5 only, over Flash's 255 options)
                         | embedding_<suffix>_matched (split_tree.py --kmeans --match-leaves: k-means split to as many
                         leaves, routed through two levels like the jev split)
                         | embedding_root<K> (baseline_tree.py --k K: a k-means root of K categories) and
                         embedding_<suffix>_matched_root<K> (split_tree.py --kmeans-root root<K>: that root split to
                         as many leaves; flash reuses embedding_root<K>'s root scores, so route it first)
                         | <tree>_e<n> (relabel_tree.py: the same tree shown by n exemplars per category)
  --router flash         flash (GPU: slurm/route-flash.sub) | e5 (CPU: slurm/route-e5.sub; writes e5-label and
                         e5-centroid)
  --method choice        flash only: choice (the main router: one multiple choice per question) | binary (yes/no
                         per category, the check)
  --root NAME            split trees, flash: the routed unsplit tree whose root scores are reused (default: jev or
                         embedding; a relabelled split tree takes its relabelled root, e.g. --root jev_e15)
  --child-top 10         split trees, flash: ask a split category's children only for questions that rank it
                         in their top N categories of its depth (depth 1: root categories; deeper: by path score)
  --questions N          the first N dev questions whose gold page is in the tree (default: all)
  --split dev            which question split; results of another split go to routing_<split>/ (e.g.
                         tune_confirm, the held-out check), so dev results are never mixed with them
  --table                only print the table of every routing result of the run for --split (light; login node is
                         fine). Every printed table is also written to jev_rag/results/<run>/<routing folder>.txt
                         (in the repo, so it can be committed or copied back)
  --force                overwrite an existing result
  --backend fake / --set pplx.mode=forked   as in build_tree.py

Writes routing/<tree>__<router>.json: settings, summary (recall@k, pages kept@k, median rank), and per question the
gold page's best category rank and every category's score. Then prints the table: both trees side by side per
router, with paired McNemar tests (see comparisons()).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir, load_config, splits_dir  # noqa: E402
from jev_rag.data import read_split  # noqa: E402
from jev_rag.route import (BUDGETS, KS, budget_recall, e5_scores, flash_scores, gold_categories,  # noqa: E402
                           gold_positions, mcnemar, summarize)
from jev_rag.split import child_accuracy, flash_child_scores, leaves, path_scores  # noqa: E402
from build_tree import apply_sets  # noqa: E402

TREES = {"jev": "tree.json", "embedding": "embedding_tree.json", "embedding_hard": "embedding_tree_hard.json"}


def tree_file(name):
    """jev | embedding | embedding_hard, or a suffixed version: jev_<suffix> -> tree_<suffix>.json (jev_round<n>: the
    jev tree after refinement round n, round 0 = no refinement; jev_qwen: relabelled with LM descriptions) and
    embedding_<suffix> -> embedding_tree_<suffix>.json (embedding_qwen)."""
    if name in TREES:
        return TREES[name]
    m = re.fullmatch(r"(jev|embedding)_([A-Za-z0-9_.]+)", name)
    if not m or name == "embedding_hard":
        raise SystemExit(f"--tree {name!r}: use jev, embedding, embedding_hard, jev_<suffix> or embedding_<suffix>")
    return f"tree_{m.group(2)}.json" if m.group(1) == "jev" else f"embedding_tree_{m.group(2)}.json"


def baseline_for(tree):
    """The embedding tree a jev tree is compared with: the one labelled (qwen, e<n>) or split (split) the same way."""
    suffix = tree[4:] if tree.startswith("jev_") else ""
    same = suffix == "qwen" or suffix.startswith("split") or re.fullmatch(r"e\d+", suffix)
    return f"embedding_{suffix}" if same else "embedding"


def relabelled(tree):
    """(base tree, n) for a tree relabelled with n exemplars (relabel_tree.py: <base>_e<n>), else None."""
    m = re.fullmatch(r"(.+)_e(\d+)", tree)
    return (m.group(1), int(m.group(2))) if m else None


def is_split(tree):
    return any(c.get("children") for c in tree["categories"])


def load_tree(run, name):
    """A tree as routing sees it: a split tree (version 3) is read as its leaves."""
    t = json.loads((run / tree_file(name)).read_text())
    return leaves(t) if is_split(t) else t


REFERENCE_SPLIT = "jev_split2r"   # the split other split methods are compared with (PILOT_V3.md)


def comparisons(names):
    """Paired tests in the table, (a, b) over the tree names present: every jev tree vs its matched embedding tree;
    jev_<s> vs embedding_<s>_matched (k-means split to as many leaves) and embedding_flat_<s> (flat k-means with as
    many categories; e5 only, over Flash's option limit); and between jev trees, each split tree vs
    unsplit jev and vs every split tree whose name it extends (jev_split2 vs jev_split; jev_split2r, split again
    from split2, vs jev_split2 and jev_split)."""
    out = []
    for t in sorted(names):
        r = relabelled(t)
        if r:                                       # relabelled: vs the same tree with the build's labels
            out.append((t, r[0]))
            if t.startswith("jev_split"):
                out.append((t, f"embedding_{r[0][4:]}_matched_e{r[1]}"))
                # and the k-means trees of other shapes, relabelled the same way (--kmeans-root, then relabel)
                base = re.escape(r[0][4:])
                out += [(t, u) for u in sorted(names, key=lambda u: (len(u), u))
                        if re.fullmatch(rf"embedding_{base}_matched_root\d+_e{r[1]}", u)]
        if not t.startswith("jev"):
            continue
        suffix = t[4:] if t.startswith("jev_") else None
        cands = [baseline_for(t)] + ([f"embedding_{suffix}_matched", f"embedding_flat_{suffix}"] if suffix else [])
        if suffix:                                  # k-means trees of other shapes, same leaves (--kmeans-root)
            cands += sorted((u for u in names if re.fullmatch(rf"embedding_{re.escape(suffix)}_matched_root\d+", u)),
                            key=lambda u: int(u.rsplit("root", 1)[1]))
        if t.startswith("jev_split"):
            cands += ["jev"] + sorted((u for u in names if u.startswith("jev_split") and u != t and t.startswith(u)),
                                      key=len)
            # every other split method vs the reference split (not its own sources: those pairs exist the other way)
            if not REFERENCE_SPLIT.startswith(t) and not relabelled(t):
                cands.append(REFERENCE_SPLIT)
        out += [(t, b) for b in cands if b and b in names]
    seen = set()
    return [x for x in out if x[1] in names and not (x in seen or seen.add(x))]


def paired_lines(results, pairs, cells_of):
    for (a, b) in pairs:
        for router in sorted({r for (t, r) in results if t == a}):
            if (b, router) not in results:
                continue
            x, y = results[(a, router)], results[(b, router)]
            ids = sorted(x.keys() & y.keys())
            print(f"  {router:<14} {a:<12} vs {b:<20} n={len(ids)}  " + "  ".join(cells_of(x, y, ids)))


RESULTS = Path(os.environ.get("JEV_RESULTS_DIR") or Path(__file__).resolve().parents[1] / "results")


def table(folder):
    """print_table, also written to results/<run>/<folder name>.txt (replaced each time; written atomically, since
    several routing jobs may finish together)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_table(folder)
    text = buf.getvalue()
    print(text, end="")
    out = RESULTS / folder.parent.name / f"{folder.name}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(f"# scripts/route.py --run {folder.parent.name} --table ({time.strftime('%Y-%m-%d %H:%M')})\n"
                   + text)
    tmp.replace(out)
    print(f"\nwrote {out}")


def print_table(folder):
    """Every result in a run's routing folder: recall@k (pages kept@k) per tree and router, and paired tests."""
    res = {}
    for f in sorted(folder.glob("*__*.json")):
        tree, router = f.stem.split("__")
        res[(tree, router)] = json.loads(f.read_text())
    if not res:
        print(f"no routing results in {folder}")
        return
    print(f"\nrecall@k (share of pages kept by the top k categories), {folder.parent.name}, {folder.name}:")
    print(f"{'router':<14} {'tree':<22} {'n':>5} {'cats':>5} " + " ".join(f"{'@' + str(k):>13}" for k in KS)
          + f" {'med rank':>9}")
    for (tree, router), r in sorted(res.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        s = r["summary"]
        cells = " ".join(f"{100 * s[f'recall@{k}']:5.1f} ({100 * s[f'pages_kept@{k}']:4.1f}%)" for k in KS)
        print(f"{router:<14} {tree:<22} {s['questions']:>5} {s['categories']:>5} {cells} {s['median_rank']:>9.1f}")
    pairs = comparisons({t for t, _ in res})
    print("\npaired (same questions, same router): first tree only / second tree only, McNemar p")
    ranks = {key: {q["id"]: q["rank"] for q in r["per_question"]} for key, r in res.items()}

    def at_k(a, b, ids):
        for k in KS:
            x, y, p = mcnemar([a[i] is not None and a[i] <= k for i in ids], [b[i] is not None and b[i] <= k for i in ids])
            yield f"@{k}: {x}/{y} p={p:.3f}"
    paired_lines(ranks, pairs, at_k)

    # Equal pages read: trees with uneven category sizes compared at the same cost.
    run, pos = folder.parent, {}
    trees = {}
    for (tree, router), r in res.items():
        if tree not in trees:
            trees[tree] = load_tree(run, tree)
        qs = r["per_question"]
        pos[(tree, router)] = dict(zip((q["id"] for q in qs), gold_positions(
            np.array([q["scores"] for q in qs]), [q["gold_categories"] for q in qs], trees[tree])))
    print("\nrecall at an equal share of pages read (categories read in score order; the gold page's category counts "
          "half its new pages):")
    print(f"{'router':<14} {'tree':<22} " + " ".join(f"{f'{100 * b:g}% pages':>11}" for b in BUDGETS)
          + f" {'median gold position':>21}")
    for (tree, router), p in sorted(pos.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rec = budget_recall(list(p.values()))
        med = np.median([x if x is not None else 1.0 for x in p.values()])
        print(f"{router:<14} {tree:<22} " + " ".join(f"{100 * rec[b]:>11.1f}" for b in BUDGETS)
              + f" {100 * med:>20.2f}%")
    print("\npaired at equal pages read: first tree only / second tree only, McNemar p")

    def at_budget(a, b, ids):
        for c in BUDGETS:
            x, y, p = mcnemar([a[i] is not None and a[i] <= c for i in ids], [b[i] is not None and b[i] <= c for i in ids])
            yield f"{100 * c:g}%: {x}/{y} p={p:.3f}"
    paired_lines(pos, pairs, at_budget)


def write(path, tree_name, router, settings, scores, golds, questions, tree, extra=None):
    summary, r = summarize(scores, golds, tree)
    out = {"tree": tree_name, "router": router, "settings": settings, "summary": summary, **(extra or {}),
           "per_question": [{"id": q["id"], "page_idx": q["page_idx"], "gold_categories": g, "rank": x,
                             "scores": [round(float(v), 5) for v in row]}
                            for q, g, x, row in zip(questions, golds, r, scores)]}
    path.write_text(json.dumps(out))
    print(f"{router} on {tree_name}: " + ", ".join(f"recall@{k} {100 * summary[f'recall@{k}']:.1f}" for k in KS)
          + f"; wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tree", default="jev")
    ap.add_argument("--router", choices=("flash", "e5"), default="flash")
    ap.add_argument("--method", choices=("binary", "choice"), default="choice")
    ap.add_argument("--questions", type=int)
    ap.add_argument("--child-top", type=int, default=10)
    ap.add_argument("--root")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--backend")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()

    run = data_dir() / "runs" / args.run
    folder = run / ("routing" if args.split == "dev" else f"routing_{args.split}")
    if args.table:
        return table(folder)
    folder.mkdir(exist_ok=True)
    names = [f"flash-{args.method}"] if args.router == "flash" else ["e5-label", "e5-centroid"]
    paths = [folder / f"{args.tree}__{n}.json" for n in names]
    if not args.force and all(p.exists() for p in paths):
        raise SystemExit(f"{paths[0]} exists; use --force to redo it")

    cfg = apply_sets(load_config(), args.sets)
    full = json.loads((run / tree_file(args.tree)).read_text())
    two_level = is_split(full)
    tree = leaves(full) if two_level else full          # routing, recall and pages read are over the leaves
    in_tree = {int(p) for c in tree["categories"] for p in c["members"]}
    split = read_split(splits_dir() / f"nq_{args.split}.jsonl")
    questions = [q for q in split if int(q["page_idx"]) in in_tree][:args.questions]
    golds = gold_categories(tree, questions)
    print(f"{args.tree} tree of {args.run}: {len(tree['categories'])} {'leaves' if two_level else 'categories'} over "
          f"{len(in_tree)} pages; "
          f"{len(questions)} {args.split} questions (of {len(split)}; gold page in the tree)", flush=True)
    settings = {"run": args.run, "split": args.split, "questions": len(questions)}

    if args.router == "flash":
        from decision_rag.deciders import load_decider
        t0 = time.time()
        decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
        print(f"loaded decider in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)
        t1 = time.time()
        extra = {}
        if two_level:
            if args.method != "choice":
                raise SystemExit("split trees are routed with --method choice")
            # jev_split2 -> jev; a k-means split of another root (--kmeans-root) names its root in stats
            root = args.root or full["stats"].get("split", {}).get("root_tree") or args.tree.split('_')[0]
            root_file = folder / f"{root}__{names[0]}.json"
            if not root_file.exists():
                raise SystemExit(f"{root_file} missing: route the unsplit tree first (its root scores are reused)")
            by_id = {q["id"]: q["scores"] for q in json.loads(root_file.read_text())["per_question"]}
            missing = [q["id"] for q in questions if q["id"] not in by_id]
            if missing:
                raise SystemExit(f"{len(missing)} questions have no root scores in {root_file}")
            root_scores = np.array([by_id[q["id"]] for q in questions])
            child = flash_child_scores(decider, full, questions, root_scores, cfg["build"], args.child_top)
            scores = path_scores(full, root_scores, child)
            extra = {"child_top": args.child_top, "root_scores": root_file.name,
                     "child_accuracy": child_accuracy(full, questions, child),
                     "child_questions": sum(len(v) for v in child.values())}
            print(f"child level: {extra['child_questions']} questions over {len(child)} split categories; top child "
                  f"right given the right parent {extra['child_accuracy']}", flush=True)
            cost = {"wall_seconds": round(time.time() - t1, 1)}
        else:
            scores, usage = flash_scores(decider, tree, questions, cfg["build"], args.method)
            cost = {"tokens": usage.tokens, "model_seconds": round(usage.seconds, 1),
                    "wall_seconds": round(time.time() - t1, 1)}
        write(paths[0], args.tree, names[0], {**settings, "method": args.method, "decider": decider.describe(),
              "question": cfg["build"]["questions"]["route" if args.method == "binary" else "route_choice"]},
              scores, golds, questions, tree, {"cost": cost, **extra})
    else:
        from decision_rag.config import load_config as drag_config, nq_dir
        from decision_rag.hierarchy import embed
        d = drag_config()
        e = d["hierarchy"]["embed"]
        q = embed([d["check"]["query_prefix"] + x["text"] for x in questions], e["model"], e["batch_size"],
                  e["max_length"])
        labels = embed([e["prefix"] + c["label"] for c in tree["categories"]], e["model"], e["batch_size"],
                       e["max_length"])
        page_x = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
        st = {**settings, "model": e["model"]}
        write(paths[0], args.tree, names[0], st, e5_scores(q, tree, label_x=labels), golds, questions, tree)
        write(paths[1], args.tree, names[1], st, e5_scores(q, tree, page_x=page_x), golds, questions, tree)
    table(folder)


if __name__ == "__main__":
    main()
