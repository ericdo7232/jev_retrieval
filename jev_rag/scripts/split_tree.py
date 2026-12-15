"""Version 3 (PILOT_V3.md): split a built tree's large categories a level down (or several: --from, --max-depth).

  --run NAME        the build ($JEV_DIR/runs/NAME/)
  --max-leaf N      split leaves with more than N pages (default: 2 x the jev root's mean category size; with
                    --from, that tree's max_leaf)
  --max-leaf-from RUN:NAME   use the max_leaf of another run's split (runs/RUN/tree_NAME.json), read when the job
                    starts: two roots split with the same cap (e.g. pilot30k-pp copying pilot30k's split2r)
  --pages-per-pivot 50   child r = members / this (4..200; with --from, that tree's setting)
  --floor-ratio 0.25     child merge floor = r * this (at least 2; with --from, that tree's setting)
  --children N      jev only (PILOT_V3.md, "Fixed fan-out"): every split gets r = 2N pivots and merge floor N, whatever
                    the category's size, so fan-out stays ~N and large categories get more levels instead of more
                    children. Replaces --pages-per-pivot / --floor-ratio (with --from, that tree's setting)
  --from NAME       jev only (J5d, recursive splitting): start from tree_<NAME>.json (e.g. split2) instead of the
                    root, and split its leaves still over max_leaf. Use with --max-depth
  --parent-context  jev only (PILOT_V3.md, "Parent-aware child prompts"): build the children with the parent's label
                    in every header and questions about what is left beyond the shared topic (config parent_context)
  --bar-parent      jev only: a split category's own label pages may not become a child's pivot or label pages
  --proposals NAME  jev only, option B (PILOT_V3.md, "LLM-proposed subcategories"): split the leaves that
                    proposals_<NAME>.json (scripts/propose_topics.py) has subcategories for, starting from those
                    subcategories instead of random pivots; its max_leaf and source tree (--from) must match
  --topics-final    with --proposals (PILOT_V3.md, "Qwen labels, two channels"): the proposed subcategories are the
                    children and each page's first choice is final (no merge / re-choice); children keep the
                    subcategory text as qwen_label (for the next propose round) and are labelled for routing by
                    exemplar pages from Flash's represent step over their own pages. A split failing
                    build.topic_guard is left a leaf. Parents get the qwen_label their proposals were made from
  --topics-other    with --topics-final (PILOT_V3.md, "Other"): pages whose top choice is "None" form one more child,
                    Other, instead of going to their best subcategory
  --cores NAME ...  only print, for existing jev split trees (tree_<NAME>.json), how much of each split category its
                    largest child keeps and whether that child kept the parent's pivot; light, no GPU
  --max-depth N     levels the tree may reach (default 2, the root's categories split once as in split and split2;
                    6 with --from, i.e. until no leaf is over max_leaf in practice). Deeper:
                    new children over max_leaf are split again, unless a split did not shrink them (kept > 90% of
                    the parent); leftovers are listed in stats.split.not_split
  --name split      output name: tree_<name>.json (routed as --tree jev_<name>); split2 etc. for a second setting
  --kmeans          split the k-means tree (embedding_tree.json) instead, on CPU, to the jev split's mean leaf size
                    (needs tree_<name>.json first). Writes embedding_tree_<name>.json (--tree embedding_<name>)
  --match-leaves    with --kmeans: split the k-means tree to as many leaves as tree_<name>.json has (every category
                    split to the same leaf size, wherever that gives 2+ children; children's overlap set so the mean
                    leaf size matches too), routed through two levels like the
                    jev split. Writes embedding_tree_<name>_matched.json (--tree embedding_<name>_matched)
  --kmeans-root ROOT  with --kmeans --match-leaves: start from embedding_tree_<ROOT>.json (baseline_tree.py --k K
                    makes root<K>) instead of the k-means tree with the jev root's count: k-means trees of other
                    shapes with the same leaves (root25: ~25 x 24, root100: ~100 x 6 at 610 leaves). Writes
                    embedding_tree_<name>_matched_<ROOT>.json (--tree embedding_<name>_matched_<ROOT>); routing
                    reuses that root's scores (route embedding_<ROOT> first)
  --backend / --set as in build_tree.py (jev only)

jev (GPU, slurm/split-flash.sub): every large category is rebuilt by split_node on its members with the current
config (common prompt, final cleanup), r = members / 50 (4..200) and the merge floor r / 4. Writes tree_split.json
and calls_<name>.jsonl. Routing: scripts/route.py --tree jev_<name> / embedding_<name>.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.build import Page  # noqa: E402
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, core_stats, default_max_leaf, split_jev, split_kmeans  # noqa: E402
from build_tree import apply_sets  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402


def load_page_table(ids):
    rows = load_pages().set_index("page_idx").loc[sorted(ids)]
    return {int(i): Page(int(i), r.title, r.first_sentence or "") for i, r in rows.iterrows()}


def central_pages(x, own, e):
    """The e pages of own closest (cosine) to their e5 centroid, best first: the k-means baseline's exemplars."""
    ids = sorted(int(p) for p in own)
    v = np.asarray(x[ids], dtype=np.float32)
    cent = v.mean(axis=0)
    sims = v @ (cent / max(float(np.linalg.norm(cent)), 1e-12))
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-sims[i], ids[i]))[:e]]


def report(tree, name):
    s = tree["stats"]["split"]
    print(f"\n{name}: split {s['split']} categories (> {s['max_leaf'] or 'matched'} pages) -> {s['leaves']} leaves, "
          f"depth {s.get('depth', 2)}, sizes {s['leaf_size_min']}/{s['leaf_size_median']}/{s['leaf_size_max']} "
          f"(mean {s['leaf_size_mean']:.1f})")


def print_cores(tree, name):
    s = core_stats(tree)
    if not s["splits"]:
        print(f"{name}: no split categories")
        return
    print(f"{name}: {s['splits']} splits, {s['children_mean']:.1f} children each; largest child keeps "
          f"{100 * s['largest_share_mean']:.0f}% of its parent on average (median "
          f"{100 * s['largest_share_median']:.0f}%), over half in {s['over_half']}; largest child keeps the parent's "
          f"pivot in {s['keeps_parent_pivot']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-leaf", type=int)
    ap.add_argument("--max-leaf-from")
    ap.add_argument("--kmeans", action="store_true")
    ap.add_argument("--match-leaves", action="store_true")
    ap.add_argument("--kmeans-root")
    ap.add_argument("--name", default="split")
    ap.add_argument("--pages-per-pivot", type=float)
    ap.add_argument("--floor-ratio", type=float)
    ap.add_argument("--children", type=int)
    ap.add_argument("--from", dest="source")
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--parent-context", action="store_true")
    ap.add_argument("--bar-parent", action="store_true")
    ap.add_argument("--proposals")
    ap.add_argument("--topics-final", action="store_true")
    ap.add_argument("--topics-other", action="store_true")
    ap.add_argument("--cores", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()

    run = data_dir() / "runs" / args.run
    if args.cores:
        for n in args.cores:
            print_cores(json.loads((run / f"tree_{n}.json").read_text()), n)
        return
    jev = json.loads((run / "tree.json").read_text())
    if not args.name.startswith("split"):
        raise SystemExit("--name must start with 'split' (split, split2, ...)")
    if args.match_leaves and not args.kmeans:
        raise SystemExit("--match-leaves goes with --kmeans")
    if args.kmeans_root and not (args.kmeans and args.match_leaves):
        raise SystemExit("--kmeans-root goes with --kmeans --match-leaves")
    if args.kmeans_root and not args.kmeans_root.startswith("root"):
        raise SystemExit("--kmeans-root takes a root made by baseline_tree.py --k K, e.g. root25")
    if args.kmeans and (args.parent_context or args.bar_parent or args.proposals):
        raise SystemExit("--parent-context and --bar-parent are for the jev split")
    if args.source and args.kmeans:
        raise SystemExit("--from is for the jev split; for k-means use --kmeans --match-leaves --name <new name>")
    if args.topics_final and not args.proposals:
        raise SystemExit("--topics-final goes with --proposals")
    if args.topics_other and not args.topics_final:
        raise SystemExit("--topics-other goes with --topics-final")
    if args.source == args.name:
        raise SystemExit("--from and --name must differ (the source tree is kept)")
    if args.children is not None:
        if args.kmeans or args.proposals:
            raise SystemExit("--children is for the jev pivot split (k-means matches leaves; proposals set the fan-out)")
        if args.pages_per_pivot or args.floor_ratio:
            raise SystemExit("--children replaces --pages-per-pivot and --floor-ratio: give one or the other")
        if args.children < 2:
            raise SystemExit("--children must be at least 2")
    shape = f"_{args.kmeans_root}" if args.kmeans_root else ""
    out = run / (f"embedding_tree_{args.name}{'_matched' if args.match_leaves else ''}{shape}.json" if args.kmeans
                 else f"tree_{args.name}.json")
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to redo the split")
    cfg = apply_sets(load_config(), args.sets)

    if args.kmeans:
        js = json.loads((run / f"tree_{args.name}.json").read_text())["stats"]["split"]
        max_leaf = args.max_leaf or js["max_leaf"]
        tree = json.loads((run / f"embedding_tree{shape}.json").read_text())
        built = json.loads((run / "run.json").read_text())["build"]   # the root's label settings
        from decision_rag.config import nq_dir
        x_all = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
        ids = {int(p) for c in tree["categories"] for p in c["members"]}
        pages = load_page_table(ids)
        out_tree = split_kmeans(tree, lambda p: np.asarray(x_all[p]), pages, built, max_leaf,
                                js["leaf_size_mean"], seed=args.seed,
                                leaves_target=js["leaves"] if args.match_leaves else None,
                                memberships_target=js["leaves"] * js["leaf_size_mean"] if args.match_leaves else None)
        if args.kmeans_root:          # routing reuses this root's scores (route.py reads root_tree)
            out_tree["stats"]["split"]["root_tree"] = f"embedding_{args.kmeans_root}"
        report({"stats": {"split": js}}, "jev split")
        report(out_tree, "k-means split")
        split_kids = [len(c["children"]["categories"]) for c in out_tree["categories"] if c.get("children")]
        print(f"k-means root {len(tree['categories'])} categories, {len(split_kids)} split, "
              f"{sum(split_kids) / max(1, len(split_kids)):.1f} children each")
        out.write_text(json.dumps(out_tree, indent=1))
        print(f"wrote {out}")
        return

    src = {}
    if args.source:                   # split again from an existing split, with its settings unless given
        jev = json.loads((run / f"tree_{args.source}.json").read_text())
        src = jev["stats"]["split"]
    if args.max_leaf_from:
        other, name = args.max_leaf_from.split(":")
        args.max_leaf = json.loads((data_dir() / "runs" / other / f"tree_{name}.json").read_text()
                                   )["stats"]["split"]["max_leaf"]
        print(f"max_leaf {args.max_leaf} from {args.max_leaf_from}", flush=True)
    proposals = None
    if args.proposals:
        pr = json.loads((run / f"proposals_{args.proposals}.json").read_text())
        if pr.get("from") != args.source:
            raise SystemExit(f"proposals_{args.proposals}.json was made from {pr.get('from') or 'the root'}, not "
                             f"{args.source or 'the root'}: use the same --from")
        if args.max_leaf and args.max_leaf != pr["max_leaf"]:
            raise SystemExit(f"--max-leaf {args.max_leaf} differs from the proposals' {pr['max_leaf']}")
        args.max_leaf = pr["max_leaf"]
        proposals = {tuple(r["path"]): r["topics"] for r in pr["categories"] if len(r["topics"]) >= 2}
        if args.topics_final and not pr.get("qwen_labels"):
            print("note: these proposals were not made with --qwen-labels", flush=True)
        cats = categories_at(jev)
        for r in pr["categories"]:            # the label the proposals were made from, kept for the next round
            if r.get("qwen_label") and tuple(r["path"]) in cats:
                cats[tuple(r["path"])]["qwen_label"] = r["qwen_label"]
        print(f"proposals_{args.proposals}.json: subcategories for {len(proposals)} of {len(pr['categories'])} "
              f"leaves", flush=True)
        if pr["categories"] and not proposals:
            raise SystemExit(f"proposals_{args.proposals}.json has no category with 2+ subcategories: check its raw "
                             f"outputs (propose_topics.py --reparse after a parser fix)")
    max_leaf = args.max_leaf or src.get("max_leaf") or default_max_leaf(jev)
    ppp = args.pages_per_pivot or src.get("pages_per_pivot") or 50
    floor = args.floor_ratio or src.get("floor_ratio") or 0.25
    children = args.children or (None if (args.pages_per_pivot or args.floor_ratio) else src.get("children"))
    depth = args.max_depth or (6 if args.source or proposals is not None else 2)
    from decision_rag.deciders import load_decider
    t0 = time.time()
    decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
    print(f"loaded decider in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)
    ids = {int(p) for c in jev["categories"] for p in c["members"]}
    pages = load_page_table(ids)
    t1 = time.time()
    rule = (f"fixed fan-out: child r = {2 * children}, merge floor = {children}" if children
            else f"child r = members / {ppp:g}, merge floor = r * {floor:g}")
    print(f"{'from tree_' + args.source + '.json; ' if args.source else ''}max_leaf {max_leaf}, max depth "
          f"{depth}; {rule}"
          f"{'; parent-aware prompts' if args.parent_context else ''}"
          f"{'; parent label pages barred' if args.bar_parent else ''}", flush=True)
    tree, log = split_jev(jev, decider, cfg["build"], pages, max_leaf, say=lambda s: print(s, flush=True),
                          pages_per_pivot=ppp, floor_ratio=floor, max_depth=depth,
                          parent_context=args.parent_context, bar_parent=args.bar_parent, proposals=proposals,
                          topics_final=args.topics_final, topics_other=args.topics_other, children=children)
    seconds = time.time() - t1
    if args.source:
        tree["stats"]["split"]["from"] = {"tree": f"tree_{args.source}.json", "leaves": src["leaves"],
                                          "depth": src.get("depth", 2)}
    tree["stats"]["split"]["cost"] = {"questions": log.questions if log else 0,
                                      "tokens": log.tokens if log else 0, "wall_seconds": round(seconds, 1)}
    out.write_text(json.dumps(tree, indent=1))
    if log:
        with open(run / f"calls_{args.name}.jsonl", "w") as f:
            for r in log.rows:
                f.write(json.dumps(r) + "\n")
    report(tree, "jev split")
    print_cores(tree, args.name)
    print(f"done in {seconds / 60:.1f} min; wrote {out}")


if __name__ == "__main__":
    main()
