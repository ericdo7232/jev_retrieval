"""Version 3 (PILOT_V3.md): split a built tree's large root categories one level down.

  --run NAME        the build ($JEV_DIR/runs/NAME/)
  --max-leaf N      split root categories with more than N pages (default: 2 x the jev root's mean category size)
  --pages-per-pivot 50   child r = members / this (4..200)
  --floor-ratio 0.25     child merge floor = r * this (at least 2)
  --name split      output name: tree_<name>.json (routed as --tree jev_<name>); split2 etc. for a second setting
  --kmeans          split the k-means tree (embedding_tree.json) instead, on CPU, to the jev split's mean leaf size
                    (needs tree_<name>.json first). Writes embedding_tree_<name>.json (--tree embedding_<name>)
  --match-leaves    with --kmeans: split the k-means tree to as many leaves as tree_<name>.json has (every category
                    split to the same leaf size, wherever that gives 2+ children; children's overlap set so the mean
                    leaf size matches too), routed through two levels like the
                    jev split. Writes embedding_tree_<name>_matched.json (--tree embedding_<name>_matched)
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
from jev_rag.split import default_max_leaf, split_jev, split_kmeans  # noqa: E402
from build_tree import apply_sets  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402


def load_page_table(ids):
    rows = load_pages().set_index("page_idx").loc[sorted(ids)]
    return {int(i): Page(int(i), r.title, r.first_sentence or "") for i, r in rows.iterrows()}


def report(tree, name):
    s = tree["stats"]["split"]
    print(f"\n{name}: split {s['split']} categories (> {s['max_leaf'] or 'matched'} pages) -> {s['leaves']} leaves, sizes "
          f"{s['leaf_size_min']}/{s['leaf_size_median']}/{s['leaf_size_max']} (mean {s['leaf_size_mean']:.1f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-leaf", type=int)
    ap.add_argument("--kmeans", action="store_true")
    ap.add_argument("--match-leaves", action="store_true")
    ap.add_argument("--name", default="split")
    ap.add_argument("--pages-per-pivot", type=float, default=50)
    ap.add_argument("--floor-ratio", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()

    run = data_dir() / "runs" / args.run
    jev = json.loads((run / "tree.json").read_text())
    if not args.name.startswith("split"):
        raise SystemExit("--name must start with 'split' (split, split2, ...)")
    if args.match_leaves and not args.kmeans:
        raise SystemExit("--match-leaves goes with --kmeans")
    out = run / (f"embedding_tree_{args.name}{'_matched' if args.match_leaves else ''}.json" if args.kmeans
                 else f"tree_{args.name}.json")
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to redo the split")
    cfg = apply_sets(load_config(), args.sets)

    if args.kmeans:
        js = json.loads((run / f"tree_{args.name}.json").read_text())["stats"]["split"]
        max_leaf = args.max_leaf or js["max_leaf"]
        tree = json.loads((run / "embedding_tree.json").read_text())
        built = json.loads((run / "run.json").read_text())["build"]   # the root's label settings
        from decision_rag.config import nq_dir
        x_all = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
        ids = {int(p) for c in tree["categories"] for p in c["members"]}
        pages = load_page_table(ids)
        out_tree = split_kmeans(tree, lambda p: np.asarray(x_all[p]), pages, built, max_leaf,
                                js["leaf_size_mean"], seed=args.seed,
                                leaves_target=js["leaves"] if args.match_leaves else None,
                                memberships_target=js["leaves"] * js["leaf_size_mean"] if args.match_leaves else None)
        report({"stats": {"split": js}}, "jev split")
        report(out_tree, "k-means split")
        out.write_text(json.dumps(out_tree, indent=1))
        print(f"wrote {out}")
        return

    max_leaf = args.max_leaf or default_max_leaf(jev)
    from decision_rag.deciders import load_decider
    t0 = time.time()
    decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
    print(f"loaded decider in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)
    ids = {int(p) for c in jev["categories"] for p in c["members"]}
    pages = load_page_table(ids)
    t1 = time.time()
    print(f"child r = members / {args.pages_per_pivot:g}, merge floor = r * {args.floor_ratio:g}", flush=True)
    tree, log = split_jev(jev, decider, cfg["build"], pages, max_leaf, say=lambda s: print(s, flush=True),
                          pages_per_pivot=args.pages_per_pivot, floor_ratio=args.floor_ratio)
    seconds = time.time() - t1
    tree["stats"]["split"]["cost"] = {"questions": log.questions if log else 0,
                                      "tokens": log.tokens if log else 0, "wall_seconds": round(seconds, 1)}
    out.write_text(json.dumps(tree, indent=1))
    if log:
        with open(run / f"calls_{args.name}.jsonl", "w") as f:
            for r in log.rows:
                f.write(json.dumps(r) + "\n")
    report(tree, "jev split")
    print(f"done in {seconds / 60:.1f} min; wrote {out}")


if __name__ == "__main__":
    main()
