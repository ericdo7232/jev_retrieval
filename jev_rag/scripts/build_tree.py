"""Build one level (the root split) of the option A tree. Run with slurm/build-flash.sub.

  --run NAME           outputs go to $JEV_DIR/runs/NAME/: tree.json, calls.jsonl (every question with its
                       probabilities), run.json (settings, stats, cost)
  --random N           N random pages of the 108k-page corpus (fixed seed): a smoke test before the pilot split
  --pages FILE         page_idx per line (the pilot set, once prepared)
  --backend fake       override the decider (fake: keyword overlap, no GPU)
  --set pplx.mode=forked / --set build.r=100 / --set build.merge.tau=0.8   override a setting (repeatable)

Pages come from decision_rag's pages table ($DRAG_DIR/data/nq/pages.parquet: title and first sentence).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.build import Page, build_tree  # noqa: E402
from jev_rag.config import data_dir, load_config  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402
from decision_rag.deciders import load_decider  # noqa: E402


def apply_sets(cfg, sets):
    """--set a.b.c=value: build.* and evaluate.* by path; anything else is a decider setting (pplx.mode=...)."""
    for s in sets:
        path, eq, value = s.partition("=")
        keys = path.split(".")
        if not eq or len(keys) < 2:
            raise SystemExit(f"--set needs key.path=value, got {s!r}")
        node = cfg if keys[0] in cfg and keys[0] != "decider" else cfg["decider"]
        for k in keys[:-1]:
            if k not in node:
                raise SystemExit(f"--set {s!r}: no {k!r} in config.yaml")
            node = node[k]
        if keys[-1] not in node and node is not cfg["decider"].get(keys[0]):
            raise SystemExit(f"--set {s!r}: no {keys[-1]!r} in config.yaml")
        node[keys[-1]] = yaml.safe_load(value)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--random", type=int)
    src.add_argument("--pages")
    ap.add_argument("--backend")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()

    cfg = apply_sets(load_config(), args.sets)
    out = data_dir() / "runs" / args.run
    if (out / "tree.json").exists():
        raise SystemExit(f"{out} already has a tree; use a new --run name")
    out.mkdir(parents=True, exist_ok=True)

    table = load_pages()
    if args.random:
        ids = sorted(random.Random(cfg["build"]["seed"]).sample(table["page_idx"].tolist(), args.random))
    else:
        ids = sorted(int(x) for x in Path(args.pages).read_text().split())
    rows = table.set_index("page_idx").loc[ids]
    pages = {int(i): Page(int(i), r.title, r.first_sentence or "") for i, r in rows.iterrows()}

    t0 = time.time()
    decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
    print(f"loaded decider in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)
    print(f"run {args.run}: {len(pages)} pages, r = {cfg['build']['r']}, merge test {cfg['build']['merge']['test']}, "
          f"tau {cfg['build']['merge']['tau']}", flush=True)

    t1 = time.time()
    root, log = build_tree(decider, cfg["build"], pages)
    seconds = time.time() - t1

    (out / "tree.json").write_text(json.dumps(root, indent=1))
    if len(log.snapshots) > 1:   # refinement ran: every round's root, for routing per round (round 0 = version 1)
        for n, snap in enumerate(log.snapshots):
            (out / f"tree_round{n}.json").write_text(json.dumps(snap))
    with open(out / "calls.jsonl", "w") as f:
        for r in log.rows:
            f.write(json.dumps(r) + "\n")
    s = root["stats"]
    run = {"pages": len(pages), "source": f"random {args.random}" if args.random else args.pages,
           "decider": decider.describe(), "build": cfg["build"], "stats": s,
           "cost": {"questions": log.questions, "tokens": log.tokens, "model_seconds": round(log.seconds, 1),
                    "wall_seconds": round(seconds, 1)}}
    (out / "run.json").write_text(json.dumps(run, indent=1))

    print(f"\ndone in {seconds / 60:.1f} min: {log.questions} questions, {log.tokens / 1e6:.1f}M tokens")
    print(f"clusters after assign {s['clusters_after_assign']}, after merge {s['clusters_after_merge']}, "
          f"categories {s['categories']} (dropped {s['dropped_small']} small)")
    print(f"category sizes min/median/max {s['size_min']}/{s['size_median']}/{s['size_max']}, "
          f"memberships per page {s['memberships_per_page']:.2f}, flagged {s['flagged']}")
    for r in s["merge_rounds"]:
        print(f"  merge round {r['round']}: {r['clusters']} clusters, {r['candidates']} candidate pairs, "
              f"{r['merged']} merged")
    for r in s.get("refine_rounds", []):
        print(f"  refine round {r['round']}: {r['categories']} categories, moved {r['moved']}, "
              f"pivots changed {r['pivots_changed']}, sizes {r['size_min']}/{r['size_median']}/{r['size_max']}, "
              f"10 largest hold {100 * r['top10_share']:.1f}%")
    print("\nsample categories:")
    for c in sorted(root["categories"], key=lambda c: -c["size"])[:10]:
        print(f"  [{c['size']:4d}] {c['label'][:150]}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
