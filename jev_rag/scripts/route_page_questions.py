"""J5i, step 2 (PILOT_V3.md, "Membership by routed questions"): route the Qwen-written page questions through a split
tree with Flash, exactly as its dev questions were routed (the same root labels, child_top and route_choice question,
read from routing/<tree>__flash-choice.json). GPU (slurm/route-pq.sub); shard by page across jobs.

  --run NAME        the build ($JEV_DIR/runs/NAME/), with page_questions.jsonl (write_questions.py)
  --tree NAME       a split tree as route.py names it (jev_splitf6_e15, embedding_splitf6_matched_root100_e15, ...),
                    already routed with Flash on dev
  --shard I/N       pages I, I + N, I + 2N, ... (0-based; default 0/1)
  --top 30          leaves kept per question (best first, with their path probabilities)
  --questions FILE  default page_questions.jsonl
  --force           overwrite an existing shard
  --backend fake / --set ...   as in route.py

Writes $JEV_DIR/runs/NAME/qroute/<tree>.<I>of<N>.npz: page_idx, qno (question number within its page), top_idx,
top_p, mass. Then scripts/question_membership.py (CPU) once every shard is there.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.questions import route_questions  # noqa: E402
from build_tree import apply_sets  # noqa: E402
from route import is_split, tree_file  # noqa: E402


def load_questions(path, shard, n):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    pages = sorted(r["page_idx"] for r in rows)[shard::n]
    keep = set(pages)
    out = []
    for r in sorted(rows, key=lambda r: r["page_idx"]):
        if r["page_idx"] in keep:
            out += [{"id": f"{r['page_idx']}-{j}", "text": t, "page_idx": r["page_idx"], "qno": j}
                    for j, t in enumerate(r["questions"])]
    return out, len(pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tree", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--questions", default="page_questions.jsonl")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--backend")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()
    m = re.fullmatch(r"(\d+)/(\d+)", args.shard)
    if not m or int(m.group(1)) >= int(m.group(2)):
        raise SystemExit("--shard I/N with 0 <= I < N")
    shard, n = int(m.group(1)), int(m.group(2))
    run = data_dir() / "runs" / args.run
    out = run / "qroute" / f"{args.tree}.{shard}of{n}.npz"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; use --force to redo it")

    dev = run / "routing" / f"{args.tree}__flash-choice.json"
    if not dev.exists():
        raise SystemExit(f"{dev} missing: route {args.tree} on dev first (its settings are reused)")
    dj = json.loads(dev.read_text())
    child_top, root_file = dj["child_top"], dj["root_scores"]        # e.g. jev_e15__flash-choice.json
    root_name = root_file.split("__")[0]
    full = json.loads((run / tree_file(args.tree)).read_text())
    if not is_split(full):
        raise SystemExit(f"{args.tree} is not a split tree")
    root_tree = json.loads((run / tree_file(root_name)).read_text())
    root_labels = [c["label"] for c in root_tree["categories"]]
    same = sum(a == c["label"] for a, c in zip(root_labels, full["categories"]))
    print(f"{args.tree}: dev routing used child_top {child_top} and the root labels of {root_name} "
          f"({same}/{len(root_labels)} identical to the tree's own)", flush=True)

    cfg = apply_sets(load_config(), args.sets)
    if dj["settings"].get("question") != cfg["build"]["questions"]["route_choice"]:
        raise SystemExit("config.yaml's route_choice question differs from the one the dev routing used")
    questions, n_pages = load_questions(run / args.questions, shard, n)
    print(f"shard {shard}/{n}: {n_pages} pages, {len(questions)} questions", flush=True)

    from decision_rag.deciders import load_decider
    t0 = time.time()
    decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
    print(f"loaded decider in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)
    t1 = time.time()
    idx, p, mass = route_questions(decider, full, questions, cfg["build"], child_top, args.top, root_labels,
                                   say=lambda s: print(s, flush=True))
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, page_idx=np.array([q["page_idx"] for q in questions], dtype=np.int64),
             qno=np.array([q["qno"] for q in questions], dtype=np.int16), top_idx=idx, top_p=p, mass=mass,
             meta=np.array(json.dumps({"tree": args.tree, "shard": shard, "n": n, "child_top": child_top,
                                       "root": root_name, "decider": decider.describe(),
                                       "seconds": round(time.time() - t1, 1)})))
    tmp.replace(out)
    print(f"routed {len(questions)} questions in {time.time() - t1:.0f} s; top-{args.top} mass median "
          f"{np.median(mass):.3f}; wrote {out}")


if __name__ == "__main__":
    main()
