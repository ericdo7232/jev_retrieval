"""Page-level check of the cluster metric (RESULTS.md, "Page-level check"). CPU; reads routing results, no new
routing. Diagnostic only: is recall at equal pages read a reasonable stand-in for retrieving the page?

  --run NAME           the run ($JEV_DIR/runs/NAME/; its routing/ folder)
  --trees ...          tree names (default: every tree with a routing result for the routers)
  --routers ...        default: flash-choice e5-centroid
  --split dev          the question split (routing/ for dev, routing_<split>/ otherwise)

For each routing result and budget B (1 / 2 / 5 / 10% of the tree's pages), per question: read leaves in the
router's score order until B pages are read (the last leaf's pages in random order, seeded, so exactly B pages:
the same cost model as the cluster metric), then rank the pages read by e5 cosine to the question (e5-base-v2, the
pages' "title. first sentence" embeddings). Reports, per budget:

  read    gold page among the pages read (≈ the cluster metric; it counts the gold leaf at half its pages instead)
  hit@1   gold page ranked first among the pages read
  hit@10  gold page in the top 10

Reference rows, no tree: "dense e5" ranks all of the tree's pages (read = gold in the dense top B pages; hit@k
does not depend on B). Writes results/<run>/page_rank[_<split>].txt.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, splits_dir  # noqa: E402
from jev_rag.data import read_split  # noqa: E402
from jev_rag.route import BUDGETS  # noqa: E402
from route import load_tree  # noqa: E402

HITS = (1, 10)


def read_pages(order, members, n_pages, rng):
    """Column indices of the first n_pages pages read: leaves in order, each leaf's new pages in random order (so
    the leaf where the budget ends contributes a random part of it). A prefix of a longer read is a shorter read."""
    seen, out = set(), []
    for j in order:
        new = [p for p in members[j] if p not in seen]
        rng.shuffle(new)
        out += new
        seen.update(new)
        if len(out) >= n_pages:
            break
    return np.array(out[:n_pages], dtype=np.int64)


def gold_rank(sim, cand, gold):
    """1-based rank of column gold among cand by sim (ties count against it); None if not read."""
    if gold is None or not np.any(cand == gold):
        return None
    return 1 + int((sim[cand] > sim[gold]).sum())


def evaluate(scores, members, sims, golds, total, budgets=BUDGETS, seed=0):
    """scores [questions, leaves], members: per leaf a list of page columns, sims [questions, pages], golds: per
    question the gold page's column (None if not in the tree). Returns {budget: {"read", "hit@1", "hit@10"}}."""
    rng = np.random.default_rng(seed)
    out = {b: {"read": 0, **{f"hit@{k}": 0 for k in HITS}} for b in budgets}
    for row, sim, gold in zip(scores, sims, golds):
        order = np.argsort(-np.asarray(row), kind="stable")
        sizes = {b: max(1, round(b * total)) for b in budgets}
        read = read_pages(order, members, max(sizes.values()), rng)
        for b in budgets:
            r = gold_rank(sim, read[:sizes[b]], gold)
            out[b]["read"] += r is not None
            for k in HITS:
                out[b][f"hit@{k}"] += r is not None and r <= k
    n = len(golds)
    return {b: {k: v / n for k, v in d.items()} for b, d in out.items()}


def dense(sims, golds, total, budgets=BUDGETS):
    """No tree: all pages ranked by e5. read@B = gold in the top B pages."""
    ranks = [None if g is None else 1 + int((s > s[g]).sum()) for s, g in zip(sims, golds)]
    n = len(golds)
    out = {}
    for b in budgets:
        nb = max(1, round(b * total))
        out[b] = {"read": sum(r is not None and r <= nb for r in ranks) / n,
                  **{f"hit@{k}": sum(r is not None and r <= k for r in ranks) / n for k in HITS}}
    return out


def table(rows, budgets=BUDGETS):
    head = f"{'router':<14} {'tree':<36} " + " ".join(f"{f'{100 * b:g}%: read / hit@1 / hit@10':>28}" for b in budgets)
    lines = [head]
    for (router, tree), res in rows:
        cells = " ".join(f"{100 * res[b]['read']:>10.1f} / {100 * res[b]['hit@1']:>5.1f} / {100 * res[b]['hit@10']:>5.1f}"
                         for b in budgets)
        lines.append(f"{router:<14} {tree:<36} {cells}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--trees", nargs="*")
    ap.add_argument("--routers", nargs="+", default=["flash-choice", "e5-centroid"])
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    folder = run / ("routing" if args.split == "dev" else f"routing_{args.split}")
    files = sorted(f for f in folder.glob("*__*.json") if f.stem.split("__")[1] in args.routers
                   and (not args.trees or f.stem.split("__")[0] in args.trees))
    if not files:
        raise SystemExit(f"no routing results in {folder} for {args.routers}")
    from decision_rag.config import load_config as drag_config, nq_dir
    from decision_rag.hierarchy import embed
    d = drag_config()
    e = d["hierarchy"]["embed"]
    page_x = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
    split = {q["id"]: q for q in read_split(splits_dir() / f"nq_{args.split}.jsonl")}
    cache, qx_cache = {}, {}
    rows = []
    t0 = time.time()
    for f in files:
        tree_name, router = f.stem.split("__")
        r = json.loads(f.read_text())
        tree = load_tree(run, tree_name)
        ids = sorted({int(p) for c in tree["categories"] for p in c["members"]})
        key = tuple(ids)
        if key not in cache:                      # page columns and e5 vectors, once per page set
            col = {p: i for i, p in enumerate(ids)}
            cache[key] = (col, np.asarray(page_x[ids], dtype=np.float32), {})
        col, x, per_pages = cache[key]
        qs = r["per_question"]
        qids = tuple(q["id"] for q in qs)
        if qids not in qx_cache:
            qx_cache[qids] = embed([d["check"]["query_prefix"] + split[i]["text"] for i in qids], e["model"],
                                   e["batch_size"], e["max_length"])
        if qids not in per_pages:
            per_pages[qids] = qx_cache[qids] @ x.T          # [questions, pages]
        sims = per_pages[qids]
        golds = [col.get(int(q["page_idx"])) for q in qs]
        members = [[col[int(p)] for p in c["members"]] for c in tree["categories"]]
        scores = np.array([q["scores"] for q in qs])
        rows.append(((router, tree_name), evaluate(scores, members, sims, golds, len(ids))))
        dkey = ("dense e5", f"(all {len(ids)} pages)")
        if not any(k == dkey for k, _ in rows):
            rows.append((dkey, dense(sims, golds, len(ids))))
        print(f"  {tree_name} {router}: done ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda kv: (kv[0][0] != "dense e5", kv[0][0], kv[0][1]))
    text = (f"# scripts/page_rank.py --run {args.run} --split {args.split} ({time.strftime('%Y-%m-%d %H:%M')})\n"
            f"pages read in the router's leaf order up to each budget, then ranked by e5 cosine; read = gold page "
            f"read, hit@k = gold page in the top k of the pages read\n\n" + table(rows) + "\n")
    print("\n" + text)
    res = Path(os.environ.get("JEV_RESULTS_DIR") or Path(__file__).resolve().parents[1] / "results")
    out = res / args.run / ("page_rank.txt" if args.split == "dev" else f"page_rank_{args.split}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
