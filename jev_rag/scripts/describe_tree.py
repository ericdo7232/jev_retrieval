"""PILOT_V2.md v2d, no-loop version: relabel a build's trees with DecisionRAG's Qwen3-8B descriptions (one GPU).

  --run NAME                 the build ($JEV_DIR/runs/NAME/)
  --trees jev embedding      which trees to relabel (default both); writes <tree>_qwen: tree_qwen.json and
                             embedding_tree_qwen.json, same categories and memberships, labels = descriptions
  --backend vllm             vllm (default, decision_rag's setting) or transformers

Then route them like any tree: slurm/route-flash.sub --run NAME --tree jev_qwen (and embedding_qwen). Routing uses
the description wording of the headers for trees whose stats say label_kind = description.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir  # noqa: E402
from jev_rag.describe import describe_trees  # noqa: E402
from decision_rag.config import load_config as drag_config  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402
from route import tree_file  # noqa: E402  (scripts/route.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--trees", nargs="+", default=["jev", "embedding"])
    ap.add_argument("--backend", choices=("vllm", "transformers"))
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    out = {t: run / tree_file(f"{t}_qwen") for t in args.trees}
    if any(p.exists() for p in out.values()):
        raise SystemExit(f"already described: {[str(p) for p in out.values() if p.exists()]}")
    trees = {t: json.loads((run / tree_file(t)).read_text()) for t in args.trees}
    titles = load_pages().set_index("page_idx")["title"]
    cfg = drag_config()

    from transformers import AutoTokenizer
    from decision_rag.describe import transformers_generator, vllm_generator
    tok = AutoTokenizer.from_pretrained(cfg["describe"]["model"])
    backend = args.backend or cfg["describe"]["backend"]
    generate = None
    if backend == "vllm":
        try:
            generate = vllm_generator(cfg)
        except Exception as e:  # missing or incompatible vLLM: fall back rather than lose the GPU slot
            print(f"vLLM failed ({type(e).__name__}: {e}); falling back to transformers", flush=True)
    if generate is None:
        generate = transformers_generator(cfg, tok)

    t0 = time.time()
    described, rows = describe_trees(trees, titles, cfg, tok, generate, log=lambda m: print(m, flush=True))
    print(f"described in {time.time() - t0:.0f} s", flush=True)
    for t, tree in described.items():
        out[t].write_text(json.dumps(tree, indent=1))
        with open(run / f"descriptions_{t}.jsonl", "w") as f:
            for r in rows[t]:
                f.write(json.dumps(r) + "\n")
        n_short = sum(r["shortened"] is not None for r in rows[t])
        print(f"\n{t}: wrote {out[t]}; {n_short} shortened, {sum(r['truncated'] for r in rows[t])} cut, "
              f"{sum(not r['description'] for r in rows[t])} empty")
        for c in sorted(tree["categories"], key=lambda c: -c["size"])[:5]:
            print(f"  [{c['size']:4d}] {c['label']}\n         was: {c['exemplar_label'][:120]}")


if __name__ == "__main__":
    main()
