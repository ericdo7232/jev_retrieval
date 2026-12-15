"""Option B for splits, step 1 (PILOT_V3.md, "LLM-proposed subcategories"): Qwen3-8B proposes subcategories for every
leaf over max_leaf. One GPU, decision_rag's environment (slurm/propose.sub); a few minutes.

  --run NAME        the build ($JEV_DIR/runs/NAME/)
  --name NAME       writes proposals_<NAME>.json; then split_tree.py --name <NAME> --proposals <NAME>
  --from TREE       propose for the leaves of tree_<TREE>.json (a split from a previous round) instead of the root
  --max-leaf N      leaves with more pages are proposed for (default: --from's max_leaf, else 2 x the root's mean)
  --max-leaf-from RUN:NAME   max_leaf of another run's split (e.g. pilot30k:split2r = 702)
  --set build.proposer.pages_per_topic=60   proposer settings (config.yaml build.proposer)
  --qwen-labels     PILOT_V3.md, "Qwen labels, two channels": show the LLM each category's Qwen label (the
                    subcategory text that made it; root categories are first described in one sentence from their
                    most typical titles, with decision_rag's describe prompt) instead of its exemplar page, with the
                    partition prompt (build.proposer.prompt_partition). Then split with --topics-final
  --backend vllm    vllm (default) or transformers
  --reparse         no LLM: parse the raw outputs saved in proposals_<NAME>.json again (after a parser fix) and
                    rewrite its subcategories; light, CPU (login node is fine)

Then the split with Flash: slurm/split-flash.sub --run R --name NAME --proposals NAME [--from TREE].
Children still over max_leaf are listed as "no proposal": run this again with --from NAME for the next level.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.propose import propose  # noqa: E402
from jev_rag.split import default_max_leaf  # noqa: E402
from build_tree import apply_sets  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402


def make_generator(cfg_drag, max_new_tokens, backend):
    """Qwen3-8B (decision_rag's describe model), greedy, thinking off. Returns generate(user_texts) -> outputs."""
    from transformers import AutoTokenizer
    from decision_rag.describe import chat, transformers_generator, vllm_generator
    c = copy.deepcopy(cfg_drag)
    c["describe"]["max_new_tokens"] = max_new_tokens
    tok = AutoTokenizer.from_pretrained(c["describe"]["model"])
    gen = None
    if (backend or c["describe"]["backend"]) == "vllm":
        try:
            gen = vllm_generator(c)
        except Exception as e:  # missing or incompatible vLLM: fall back rather than lose the GPU slot
            print(f"vLLM failed ({type(e).__name__}: {e}); falling back to transformers", flush=True)
    if gen is None:
        gen = transformers_generator(c, tok, batch_size=4)
    return lambda texts: gen([chat(tok, t) for t in texts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="source")
    ap.add_argument("--max-leaf", type=int)
    ap.add_argument("--max-leaf-from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=("vllm", "transformers"))
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--qwen-labels", action="store_true")
    args = ap.parse_args()
    if not args.name.startswith("split"):
        raise SystemExit("--name must start with 'split' (it names the split tree too)")
    run = data_dir() / "runs" / args.run
    out = run / f"proposals_{args.name}.json"
    if args.reparse:
        from jev_rag.propose import parse_topics
        res = json.loads(out.read_text())
        for r in res["categories"]:
            r["topics"] = parse_topics(r["raw"], r["b"])
            print(f"  {r['path']} ({r['size']} pages, b {r['b']}): {len(r['topics'])} subcategories: "
                  + "; ".join(t.split(':')[0] for t in r["topics"])[:200])
        out.write_text(json.dumps(res, indent=1))
        n = [len(r["topics"]) for r in res["categories"]]
        print(f"\nreparsed {out}: {sum(x >= 2 for x in n)} of {len(n)} categories have 2+ subcategories")
        return
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to propose again")
    cfg = apply_sets(load_config(), args.sets)["build"]
    tree = json.loads((run / (f"tree_{args.source}.json" if args.source else "tree.json")).read_text())
    max_leaf = args.max_leaf
    if args.max_leaf_from:
        other, name = args.max_leaf_from.split(":")
        max_leaf = json.loads((data_dir() / "runs" / other / f"tree_{name}.json").read_text())["stats"]["split"]["max_leaf"]
    if max_leaf is None:
        max_leaf = (tree["stats"].get("split") or {}).get("max_leaf") or default_max_leaf(tree)
    titles = load_pages().set_index("page_idx")["title"].to_dict()

    from decision_rag.config import load_config as drag_config
    t0 = time.time()
    generate = make_generator(drag_config(), cfg["proposer"]["max_new_tokens"], args.backend)
    print(f"loaded the LLM in {time.time() - t0:.0f} s; max_leaf {max_leaf}"
          f"{', from tree_' + args.source + '.json' if args.source else ''}", flush=True)
    t1 = time.time()
    describe = None
    if args.qwen_labels:
        from decision_rag.describe import clean
        dc = drag_config()["describe"]

        def describe(title_lists):
            outs = generate([dc["prompt"].format(titles="\n".join(ts)) for ts in title_lists])
            return [clean(o, dc["max_words"])[0] for o in outs]
    res = propose(tree, titles, cfg, generate, max_leaf, seed=args.seed, log=lambda m: print(m, flush=True),
                  qwen_labels=args.qwen_labels, describe=describe)
    key = "prompt_partition" if args.qwen_labels else "prompt"
    res.update({"from": args.source, "qwen_labels": args.qwen_labels,
                "proposer": {k: v for k, v in cfg["proposer"].items() if not k.startswith("prompt")},
                "prompt": cfg["proposer"][key], "seconds": round(time.time() - t1, 1)})
    out.write_text(json.dumps(res, indent=1))
    n = [len(r["topics"]) for r in res["categories"]]
    print(f"\n{len(n)} categories over {max_leaf} pages; {sum(n)} subcategories ({min(n, default=0)}.."
          f"{max(n, default=0)} each); {sum(x < 2 for x in n)} with fewer than 2 (left unsplit); wrote {out}")


if __name__ == "__main__":
    main()
