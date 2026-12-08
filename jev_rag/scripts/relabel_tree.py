"""Relabel built trees with more exemplars per category (PILOT_V3.md, "More titles"). CPU, a minute.
Run with slurm/relabel.sub.

  --run NAME        the build ($JEV_DIR/runs/NAME/)
  --trees ...       tree names as route.py takes them (jev, embedding, jev_split2, embedding_split2_matched, ...)
  --e 15            exemplars per label (the build used 5)

Writes <tree>_e<e> next to each (tree_e15.json, embedding_tree_e15.json, tree_split2_e15.json,
embedding_tree_split2_matched_e15.json): same categories and memberships, longer labels. Route the unsplit roots
first, then the split trees with --root (their root scores must come from the relabelled root):
  slurm/route-flash.sub --run NAME --tree jev_e15
  slurm/route-flash.sub --run NAME --tree jev_split2_e15 --root jev_e15
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir  # noqa: E402
from jev_rag.relabel import label_words, relabel  # noqa: E402
from route import tree_file  # noqa: E402  (scripts/route.py)
from split_tree import load_page_table  # noqa: E402

TOKENS_PER_WORD = 1.5      # rough, for the context-size warning
FLASH_LENGTH = 30720       # Flash's training length


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--trees", nargs="+", required=True)
    ap.add_argument("--e", type=int, default=15)
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    cfg = json.loads((run / "run.json").read_text())["build"]       # the build's label_format and sentence cut
    out = {t: run / tree_file(f"{t}_e{args.e}") for t in args.trees}
    done = [str(p) for p in out.values() if p.exists()]
    if done:
        raise SystemExit(f"already relabelled: {done}; delete to redo")
    trees = {t: json.loads((run / tree_file(t)).read_text()) for t in args.trees}

    def ids(node):
        for c in node["categories"]:
            yield from (int(m) for m in c["members"])
            if c.get("children"):
                yield from ids(c["children"])
    pages = load_page_table({p for t in trees.values() for p in ids(t)})
    for t, tree in trees.items():
        new = relabel(tree, pages, cfg, args.e)
        before, _ = label_words(tree)
        after, total = label_words(new)
        tokens = total * TOKENS_PER_WORD
        print(f"{t} -> {t}_e{args.e}: {len(new['categories'])} root categories, label {before:.0f} -> {after:.0f} "
              f"words; root context ~{tokens / 1000:.1f}k tokens" +
              ("  WARNING: near Flash's 30,720-token training length" if tokens > 0.8 * FLASH_LENGTH else ""))
        print(f"  e.g. {new['categories'][0]['label'][:300]}")
        out[t].write_text(json.dumps(new, indent=1))
        print(f"  wrote {out[t]}")


if __name__ == "__main__":
    main()
