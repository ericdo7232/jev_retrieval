"""Look inside a built tree (light: reads files only, login node is fine).

  python scripts/inspect_tree.py --run smoke1k [--top 6] [--members 10] [--embedding]

Prints the merge test's statistic per round (merged if below tau), how many members are Wikipedia meta or list pages,
and the largest categories with their pivot and a random sample of member titles. --embedding inspects the
embedding baseline (embedding_tree.json) instead.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import data_dir  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402

META = ("Category:", "Wikipedia:", "Template:", "Portal:", "Help:", "File:", "List of", "Lists of")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--embedding", action="store_true")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    tree = json.loads((run / ("embedding_tree.json" if args.embedding else "tree.json")).read_text())
    titles = load_pages().set_index("page_idx")["title"]
    s = tree["stats"]

    if "merge_rounds" in s:
        tau = json.loads((run / "run.json").read_text())["build"]["merge"]["tau"]
        print(f"merge test statistic per round (merged if < {tau}):")
        for r in s["merge_rounds"]:
            print(f"  round {r['round']} ({r['clusters']} clusters): {sorted(r['own_shares'])}")

    pages = {p for c in tree["categories"] for p in c["members"]}
    meta = [p for p in pages if titles[int(p)].startswith(META)]
    pivots_meta = [c for c in tree["categories"] if titles[c["pivot"]].startswith(META)]
    print(f"\n{len(tree['categories'])} categories over {len(pages)} pages; meta or list pages: {len(meta)} "
          f"({len(meta) / len(pages):.1%}), as pivots: {len(pivots_meta)}")
    sizes = sorted((c["size"] for c in tree["categories"]), reverse=True)
    print(f"sizes, largest first: {sizes}")

    rng = random.Random(0)
    for c in sorted(tree["categories"], key=lambda c: -c["size"])[:args.top]:
        m = list(c["members"])
        sample = "; ".join(titles[int(p)] for p in rng.sample(m, min(args.members, len(m))))
        print(f"\n[{c['size']}] pivot: {titles[c['pivot']]}\n  label: {c['label'][:160]}\n  members: {sample}")


if __name__ == "__main__":
    main()
