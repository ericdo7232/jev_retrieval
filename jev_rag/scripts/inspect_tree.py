"""Look inside a built tree (light: reads files only, login node is fine).

  python scripts/inspect_tree.py --run smoke1k [--top 6] [--members 10] [--embedding]
  python scripts/inspect_tree.py --run smoke1k --all              # one line per category
  python scripts/inspect_tree.py --run smoke1k --show 3            # every member of category #3
  python scripts/inspect_tree.py --run smoke1k --find "Beatles"    # categories whose pivot or members match

Prints the merge test's statistic per round (merged if below tau), how many members are Wikipedia meta or list pages,
and the largest categories with their pivot and a random sample of member titles. Categories are numbered #1, #2, ...
by size, largest first; --show takes that number. --embedding inspects the embedding baseline (embedding_tree.json).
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


def show(rank, c, titles):
    """Every member of one category, highest membership probability first; * marks the exemplars (the label)."""
    ex = set(c["exemplars"])
    print(f"#{rank} [{c['size']}] pivot: {titles[c['pivot']]}\n  label: {c['label']}\n")
    for p, prob in sorted(c["members"].items(), key=lambda kv: -kv[1]):
        print(f"  {prob:.2f} {'*' if int(p) in ex else ' '} {titles[int(p)]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--members", type=int, default=10)
    ap.add_argument("--embedding", action="store_true")
    ap.add_argument("--all", action="store_true", help="one line per category: number, size, pivot")
    ap.add_argument("--show", type=int, help="list every member of category #N (numbered by size)")
    ap.add_argument("--find", help="categories whose pivot or member titles contain this text (case-insensitive)")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    tree = json.loads((run / ("embedding_tree.json" if args.embedding else "tree.json")).read_text())
    titles = load_pages().set_index("page_idx")["title"]
    s = tree["stats"]
    cats = sorted(tree["categories"], key=lambda c: -c["size"])

    if args.show is not None:
        if not 1 <= args.show <= len(cats):
            sys.exit(f"--show takes 1..{len(cats)}")
        return show(args.show, cats[args.show - 1], titles)
    if args.find:
        text = args.find.lower()
        for rank, c in enumerate(cats, 1):
            hits = [titles[int(p)] for p in c["members"] if text in titles[int(p)].lower()]
            if hits or text in titles[c["pivot"]].lower():
                print(f"#{rank} [{c['size']}] pivot: {titles[c['pivot']]}  matches: {'; '.join(hits[:10])}")
        return
    if args.all:
        for rank, c in enumerate(cats, 1):
            print(f"#{rank:<3} [{c['size']:>4}] {titles[c['pivot']]}")
        return

    if "merge_rounds" in s:
        tau = json.loads((run / "run.json").read_text())["build"]["merge"]["tau"]
        print(f"merge test statistic per round (merged if < {tau}):")
        for r in s["merge_rounds"]:
            print(f"  round {r['round']} ({r['clusters']} clusters): {sorted(r['own_shares'])}")
    for r in s.get("refine_rounds", []):
        print(f"refine round {r['round']}: {r['categories']} categories, moved {r['moved']}, pivots changed "
              f"{r['pivots_changed']}, sizes {r['size_min']}/{r['size_median']}/{r['size_max']}, "
              f"10 largest hold {100 * r['top10_share']:.1f}% of memberships")

    pages = {p for c in cats for p in c["members"]}
    meta = [p for p in pages if titles[int(p)].startswith(META)]
    pivots_meta = [c for c in cats if titles[c["pivot"]].startswith(META)]
    print(f"\n{len(cats)} categories over {len(pages)} pages; meta or list pages: {len(meta)} "
          f"({len(meta) / len(pages):.1%}), as pivots: {len(pivots_meta)}")
    print(f"sizes, largest first: {[c['size'] for c in cats]}")

    rng = random.Random(0)
    for rank, c in enumerate(cats[:args.top], 1):
        m = list(c["members"])
        sample = "; ".join(titles[int(p)] for p in rng.sample(m, min(args.members, len(m))))
        print(f"\n#{rank} [{c['size']}] pivot: {titles[c['pivot']]}\n  label: {c['label'][:160]}\n  members: {sample}")


if __name__ == "__main__":
    main()
