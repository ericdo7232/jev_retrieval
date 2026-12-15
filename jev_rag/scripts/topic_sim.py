"""Option B with LLM labels and no re-choice, simulated (PILOT_V3.md, "Qwen labels, no re-choice"). CPU only: no
model calls. Flash's first-step distributions over the Qwen-proposed subcategories are already in
calls_<name>.jsonl (step assign_topic), and the subcategories' text in proposals_<name>.json.

  --run NAME        the run ($JEV_DIR/runs/NAME/)
  --name NAME       the option-B split to rebuild (tree_NAME.json, calls_NAME.jsonl, proposals_NAME.json; split2t)
  --variants ...    topics (default) and/or topics_single
  --force           overwrite existing outputs

In the source split, Qwen's subcategories only seed the first grouping: the groups then get exemplar-page labels
(represent), merge, cleanup, and a final membership where every page re-chooses among those labels. Here instead,
at every split category with a logged assign_topic step:

  children   one per proposed subcategory, labelled by its text ("Name: which pages belong")
  placement  the first step's distribution is final: "None" is dropped and the rest renormalized, so a page that
             chose None goes to its best subcategory; then the usual dropoff overlap over the same distribution
             (topics) or none (topics_single)
  cleanup    subcategories that are the top choice of fewer than cleanup_min_size pages are dropped and their pages
             placed again among the rest (repeated until none is under)

The root and every split category without a logged assign_topic step are kept as built. The tree's stats say
label_kind = description at the child level (child_label_kind), so Flash sees the "described in one sentence"
header for the children; the root's scores are reused from routing/jev__flash-choice.json as for every split.
Writes tree_<name>_<variant>.json, routable as --tree jev_<name>_<variant>.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, core_stats, has_children, split_stats  # noqa: E402
from resplit_sim import argmax, joins, match_nodes  # noqa: E402

VARIANTS = ("topics", "topics_single")


def topic_rows(seg):
    """{page: p over the subcategories} from one split's assign_topic rows ("None", the last option, dropped and the
    rest renormalized), and the raw None share. None if the split has no assign_topic rows."""
    rows = [r for r in seg if r["step"] == "assign_topic"]
    if not rows:
        return None, None
    out, none = {}, 0
    for r in rows:
        p = r["p"][:-1]
        none += argmax(r["p"]) == len(r["p"]) - 1
        tot = sum(p)
        out[int(r["about"])] = [x / tot for x in p] if tot > 0 else [1.0 / len(p)] * len(p)
    return out, none / len(rows)


def place(p_of, n_topics, cfg, single):
    """Children (topic indices kept) and {topic: {page: p}} after the cleanup loop."""
    keep = list(range(n_topics))
    while True:
        sub = {pid: [p[j] for j in keep] for pid, p in p_of.items()}
        count = [0] * len(keep)
        for p in sub.values():
            count[argmax(p)] += 1
        small = [j for j, c in enumerate(count) if c < cfg["cleanup_min_size"]]
        if not small or len(keep) - len(small) < 2:
            break
        keep = [t for j, t in enumerate(keep) if j not in small]
    members = {t: {} for t in keep}
    for pid, p in sorted(sub.items()):
        tot = sum(p)
        q = [x / tot for x in p] if tot > 0 else [1.0 / len(p)] * len(p)
        top = argmax(q)
        for j in ([top] if single else joins(top, q, q, cfg)):
            members[keep[j]][pid] = q[j]
    return keep, members


def rebuild(tree, segs, proposals, cfg, single):
    """A copy of tree with every logged option-B split category's children replaced by its proposed subcategories."""
    out = copy.deepcopy(tree)
    cats = categories_at(out)
    done, notes = [], []
    for path, seg in sorted(segs.items()):
        c = cats[path]
        topics = proposals.get(path)
        p_of, none = topic_rows(seg)
        if p_of is None or not topics:
            notes.append(f"  {list(path)}: no assign_topic rows or proposals (kept as built)")
            continue
        if len(next(iter(p_of.values()))) != len(topics):
            notes.append(f"  {list(path)}: {len(topics)} proposals but {len(next(iter(p_of.values())))} logged "
                         f"options (kept as built)")
            continue
        if any(has_children(k) for k in c["children"]["categories"]):
            notes.append(f"  {list(path)}: has deeper splits (kept as built; level-1 splits only)")
            continue
        keep, members = place(p_of, len(topics), cfg, single)
        kids = []
        for t in keep:
            m = members[t]
            ranked = sorted(m, key=lambda pid: -m[pid])
            kids.append({"id": t + 1, "pivot": ranked[0] if ranked else None, "exemplars": ranked[:5],
                         "label": topics[t], "label_kind": "description",
                         "members": {str(k): round(v, 6) for k, v in sorted(m.items())}, "size": len(m)})
        kids = [k for k in kids if k["size"] > 0]
        sizes = sorted(k["size"] for k in kids)
        c["children"] = {"pages": len(p_of), "categories": kids, "flagged": [], "level": len(path) + 1,
                         "stats": {"categories": len(kids), "size_min": sizes[0], "size_median": sizes[len(sizes) // 2],
                                   "size_max": sizes[-1], "proposed": len(topics), "none_share": none,
                                   "memberships_per_page": sum(sizes) / len(p_of), "simulated": "topic labels"}}
        done.append((path, len(topics), len(kids), none, sizes[-1] / len(p_of)))
    return out, done, notes


def describe(tree, name):
    cs, st = core_stats(tree), split_stats(tree, None)
    pages = len({int(p) for c in tree["categories"] for p in c["members"]})
    mem = st["leaves"] * st["leaf_size_mean"]
    print(f"{name:<24} leaves {st['leaves']:>4}, sizes {st['leaf_size_min']}/{st['leaf_size_median']}/"
          f"{st['leaf_size_max']}, memberships per page {mem / pages:.2f}; largest child keeps "
          f"{100 * cs.get('largest_share_mean', 0):.0f}% of its parent (median "
          f"{100 * cs.get('largest_share_median', 0):.0f}%, over half in {cs.get('over_half', 0)}/{cs['splits']})",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--variants", nargs="+", default=["topics"], choices=VARIANTS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config()["build"]
    run = data_dir() / "runs" / args.run
    tree = json.loads((run / f"tree_{args.name}.json").read_text())
    pr = json.loads((run / f"proposals_{args.name}.json").read_text())
    proposals = {tuple(r["path"]): r["topics"] for r in pr["categories"] if len(r["topics"]) >= 2}
    segs = match_nodes(tree, [run / f"calls_{args.name}.jsonl"])
    split = [p for p, c in categories_at(tree).items() if has_children(c)]
    print(f"{args.run} {args.name}: {len(split)} split categories, {len(segs)} with logged calls, "
          f"{len(proposals)} with proposals\n", flush=True)
    describe(tree, args.name)
    for v in args.variants:
        name = f"{args.name}_{v}"
        out = run / f"tree_{name}.json"
        if out.exists() and not args.force:
            print(f"{out} exists; --force to redo it")
            continue
        t, done, notes = rebuild(tree, segs, proposals, cfg, single=v == "topics_single")
        for n in notes:
            print(n)
        t["stats"]["child_label_kind"] = "description"
        t["stats"]["split"] = {**tree["stats"]["split"], **split_stats(t, tree["stats"]["split"].get("max_leaf")),
                               "simulated": {"source": f"tree_{args.name}.json", "variant": v,
                                             "rebuilt": len(done)}}
        out.write_text(json.dumps(t, indent=1))
        describe(t, name)
        if v == "topics":
            print("  per split: proposed -> kept subcategories, None share at the first step, largest child")
            for path, n_prop, n_kids, none, big in done:
                print(f"    {str(list(path)):<10} {n_prop:>3} -> {n_kids:>3}, None {100 * none:3.0f}%, largest "
                      f"{100 * big:3.0f}%")
    print(f"\nroute each with: sbatch slurm/route-flash.sub --run {args.run} --tree jev_<name> (and route-e5.sub)")


if __name__ == "__main__":
    main()
