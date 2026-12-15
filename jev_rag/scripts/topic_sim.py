"""Option B with LLM labels and no re-choice, simulated (PILOT_V3.md, "Qwen labels, no re-choice"). CPU only: no
model calls. Flash's first-step distributions over the Qwen-proposed subcategories are already in
calls_<name>.jsonl (step assign_topic), and the subcategories' text in proposals_<name>.json.

  --run NAME        the run ($JEV_DIR/runs/NAME/)
  --name NAME       the option-B split to rebuild (tree_NAME.json, calls_NAME.jsonl, proposals_NAME.json; split2t)
  --variants ...    topics (default), topics_single, topics_exemplars, topics_other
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

  topics_other   as topics_exemplars, but "None" is not dropped: pages whose top choice is None form one more child,
             "Other" (overlap over all slots, None included), labelled by its own exemplar pages. Pages that fit no
             subcategory are not forced into one (PILOT_V3.md, "Other")

  topics_exemplars   the same partition as topics, but each child is labelled by exemplar pages, as the k-means
             baseline labels its clusters: the e pages, among those whose top choice it is, closest to their e5
             centroid, in the same label format (label_text). Flash routes on page labels, Qwen's text only made the
             partition: the two label channels of PILOT_V3.md, "Qwen labels, no re-choice"

The root and every split category without a logged assign_topic step are kept as built. For topics and
topics_single the tree's stats say child_label_kind = description, so Flash sees the "described in one sentence"
header for the children (topics_exemplars keeps the page header); the root's scores are reused from routing/jev__flash-choice.json as for every split.
Writes tree_<name>_<variant>.json, routable as --tree jev_<name>_<variant>.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.split import categories_at, core_stats, has_children, split_stats  # noqa: E402
from resplit_sim import argmax, joins, match_nodes  # noqa: E402

VARIANTS = ("topics", "topics_single", "topics_exemplars", "topics_other")


def topic_rows(seg, keep_none=False):
    """{page: p over the subcategories} from one split's assign_topic rows ("None", the last option, dropped and the
    rest renormalized; keep_none: kept as the last entry, an "Other" child), and the raw None share. None if the
    split has no assign_topic rows."""
    rows = [r for r in seg if r["step"] == "assign_topic"]
    if not rows:
        return None, None
    out, none = {}, 0
    for r in rows:
        p = list(r["p"]) if keep_none else r["p"][:-1]
        none += argmax(r["p"]) == len(r["p"]) - 1
        tot = sum(p)
        out[int(r["about"])] = [x / tot for x in p] if tot > 0 else [1.0 / len(p)] * len(p)
    return out, none / len(rows)


def place(p_of, n_topics, cfg, single):
    """Children (topic indices kept), {topic: {page: p}} and {topic: [pages whose top choice it is]} after the
    cleanup loop."""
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
    members, own = {t: {} for t in keep}, {t: [] for t in keep}
    for pid, p in sorted(sub.items()):
        tot = sum(p)
        q = [x / tot for x in p] if tot > 0 else [1.0 / len(p)] * len(p)
        top = argmax(q)
        own[keep[top]].append(pid)
        for j in ([top] if single else joins(top, q, q, cfg)):
            members[keep[j]][pid] = q[j]
    return keep, members, own


def rebuild(tree, segs, proposals, cfg, single, exemplar_label=None, other=False):
    """A copy of tree with every logged option-B split category's children replaced by its proposed subcategories.
    exemplar_label: own pages -> (exemplars, label text); None labels the children by the subcategory text.
    other: "None" is not dropped but kept as one more child, "Other" (pages that fit no subcategory)."""
    out = copy.deepcopy(tree)
    cats = categories_at(out)
    done, notes = [], []
    for path, seg in sorted(segs.items()):
        c = cats[path]
        topics = proposals.get(path)
        p_of, none = topic_rows(seg, keep_none=other)
        if p_of is None or not topics:
            notes.append(f"  {list(path)}: no assign_topic rows or proposals (kept as built)")
            continue
        topics = list(topics) + (["Other: pages that fit none of the subcategories above"] if other else [])
        if len(next(iter(p_of.values()))) != len(topics):
            notes.append(f"  {list(path)}: {len(topics) - other} proposals but {len(next(iter(p_of.values())))} logged "
                         f"options (kept as built)")
            continue
        if any(has_children(k) for k in c["children"]["categories"]):
            notes.append(f"  {list(path)}: has deeper splits (kept as built; level-1 splits only)")
            continue
        keep, members, own = place(p_of, len(topics), cfg, single)
        kids = []
        for t in keep:
            m = members[t]
            if exemplar_label and own[t]:
                ex, label = exemplar_label(own[t])
                kind = {"topic": topics[t]}                       # kept for the record; Flash never sees it
            else:
                ex = sorted(m, key=lambda pid: -m[pid])[:5]
                label, kind = topics[t], {"label_kind": "description"}
            kids.append({"id": t + 1, "pivot": ex[0] if ex else None, "exemplars": ex, "label": label, **kind,
                         "members": {str(k): round(v, 6) for k, v in sorted(m.items())}, "size": len(m)})
        kids = [k for k in kids if k["size"] > 0]
        sizes = sorted(k["size"] for k in kids)
        c["children"] = {"pages": len(p_of), "categories": kids, "flagged": [], "level": len(path) + 1,
                         "stats": {"categories": len(kids), "size_min": sizes[0], "size_median": sizes[len(sizes) // 2],
                                   "size_max": sizes[-1], "proposed": len(topics), "none_share": none,
                                   "memberships_per_page": sum(sizes) / len(p_of), "simulated": "topic labels"}}
        oth = sum(len(own[t]) for t in keep if other and t == len(topics) - 1) / len(p_of)
        done.append((path, len(topics) - other, len(kids), none, sizes[-1] / len(p_of), oth))
    return out, done, notes


def e5_exemplars(cfg, page_ids):
    """own pages -> (the e closest to their e5 centroid, label_text of them): the k-means baseline's labels."""
    from decision_rag.config import nq_dir
    from jev_rag.build import label_text
    from split_tree import central_pages, load_page_table
    x = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
    pages = load_page_table(sorted(page_ids))

    def pick(own):
        ex = central_pages(x, own, cfg["e"])
        return ex, label_text(pages, ex, cfg)
    return pick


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
        labeler = None
        if v in ("topics_exemplars", "topics_other"):
            labeler = e5_exemplars(cfg, {int(p) for c in tree["categories"] for p in c["members"]})
        t, done, notes = rebuild(tree, segs, proposals, cfg, single=v == "topics_single", exemplar_label=labeler,
                                 other=v == "topics_other")
        for n in notes:
            print(n)
        if v in ("topics", "topics_single"):
            t["stats"]["child_label_kind"] = "description"
        t["stats"]["split"] = {**tree["stats"]["split"], **split_stats(t, tree["stats"]["split"].get("max_leaf")),
                               "simulated": {"source": f"tree_{args.name}.json", "variant": v,
                                             "rebuilt": len(done)}}
        out.write_text(json.dumps(t, indent=1))
        describe(t, name)
        if v in ("topics", "topics_other"):
            print("  per split: proposed -> kept children, None share at the first step, largest child"
                  + (", Other's share (own pages)" if v == "topics_other" else ""))
            for path, n_prop, n_kids, none, big, oth in done:
                print(f"    {str(list(path)):<10} {n_prop:>3} -> {n_kids:>3}, None {100 * none:3.0f}%, largest "
                      f"{100 * big:3.0f}%" + (f", Other {100 * oth:3.0f}%" if v == "topics_other" else ""))
    print(f"\nroute each with: sbatch slurm/route-flash.sub --run {args.run} --tree jev_<name> (and route-e5.sub)")


if __name__ == "__main__":
    main()
