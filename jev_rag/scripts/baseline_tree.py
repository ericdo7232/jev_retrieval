"""Embedding baseline for a built jev tree (CPU, ~1 min): same pages, k = its number of categories, same label
format, and by default the same memberships per page. Run with slurm/baseline.sub.

  --run NAME     the jev tree's run ($JEV_DIR/runs/NAME/tree.json); writes embedding_tree.json next to it
  --hard         one membership per page (plain k-means) instead of matching the jev tree's overlap
  --seed 0       k-means seed

Embeddings: decision_rag's $DRAG_DIR/data/nq/page_embeddings.npy (e5-base-v2, "Title. First sentence.", row =
page_idx), computed by its hierarchy step.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.baseline import embedding_tree  # noqa: E402
from jev_rag.build import Page  # noqa: E402
from jev_rag.config import data_dir, load_config  # noqa: E402
from decision_rag.config import nq_dir  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    jev = json.loads((run / "tree.json").read_text())
    built = json.loads((run / "run.json").read_text())["build"]   # the jev tree's own label settings

    ids = sorted({int(p) for c in jev["categories"] for p in c["members"]})
    k = len(jev["categories"])
    target = 1.0 if args.hard else jev["stats"]["memberships_per_page"]
    m = built["overlap"]["m"]

    table = load_pages().set_index("page_idx")
    x_all = np.load(nq_dir() / "page_embeddings.npy", mmap_mode="r")
    if len(x_all) != len(table):
        raise SystemExit(f"page_embeddings.npy has {len(x_all)} rows for {len(table)} pages")
    x = np.asarray(x_all[ids], dtype=np.float32)
    pages = {i: Page(i, table.at[i, "title"], table.at[i, "first_sentence"] or "") for i in ids}

    node = embedding_tree(x, ids, pages, k, built, seed=args.seed, memberships_per_page=target, m=m)
    name = "embedding_tree_hard.json" if args.hard else "embedding_tree.json"
    (run / name).write_text(json.dumps(node, indent=1))
    s, js = node["stats"], jev["stats"]
    print(f"pages {len(ids)}, k {k} (jev categories)")
    print(f"embedding: sizes {s['size_min']}/{s['size_median']}/{s['size_max']}, memberships/page "
          f"{s['memberships_per_page']:.2f}, empty clusters {s['empty_clusters']}")
    print(f"jev:       sizes {js['size_min']}/{js['size_median']}/{js['size_max']}, memberships/page "
          f"{js['memberships_per_page']:.2f}")
    print("\nsample embedding categories:")
    for c in sorted(node["categories"], key=lambda c: -c["size"])[:10]:
        print(f"  [{c['size']:4d}] {c['label'][:150]}")
    print(f"\nwrote {run / name}")


if __name__ == "__main__":
    main()
