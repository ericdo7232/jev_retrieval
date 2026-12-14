"""A bigger pilot without touching the existing splits or pilot_pages.txt: the 10k pilot pages plus random other pages
up to --pages (fixed seed). The 10k pilot is 80% gold pages (8,000 of 10,000); the added pages are random, so the bigger
pilot is closer to the real corpus. All dev questions keep their gold pages, so dev results compare directly with
pilot10k. Light (reads the 108k-row pages table); the login node is fine.

  python scripts/extend_pilot.py --pages 30000        -> splits/pilot30k_pages.txt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag.config import splits_dir  # noqa: E402
from jev_rag.data import extend_pages, read_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, required=True)
    ap.add_argument("--base", default="pilot_pages.txt")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = splits_dir()
    out = d / f"pilot{args.pages // 1000}k_pages.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    base = [int(x) for x in (d / args.base).read_text().split()]
    from decision_rag.data import load_pages
    pages = extend_pages(base, load_pages()["page_idx"].tolist(), args.pages, args.seed)
    dev = {int(q["page_idx"]) for q in read_split(d / "nq_dev.jsonl")}
    assert dev <= set(pages) and set(base) <= set(pages)
    out.write_text("\n".join(map(str, pages)) + "\n")
    print(f"{out}: {len(pages)} pages = {len(base)} from {args.base} + {len(pages) - len(base)} random; "
          f"all {len(dev)} dev gold pages included ({100 * len(dev) / len(pages):.1f}% of the pages)")


if __name__ == "__main__":
    main()
