"""Step 1 (CPU): NQ training questions -> dev / tune_fit / tune_confirm / build splits and the 10k pilot pages.
Run with slurm/prepare.sub (it downloads DAPR's train, dev and test jsonl into $JEV_DIR/data/nq/raw first).

Needs decision_rag's corpus tables ($DRAG_DIR/data/nq/pages.parquet, paragraphs.parquet). Writes to jev_rag/splits/:
  nq_dev.jsonl, nq_tune_fit.jsonl, nq_tune_confirm.jsonl, nq_build.jsonl   id, text, page_idx, title, gold_paragraphs
  pilot_pages.txt                                                          page_idx per line
  stats.json                                                               every count, for the record
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jev_rag import data  # noqa: E402
from jev_rag.config import data_dir, load_config, splits_dir  # noqa: E402
from decision_rag.data import load_pages, load_paragraphs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="folder with train.jsonl, dev.jsonl, test.jsonl")
    args = ap.parse_args()
    cfg = load_config()["pilot"]
    raw = Path(args.raw) if args.raw else data_dir() / "data" / "nq" / "raw"

    with open(raw / "train.jsonl") as f:
        questions, skipped = data.parse(f)
    print(f"train: {len(questions)} questions with gold on one page; skipped {dict(skipped)}", flush=True)
    exclude = set()
    for name in ("test", "dev"):
        with open(raw / f"{name}.jsonl") as f:
            texts = data.query_texts(f)
        print(f"DAPR {name}: {len(texts)} question texts excluded", flush=True)
        exclude |= texts

    pages = load_pages()
    paragraphs = load_paragraphs(columns=["_id", "page_idx", "paragraph_no", "text"])
    matched, mcounts = data.match(questions, pages, paragraphs)
    del paragraphs
    print(f"matched to the corpus: {dict(mcounts)}", flush=True)

    splits, ccounts = data.cut(matched, cfg["sizes"], cfg["seed"], exclude, cfg["max_gold_pages"])
    pilot, n_gold = data.pilot_pages(splits, pages["page_idx"].tolist(), cfg["pages"], cfg["seed"])

    out = splits_dir()
    out.mkdir(parents=True, exist_ok=True)
    for s, qs in splits.items():
        data.write_split(out / f"nq_{s}.jsonl", qs)
    (out / "pilot_pages.txt").write_text("\n".join(map(str, pilot)) + "\n")

    per_split = {s: {"questions": len(qs), "pages": len({q.page_idx for q in qs}),
                     "gold_paragraphs_per_question": round(sum(len(q.gold_paragraphs) for q in qs) / max(1, len(qs)), 2)}
                 for s, qs in splits.items()}
    pages_of = {s: {q.page_idx for q in qs} for s, qs in splits.items()}
    stats = {"train_questions_one_page": len(questions), "skipped_parse": dict(skipped), "match": dict(mcounts),
             "cut": dict(ccounts), "splits": per_split, "pilot_pages": len(pilot), "pilot_gold_pages": n_gold,
             "pilot_random_pages": len(pilot) - n_gold,
             "dev_pages_also_in_build": len(pages_of["dev"] & pages_of["build"]),
             "dev_pages_also_in_tune": len(pages_of["dev"] & (pages_of["tune_fit"] | pages_of["tune_confirm"])),
             "config": cfg}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("\nexamples (dev):")
    for q in splits["dev"][:5]:
        print(f"  {q.text!r} -> {q.title!r} ({len(q.gold_paragraphs)} gold paragraphs)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
