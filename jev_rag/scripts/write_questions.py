"""J5i, step 1 (PILOT_V3.md, "Membership by routed questions"): Qwen3-8B writes build.questioner.n questions for every
page of a run, from its title and first paragraphs. One GPU, decision_rag's environment (slurm/questions.sub).

  --run NAME        the build ($JEV_DIR/runs/NAME/): every page of its tree.json
  --limit N         only the first N pages (a test)
  --backend vllm    vllm (default) or transformers
  --set build.questioner.n=3

Writes $JEV_DIR/runs/NAME/page_questions.jsonl, one line per page: page_idx, title, questions, raw; and a sample of 30
pages to jev_rag/results/NAME/page_questions_sample.txt. Then route them through a tree: slurm/route-pq.sub.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jev_rag.config import data_dir, load_config  # noqa: E402
from jev_rag.questions import page_text, parse_questions, question_prompt  # noqa: E402
from build_tree import apply_sets  # noqa: E402
from propose_topics import make_generator  # noqa: E402
from route import RESULTS  # noqa: E402
from decision_rag.config import nq_dir  # noqa: E402
from decision_rag.data import load_pages  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--backend", choices=("vllm", "transformers"))
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()
    run = data_dir() / "runs" / args.run
    out = run / ("page_questions.jsonl" if not args.limit else f"page_questions_limit{args.limit}.jsonl")
    if out.exists():
        raise SystemExit(f"{out} exists; delete it to write again")
    cfg = apply_sets(load_config(), args.sets)["build"]
    q = cfg["questioner"]
    tree = json.loads((run / "tree.json").read_text())
    ids = sorted({int(p) for c in tree["categories"] for p in c["members"]})[:args.limit]
    titles = load_pages().set_index("page_idx")["title"].to_dict()
    paras = pd.read_parquet(nq_dir() / "paragraphs.parquet", columns=["page_idx", "paragraph_no", "text"],
                            filters=[("paragraph_no", "<", q["paragraphs"])])
    paras = paras[paras["page_idx"].isin(set(ids))].sort_values(["page_idx", "paragraph_no"])
    text = paras.groupby("page_idx")["text"].apply(list).to_dict()
    prompts = [question_prompt(titles[i], page_text(titles[i], text.get(i, []), q["max_words"]), cfg) for i in ids]
    print(f"{len(ids)} pages of {args.run} ({sum(i not in text for i in ids)} without paragraphs: title only)",
          flush=True)

    from decision_rag.config import load_config as drag_config
    t0 = time.time()
    generate = make_generator(drag_config(), q["max_new_tokens"], args.backend)
    print(f"loaded the LLM in {time.time() - t0:.0f} s", flush=True)
    t1 = time.time()
    raw = generate(prompts)
    print(f"generated in {time.time() - t1:.0f} s", flush=True)

    ex = q.get("examples") or []
    rows = [{"page_idx": i, "title": titles[i], "questions": parse_questions(r, q["n"], ex), "raw": r}
            for i, r in zip(ids, raw)]
    copied = sum(len(parse_questions(r["raw"], 10 * q["n"])) - len(parse_questions(r["raw"], 10 * q["n"], ex))
                 for r in rows)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(out)
    n = [len(r["questions"]) for r in rows]
    summary = (f"{len(rows)} pages, {sum(n)} questions; pages with {q['n']}: {sum(x == q['n'] for x in n)}, "
               f"fewer: {sum(0 < x < q['n'] for x in n)}, none: {sum(x == 0 for x in n)}; {copied} copies of a few-shot "
               f"example dropped; wrote {out}")
    print(summary)
    sample = random.Random(0).sample(rows, min(30, len(rows)))
    lines = [f"# write_questions.py --run {args.run}" + (f" --limit {args.limit}" if args.limit else ""),
             f"# {summary}", f"# prompt:\n# " + q["prompt"].replace("\n", "\n# "), ""]
    for r in sample:
        lines += [f"{r['title']} ({r['page_idx']})"] + [f"  - {x}" for x in r["questions"]] + [""]
    res = RESULTS / args.run / "page_questions_sample.txt"
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text("\n".join(lines))
    print(f"wrote {res}")


if __name__ == "__main__":
    main()
