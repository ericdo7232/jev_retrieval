"""Metrics for a navigation run: Hit@1, R@10, Hit@10, nDCG@10, routing recall per stage, cluster-budget recall,
time and tokens per question. Merges every shard. Light (no GPU, no model): fine to run on the login node.

  python scripts/evaluate.py --run NAME        prints the table and writes $DRAG_DIR/runs/NAME/metrics.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decision_rag.config import data_dir  # noqa: E402
from decision_rag.metrics import evaluate, table  # noqa: E402


def load_results(run_dir):
    seen = {}
    for f in sorted(run_dir.glob("results-*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # cut off by preemption
            seen[r["qid"]] = r
    return list(seen.values())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = data_dir() / "runs" / args.run
    results = load_results(run_dir)
    m = evaluate(results)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    print(table(m))
    print(f"\nwrote {run_dir / 'metrics.json'}")
