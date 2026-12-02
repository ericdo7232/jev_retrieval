"""Step 3: run DecisionRAG navigation on the test questions. Run with slurm/navigate.sub.

  --run NAME          results go to $DRAG_DIR/runs/NAME/ (results-<shard>.jsonl, one line per question; run.json)
  --seed 0            which tree (trees/nq_seed{seed})
  --questions 20      the first N of the 500-question sample (default: all)
  --shard 2/8         this job's share: questions i, i+n, i+2n, ... (0-based); default 0/1
  --backend fake      override config decider.backend (fake: keyword overlap, for a dry run without a GPU)
  --set pplx.fp8=false   override a decider setting (repeatable), e.g. bf16 on A6000s: --set pplx.fp8=false
  --set navigate.page_request_tokens=5000   override a navigation setting (recorded in run.json)

Questions already in the run's results files are skipped, so a preempted or failed job can simply be resubmitted.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from decision_rag.config import data_dir, load_config  # noqa: E402
from decision_rag.data import load_test  # noqa: E402


def done_questions(run_dir):
    done = set()
    for f in run_dir.glob("results-*.jsonl"):
        for line in f.read_text().splitlines():
            try:
                done.add(json.loads(line)["qid"])
            except (json.JSONDecodeError, KeyError):
                pass  # a line cut off by preemption: the question is run again
    return done


def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def apply_sets(cfg, sets):
    """--set backend.key=value (value parsed as YAML: false, 16384, null, ...) into cfg["decider"]; --set
    navigate.key=value into cfg["navigate"] (existing keys only, so a typo fails)."""
    import yaml
    for s in sets:
        path, eq, value = s.partition("=")
        backend, dot, key = path.partition(".")
        if not (eq and dot and backend and key):
            raise SystemExit(f"--set needs backend.key=value, got {s!r}")
        if backend == "navigate":
            if key not in cfg["navigate"]:
                raise SystemExit(f"--set {s!r}: no navigate.{key} in config.yaml")
            cfg["navigate"][key] = yaml.safe_load(value)
            continue
        if not cfg["decider"].get(backend):
            cfg["decider"][backend] = {}
        cfg["decider"][backend][key] = yaml.safe_load(value)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--questions", type=int, default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--set", action="append", default=[], dest="sets")
    args = ap.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    cfg = apply_sets(load_config(), args.sets)

    run_dir = data_dir() / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    tests = load_test(args.questions)[i::n]
    done = done_questions(run_dir)
    todo = [t for t in tests if t[0] not in done]
    print(f"run {args.run}, tree seed {args.seed}, shard {i}/{n}: {len(tests)} questions, {len(tests) - len(todo)} "
          f"already done, {len(todo)} to run", flush=True)
    if not todo:
        return

    from decision_rag.deciders import load_decider
    from decision_rag.navigate import Corpus, Navigator, load_tree
    t0 = time.time()
    decider = load_decider(cfg, **({"backend": args.backend} if args.backend else {}))
    corpus = Corpus.load()
    nav = Navigator(cfg, decider, load_tree(args.seed), corpus)
    print(f"loaded decider and corpus in {time.time() - t0:.0f} s: {decider.describe()}", flush=True)

    meta = run_dir / "run.json"
    settings = {"seed": args.seed, "questions": args.questions, "navigate": cfg["navigate"],
                "decider": decider.describe(), "git_commit": git_commit()}
    if meta.exists():
        old = json.loads(meta.read_text())
        if {k: old.get(k) for k in ("seed", "navigate", "decider")} != {k: settings[k] for k in
                                                                     ("seed", "navigate", "decider")}:
            sys.exit(f"{meta} was written with other settings; use a new --run name")
    else:
        meta.write_text(json.dumps({**settings, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

    out = run_dir / f"results-{i}of{n}.jsonl"
    with open(out, "a") as f:
        for j, (qid, query, gold) in enumerate(todo, start=1):
            r = nav.run(qid, query, gold)
            f.write(json.dumps(r) + "\n")
            f.flush()
            g = r["gold"]
            print(f"[{j}/{len(todo)}] {qid}: {r['seconds']:.0f} s, {r['tokens']} tokens; gold cluster rank "
                  f"{g['cluster_rank']}, page rank {g['page_rank']}, final paragraph rank {g['paragraph_rank_final']}"
                  f" | {query}", flush=True)


if __name__ == "__main__":
    main()
