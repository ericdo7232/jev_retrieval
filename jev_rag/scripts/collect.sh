#!/bin/bash
# Gather a run's results into jev_rag/results/<run>/ (in the repo) so they can be pushed and read on the laptop.
# Light (no GPU); the login node is fine. From jev_rag/:
#   bash scripts/collect.sh pilot10k [split names for --cores ...] [--since 2026-12-13]
# Writes routing.txt (the full table), cores.txt (largest child's share per split; existing split trees only),
# split_logs.txt (last 40 lines of the 3 newest split logs), build_logs.txt (same, build logs), jobs.txt (sacct).
# Then: git add jev_rag/results && git commit -m "results" && git pull --rebase && git push
set -uo pipefail
cd "$(dirname "$0")/.."
source ../decision_rag/env.sh
export JEV_DIR="${JEV_DIR:-$HOME/scratch/jev_rag}"
PY="$DRAG_DIR/.venv/bin/python"
run=$1; shift
since=$(date -d "7 days ago" +%F 2>/dev/null || date +%F)
names=()
while [ $# -gt 0 ]; do
  if [ "$1" = "--since" ]; then since=$2; shift 2; else names+=("$1"); shift; fi
done
R=results/$run; mkdir -p "$R"

"$PY" scripts/route.py --run "$run" --table > /dev/null && echo "wrote $R/routing.txt"

: > "$R/cores.txt"
for n in "${names[@]}"; do                      # one at a time, so a missing tree does not stop the rest
  if [ -f "$JEV_DIR/runs/$run/tree_$n.json" ]; then
    "$PY" scripts/split_tree.py --run "$run" --cores "$n" >> "$R/cores.txt"
  else
    echo "$n: tree_$n.json not found (not built yet?)" >> "$R/cores.txt"
  fi
done
[ ${#names[@]} -gt 0 ] && echo "wrote $R/cores.txt"

if ls "$JEV_DIR/runs/$run"/proposals_*.json >/dev/null 2>&1; then   # option B: the LLM's subcategories, readable
  "$PY" - "$JEV_DIR/runs/$run" > "$R/proposals.txt" <<'EOF'
import json, sys
from pathlib import Path
for f in sorted(Path(sys.argv[1]).glob("proposals_*.json")):
    d = json.loads(f.read_text())
    print(f"== {f.name} (from {d.get('from') or 'the root'}, max_leaf {d['max_leaf']}, {len(d['categories'])} categories)")
    for c in d["categories"]:
        print(f"\n{c['path']} {c['size']} pages, b {c['b']}: {c['label'][:100]}")
        if c.get("qwen_label"):                       # --qwen-labels: what the LLM was shown instead
            print(f"   Qwen label ({c.get('qwen_label_source')}): {c['qwen_label'][:200]}")
        for t in c["topics"]:
            print(f"   - {t[:160]}")
        if len(c["topics"]) < 2:
            print("   raw output (start): " + c.get("raw", "")[:400].replace("\n", " | "))
    print()
EOF
  echo "wrote $R/proposals.txt"
fi

for kind in split-flash build-flash; do
  out="$R/${kind%-flash}_logs.txt"; : > "$out"
  # this run's logs only: they name its folder (".../runs/<run>/..." or ".../runs/<run>" at a line end;
  # the "/" or line end keeps pilot30k apart from pilot30k-pp)
  mine=$(ls -t logs/jev-$kind-*.out 2>/dev/null | xargs -r grep -lE "/runs/${run}(/|[[:space:]]*\$)" 2>/dev/null | head -3)
  for f in $mine; do echo "== $f"; tail -n 40 "$f"; done > "$out"
  echo "wrote $out"
done

sacct -u "$USER" -S "$since" --format=JobID,JobName%22,State,Elapsed | grep -v "\." > "$R/jobs.txt"
echo "wrote $R/jobs.txt (jobs since $since)"
grep -E "FAILED|CANCELLED|TIMEOUT|OUT_OF_ME" "$R/jobs.txt" && echo "^ some jobs did not complete"
ls -l "$R"
