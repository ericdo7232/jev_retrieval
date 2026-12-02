# DecisionRAG on Natural Questions

The plan, and every decision the paper leaves open, are in [IMPLEMENTATION.md](IMPLEMENTATION.md). Settings are in [config.yaml](config.yaml).

## Running on the cluster (Unicorn, partition `lil-interns`)

From `decision_rag/` on the cluster, after `git pull`:

```bash
P=$(sbatch --parsable slurm/prepare.sub)                                          # step 1: CPU
sbatch --dependency=afterok:$P --kill-on-invalid-dep=yes slurm/hierarchy.sub      # step 2: one A6000
squeue -u $USER
```

| Job | What it does | Writes |
|---|---|---|
| `prepare.sub` (CPU, ~20–40 min) | Python environment (`setup.sh`), DAPR NQ download (~0.8 GB), page and paragraph tables, first sentences, the 500-question sample | `$DRAG_DIR/data/nq/`, `splits/nq_test500.txt` (commit it) |
| `hierarchy.sub` (1 × A6000, ~30–60 min) | e5-base-v2 embeddings of 108,626 pages, k-means (k = 1,000) for seeds 0, 1 and 2, Qwen3-8B descriptions of all 3,000 clusters, e5 routing check | `$DRAG_DIR/trees/nq_seed{0,1,2}/tree.json` and intermediate files |
| `navigate.sub` (1 × RTX 6000 Ada per shard, `default_partition`) | Step 3: DecisionRAG navigation with the decision model in `config.yaml` (pplx, FP8, fast mode, 10% of clusters) | `$DRAG_DIR/runs/<name>/results-*.jsonl`, `run.json` |

**Step 3, navigation and metrics** (needs `../decision_models` set up, since it runs in the pplx environment):
```bash
sbatch slurm/navigate.sub --run pilot20 --questions 20                     # pilot, one Ada GPU (FP8)
sbatch slurm/navigate-a6000.sub --run pilot20-a6000 --questions 20         # or on 2 x A6000 (bf16, lil-interns)
sbatch slurm/navigate-flash.sub --run pilot20-flash --questions 20         # pplx-decider-flash-v1.3 (4B), 1 x A6000
sbatch slurm/navigate-flash.sub --run pilot20-flash-isolated --questions 20 --set pplx.mode=isolated   # Flash as shipped (baseline)
sbatch slurm/navigate-flash.sub --run pilot20-flash-isofast --questions 20 --set pplx.mode=isolated-fast   # same computation, no key copies
sbatch --array=0-7 slurm/navigate.sub --run nq100 --questions 100          # sharded over 8 GPUs
$DRAG_DIR/.venv/bin/python scripts/evaluate.py --run pilot20               # metrics (light, login node is fine)
```
Each question is written as soon as it finishes, and a resubmitted or requeued job skips finished questions. `--seed 1` picks another tree; use a new `--run` name when changing settings (the script refuses to mix them). To try the pipeline without a GPU: `--backend fake` (keyword matching).

`$DRAG_DIR` defaults to `~/scratch/decision_rag` (about 25 GB; see `env.sh`). Logs are in `logs/`.

Step 2 runs embed, kmeans, describe and check as separate processes (faiss and torch can deadlock on OpenMP in one process). To rerun only some steps, set `STEPS`, for example `STEPS="describe" sbatch slurm/hierarchy.sub --seeds 0`. Each step reuses the files of the steps before it.

**What to check in the logs:**
- **`prepare`:** the corpus counts match the paper (108,626 pages, 2,682,017 paragraphs), gold is missing for 0 questions, and the example first sentences look right.
- **`hierarchy`:** cluster sizes per seed against the paper's 15–350 (median 106), and the example descriptions.
- **`check`** (last step of `hierarchy.sub`; [check.py](src/decision_rag/check.py)): a quick retrieval check of the trees with e5 in place of the decision model, on the 500 test questions. The paper never evaluates its tree directly, so this is our own sanity check:
  - *centroid recall@b*: the gold page's cluster is in the top b% of clusters by similarity to the cluster centroids. Low values mean the grouping itself scatters questions away from their pages.
  - *description recall@b*: the same, ranked by the descriptions the decision model reads. A big drop from centroid recall means the descriptions lose information.
  - *flat vs tree*: gold page in e5's top 30 over all pages, against only inside the top 15% of clusters. Close values mean pruning clusters loses little, as the paper found with Jev (86.2 vs 84.5 R@10).
  - Seeds should agree within a few points; the worst-routed questions show what the misses look like.
  - e5 is much weaker than the decision model, so these are floors for comparing seeds and description versions, not predictions of the final scores.

**If vLLM fails** to install or start, descriptions fall back to transformers automatically (slower). If torch can't see the GPU because the driver is too old, rebuild the environment without vLLM:
```bash
rm -rf ~/scratch/decision_rag/.venv
sbatch --wrap 'DRAG_VLLM=0 TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash setup.sh' --partition=lil-interns --cpus-per-task=8 --mem=16G --time=01:00:00 --output=logs/drag-setup-%j.out
```

## Decision models (`src/decision_rag/deciders/`)

The navigator talks to the decision model only through `DecisionModel` ([base.py](src/decision_rag/deciders/base.py)), so pplx, Jev or another model can be swapped by changing `decider.backend` in `config.yaml`:

- `binary(requests)`: P(yes) for every candidate of every request. A request is the query, the candidates (label such as "Page 12", text, parent heading) and a question template such as "Is the information … on {label}?".
- `choice(requests)`: probabilities over the options of each multiple-choice request (the final rerank).
- Each call returns its usage (requests, questions, tokens, seconds, cost), logged the same way for every model.
- The navigator never writes prompts; each backend renders requests in its model's format (`render()` gives the shared layout: query, then candidates under their parent headings).

| Backend | Status |
|---|---|
| `pplx` | pplx-decider-v1.2 (27B) or pplx-decider-flash-v1.3 (4B; `slurm/navigate-flash.sub`) through `decision_models/pplx/scorer.py`: `fast` or `forked` scoring, FP8 or bf16; multiple choice uses the model's own `choice` questions. `mode: isolated` (Flash only) runs the checkpoint's own package instead (`Decider(mode="isolated", fast=True)`; we raise `max_length` to 65,536 and split requests by `key_budget`, since its attention copies the state's keys per question): the no-shortcuts baseline. `mode: isolated-fast` is the same computation with those copies replaced by two attentions merged by log-sum-exp (`decision_models/pplx/iso_merged.py`, exact; checked against the copies on the GPU at startup), so no split is needed |
| `jev` | Stub, to write once we have API access ([jev.py](src/decision_rag/deciders/jev.py) lists what it must do) |
| `fake` | Keyword overlap, for CPU tests of the navigator |

## Layout

```
config.yaml                 settings
env.sh                      DRAG_DIR, HF_HOME
setup.sh                    Python environment
src/decision_rag/data.py    download, pages, paragraphs, first sentences, test sample, loaders
src/decision_rag/hierarchy.py  e5 embeddings, k-means, typical titles
src/decision_rag/describe.py   Qwen3-8B descriptions, tree.json
src/decision_rag/check.py      quick e5 routing check of the trees
src/decision_rag/deciders/     decision-model interface and backends (pplx, jev stub, fake)
scripts/prepare_data.py     step 1
scripts/build_hierarchy.py  step 2 (--steps embed,kmeans,describe,check --seeds 0,1,2)
slurm/prepare.sub, slurm/hierarchy.sub
splits/nq_test500.txt       the committed test sample (written by step 1)
```
