# TODO: reproducing DecisionRAG on Natural Questions (milestone 1)

Status as of 2026-11-23. Plan and decisions: [decision_rag/IMPLEMENTATION.md](decision_rag/IMPLEMENTATION.md). Decision model: [decision_models/README.md](decision_models/README.md).

## At a glance

| # | Task | Blocked on |
|---|---|---|
| 1 | Ada smoke test (FP8, fast mode, timing) | **Ada GPUs** in `default_partition` (no resources yet) |
| 2 | Fast-mode check on the A6000s (bf16) | Not blocked |
| 3 | Describe rerun with the paper's prompt + e5 cluster check | Not blocked (submit, or wait if already queued) |
| 4 | 20-question pilot | **#3** (needs the new `tree.json`); settings from **#1** (or **#5**) |
| 5 | A6000 version of the navigation job | Not blocked (not written) |
| 6 | First 100 questions | **#4** |
| 7 | All 500 questions | **#6** |
| 8 | Speed-deviation ablation (20 questions, slow vs fast) | **#4** |
| 9 | Tree seeds 1 and 2 | **#7**, and GPU budget (optional) |
| 10 | Baseline: dense retrieval + Qwen3-Reranker-8B | Not blocked (not written) |
| 11 | Tighter FP8 check (bf16 rerun keeping all answers) | Not blocked; only useful once **#1** runs |
| 12 | Jev API backend | **Jev API access** |
| 13 | Delete the old Kev/JEV attempt | Not blocked (your call) |

## Details

### 1. Ada smoke test
Checks that pplx runs in FP8 on one RTX 6000 Ada, measures seconds per question for `forked` and `fast` mode, compares FP8 answers with the bf16 A6000 run, and compares `fast` with `forked` on 1,200 needle questions.
- **Blocked on:** Ada GPUs in `default_partition`.
- **Command** (from `decision_models/`): `sbatch slurm/pplx-smoke-ada.sub --reference results/pplx_smoke_20261123-123251.json`
- **Decides:** FP8 or bf16, `fast` or `forked`, and how many questions we can afford.

### 2. Fast-mode check on the A6000s
The bf16 smoke test now also has the `fast` step and fast-mode timing, so half of #1 can be answered without Ada GPUs. It also records all 1,200 needle answers, which #11 needs.
- **Not blocked** (`lil-interns`, 2 × A6000, ~45 min).
- **Command** (from `decision_models/`): `sbatch slurm/pplx-smoke.sub`

### 3. Describe rerun + e5 cluster check
Regenerates the 3,000 cluster descriptions with the paper's prompt (App. B.5), then runs the quick e5 routing check: gold-cluster recall at 1/5/10/15% by centroid and by description, and flat vs tree page recall.
- **Not blocked.** Skip if already submitted after the last `git pull`.
- **Command** (from `decision_rag/`): `STEPS="describe check" sbatch slurm/hierarchy.sub`
- **Check:** `0 still cut` per seed; tree recall close to flat recall; the three seeds agree.

### 4. 20-question pilot
First end-to-end run with pplx: real Hit@1 / R@10 / nDCG@10, routing recall per stage, and the real time per question.
- **Blocked on:** #3 (the navigator reads `tree.json`). Settings (FP8, fast mode) should be confirmed by #1 first; #5 removes the Ada dependency.
- **Command** (from `decision_rag/`): `sbatch slurm/navigate.sub --run pilot20 --questions 20`, then `$DRAG_DIR/.venv/bin/python scripts/evaluate.py --run pilot20`

### 5. A6000 version of the navigation job
`navigate.sub` asks for one Ada GPU. A copy for `lil-interns` with 2 × A6000 and `fp8: false` would let the pilot run now, at about twice the cost per question.
- **Not blocked.** About 15 minutes of work.

### 6. First 100 questions
Sharded over as many GPUs as are available (`sbatch --array=0-7 slurm/navigate.sub --run nq100 --questions 100`). The paper's cluster-budget numbers are on its first 100 questions.
- **Blocked on:** #4 (pilot works, time per question known) and GPU availability.

### 7. All 500 questions
The headline comparison with the paper (Hit@1 65.4, R@10 86.7, nDCG@10 76.0).
- **Blocked on:** #6.

### 8. Speed-deviation ablation
The same 20 questions with `forked` scoring and 15% of clusters, against `fast` and 10%: what the speed-ups cost end to end. Config change only.
- **Blocked on:** #4.

### 9. Tree seeds 1 and 2
How much the scores move from k-means randomness alone; useful for the proposal (a Jev-built tree must beat this spread).
- **Blocked on:** #7, and whether the GPU budget allows two more full runs. Optional.

### 10. Baseline: dense retrieval + Qwen3-Reranker-8B
The paper's comparison (48.0 / 89.0 / 69.0). Embed the 2.68M paragraphs, retrieve the top 100 per question, rerank with Qwen3-Reranker-8B. No decision model, so it can run on A6000s in parallel with everything else.
- **Not blocked.** Not written yet. (The paper's embedder for this baseline is still to check; the proposal lists Qwen3-Embedding-8B.)

### 11. Tighter FP8 check
The old bf16 results kept only ~20 answers, so #1's FP8-vs-bf16 comparison is coarse. After #2, rerun the comparison against #2's results file (1,200 answers).
- **Not blocked** once #2 has finished; only useful when #1 runs.

### 12. Jev API backend
Fill in `decision_rag/src/decision_rag/deciders/jev.py` (the file lists what it must do), then rerun #4–#7 with `decider.backend: jev`. This gives the numbers that are actually comparable to the paper, and the latency.
- **Blocked on:** Jev API access and its request format.

### 13. Delete the old Kev/JEV attempt
`decision_models/kev/`, `jev27b/`, `bench.py`, `clients.py`, `compare.py`, `slurm/kev.sub`, `slurm/jev27b.sub` are unused. `clients.py` may help with #12.
- **Not blocked.** Your call.

## Done
- DAPR NQ data, 500-question sample (`decision_rag/splits/nq_test500.txt`).
- e5 embeddings and k-means trees for seeds 0, 1, 2 (median cluster size 104 vs the paper's 106).
- pplx forked scoring, verified on 2 × A6000 (bf16): kernels, smoke, needle (6/6 rank 1) and isolation all pass.
- FP8, fast mode, MLP chunking and multiple choice in the pplx scorer (CPU-tested).
- Decision-model interface (pplx, fake, Jev stub), navigator, metrics, run and Slurm scripts (CPU-tested, 29 tests).
- Paper reread: it never evaluates its tree directly (no per-stage routing recall), which is the gap the proposal targets.
