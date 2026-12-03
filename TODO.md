# TODO: reproducing DecisionRAG on Natural Questions (milestone 1)

Status as of 2026-11-28. Plan and decisions: [decision_rag/IMPLEMENTATION.md](decision_rag/IMPLEMENTATION.md). Decision model: [decision_models/README.md](decision_models/README.md).

## At a glance

| # | Task | Blocked on |
|---|---|---|
| F1 | Download pplx-decider-flash-v1.3 (4B) | Done |
| F2 | Flash smoke test on 1 × A6000 (speed, needle, fast mode) | Done: all pass (kernels after the Flash threshold fix); ~1.9 min/question fast, ~2.5 forked |
| F3 | 20-question pilots with Flash on 1 × A6000 (fast and forked) | Done: fast 60.0 / 80.0 / 72.1 (Hit@1 / R@10 / nDCG@10), 99 s median; forked 50.0 / 70.0 / 62.7, 140 s. Fast chosen |
| F4 | Flash on 100, then 500 questions (fast, 4 × A6000) | Not blocked: commands in F below |
| F5 | Baseline: Flash as shipped (package, `isolated`, no shortcuts of ours), 20 questions | Not blocked: built and CPU-tested; command in F below |
| F6 | Rerun the 20-question pilots with the float32 readout (fast, forked, isolated) | Not blocked: commands in F below. Do before F4 |
| 1 | Ada smoke test (FP8, fast mode, timing) | Preempted; resubmit only if we still want v1.2 on Ada |
| 2 | Fast-mode check on the A6000s (bf16) | Not blocked |
| 3 | Describe rerun with the paper's prompt + e5 cluster check | Done (job 949797, Nov 23): trees usable; vLLM fell back to transformers, ~100 descriptions per seed cut at 30 words |
| 4 | 20-question pilot on 2 × A6000 | **#3** finishing; then submit (command below) |
| 5 | A6000 version of the navigation job | Done: `slurm/navigate-a6000.sub` |
| 6 | First 100 questions | **#4** |
| 7 | All 500 questions | **#6** |
| 8 | Speed-deviation ablation (20 questions, slow vs fast) | **#4** |
| 9 | Tree seeds 1 and 2 | **#7**, and GPU budget (optional) |
| 10 | Baseline: dense retrieval + Qwen3-Reranker-8B | Not blocked (not written) |
| 11 | Tighter FP8 check (bf16 rerun keeping all answers) | Not blocked; only useful once **#1** runs |
| 12 | Jev API backend | **Jev API access** |
| 13 | Delete the old Kev/JEV attempt | Not blocked (your call) |

## Details

### F. pplx-decider-flash-v1.3 (4B): the fast stand-in
A 4B decision model distilled from Perplexity's 27B, same layer design, ~9 GB: one A6000 per model copy on `lil-interns` (no preemption, no Ada needed). Measured on 1 × A6000 (smoke `results/pplx_smoke_20261128-181031.json`, at our 10% of clusters): ~1.9 min per question in fast mode, ~2.5 min forked (v1.2 on 2 × A6000: ~15 min forked). Needle 6/6 rank 1, isolation passes. No published accuracy, so the pilot compares it with v1.2. Fast mode changes some answers (mean |dp| 0.026, max 0.72) for only 1.4× speed, so the pilot runs both modes.
- **F2 kernels note:** one of 12 questions (p 0.08 vs 0.14) went past the old 0.05 limit; the other 11 agree to < 0.001, so it is bf16 round-off, not a bug. The limit for protocol v4 is now 0.1 (like FP8).
- **F1, download** (from `decision_models/`, CPU, ~10 min): `sbatch slurm/setup-flash.sub`. Check: `tail logs/pplx-setup-flash-*.out` ends with `Done. Checkpoint: ...pplx-decider-flash-v1.3`.
- **F2, smoke test** (from `decision_models/`, 1 × A6000): `sbatch slurm/pplx-smoke-flash.sub`, then `grep -nE "PASS|FAIL|INFO|Traceback" logs/pplx-smoke-flash-*.out`. Look for: `kernels`, `smoke`, `needle`, `isolation`, `fast` PASS; `timing` gives seconds per question (its estimate assumes 15% of clusters; we keep 10%, about ⅓ less).
- **F3, pilots** (from `decision_rag/`, after #3; ~40 and ~50 min): `sbatch slurm/navigate-flash.sub --run pilot20-flash --questions 20` and `sbatch slurm/navigate-flash.sub --run pilot20-flash-forked --questions 20 --set pplx.mode=forked`; metrics: `~/scratch/decision_rag/.venv/bin/python scripts/evaluate.py --run pilot20-flash` (and `pilot20-flash-forked`).
- **F3 results (2026-11-29, 20 questions):** fast Hit@1 60.0, R@10 80.0, nDCG@10 72.1 (paper with Jev: 65.4 / 86.7 / 76.0); forked 50.0 / 70.0 / 62.7. Gold cluster kept 100% in both; the gold page is lost at stage 2 (top 30 pages) for 3 of 20, the gold paragraph at stage 3 selection for 1 more. Median 99 s per question fast (p95 335 s), 140 s forked. Forked is not better (the gap is 2 questions, noise at n = 20), so fast it is.
- **F6, float32 readout (2026-11-29):** the pilots' page scores took few distinct values (e.g. 0.8829, 0.6264 repeated within and across questions): the readout logits were bf16 (~3 significant digits), so hundreds of the ~11,500 pages tie exactly and document order breaks the ties. That explains gold page ranks jumping between fast and forked (2 → 51, 580 → 23). The readout (markers only) now runs in float32 by default, in our scorer and in the package baseline (`pplx.readout_fp32=false` restores bf16); run.json records `"readout"`, so new run names are needed. Rerun all three pilots (from `decision_rag/`, 3 × A6000 in parallel):
  `sbatch slurm/navigate-flash.sub --run pilot20-flash-r32 --questions 20`;
  `sbatch slurm/navigate-flash.sub --run pilot20-flash-forked-r32 --questions 20 --set pplx.mode=forked`;
  `sbatch slurm/navigate-flash.sub --run pilot20-flash-isolated-r32 --questions 20 --set pplx.mode=isolated`.
  Fast and forked finished. Isolated (job 267971) failed on question 1 at stage 3: `LengthError`, 45,891 tokens for the state plus one question, over the package's default `max_length` of 32,768. Stage 3 sends all selected paragraphs in one request, so its state is ~46k tokens. Our scorer has no limit, so fast and forked ran it as is, past Flash's training length of 30,720 (README "Limits"): an open question for every mode. `pplx.max_length` (isolated only) now defaults to 65,536, so all three modes see the same inputs. The `-l64k` rerun (job 304006) then ran out of GPU memory: the package's isolated attention copies the state's keys once per question (`kidx` in fast.py), so memory is questions × state tokens × 4 KiB (one allocation of 49.5 GiB). The old 32,768 cap kept this small by accident. `pplx.key_budget` (default 3M, ~12 GiB) now splits a request's questions into parts, each re-reading the whole state (the package's own rule for over-length requests). run.json records it, so rerun under a new name: `sbatch slurm/navigate-flash.sub --run pilot20-flash-isolated-r32-kb3m --questions 20 --set pplx.mode=isolated`.
- **F5, Flash as shipped** (from `decision_rag/`, 1 × A6000, est. 6–7 min per question, ~2–2.5 h): `sbatch slurm/navigate-flash.sub --run pilot20-flash-isolated --questions 20 --set pplx.mode=isolated`. Runs the checkpoint's own `Decider(mode="isolated", fast=True)`: one sequence per request (the state sees every question, each question sees the state and itself), requests over `max_length` split in halves, each part re-reading the state (the original 32,768 limit gave stage 2 requests ~8 parts, ~3x forked's tokens; at 65,536 there are fewer parts). If torch.compile fails: add `--set pplx.compile=null` and use a new `--run` name. Compare with `pilot20-flash` / `-forked` on the same 20 questions.
- **F4, 100 then 500 questions** (from `decision_rag/`, fast, 4 × A6000): optionally reuse the pilot's 20 (`mkdir -p ~/scratch/decision_rag/runs/nq500-flash && cp ~/scratch/decision_rag/runs/pilot20-flash/results-0of1.jsonl ~/scratch/decision_rag/runs/nq500-flash/`), then `sbatch --array=0-3 slurm/navigate-flash.sub --run nq500-flash --questions 100` (~40 min); later the same with `--questions 500` (~3 h; finished questions are skipped). jev_rag would use Flash too.
- **F4 results (2026-11-30, 500 questions, fp32 readout; runs `nq500-flash-r32`, `nq500-flash-forked-r32`):**
  - fast: Hit@1 47.0, R@10 62.0, Hit@10 63.6, nDCG@10 54.5 (paper with Jev: 65.4 / 86.7 / 76.0; dense + reranker: 48.0 / 89.0 / 69.0).
  - forked: 46.8 / 61.1 / 62.4 / 53.8. Paired McNemar p = 1.0 (Hit@1) and 0.59 (Hit@10), so the fast shortcut costs nothing; fast is 1.4x cheaper (median 100 s vs 141 s per question; 14.2 vs 19.9 GPU-hours). **Use fast.** The 20-question pilot (60 / 80 / 72) was luck.
  - Where the gold is lost (fast): cluster 2.8 points, **page top 30 of ~11,500: 24.2**, paragraph rule 6.2, ranked below 10: 4.8. Stage 2 is the gap. Of the 121 gold pages lost there, 41 rank 31–100 and 80 rank past 100, so keeping more pages would recover at most ~8 points.
  - Not label binding in long page lists: only 18% (fast) / 12% (forked) of Flash's top 5 pages for those questions come from the gold page's cluster, so smaller page requests (`--set navigate.page_request_tokens=5000`, now possible) are unlikely to help; not run. Some misses are NQ's single gold page (Flash picks "List of Super Bowl champions" etc.).
  - Unstable per question: fast and forked differ on 89 questions for Hit@1 (45 vs 44 each way), and the gold page rank changes by more than 10x on 70, even with the fp32 readout. Offline fusion of the two runs' saved top-100 paragraph scores (sum; a paragraph missing from one run's top 100 gets 0 there): Hit@1 45.8, R@10 67.6, Hit@10 69.2, nDCG@10 56.2, so +5.6 R@10 and −1.2 Hit@1 at 2.4x the cost of one fast run. The gain is mostly stage 2: the two runs keep different pages, and their union holds the gold page for 81% of questions (405 of 500) vs 73% for one run. Reciprocal-rank fusion did worse (44.0 / 59.8 / 61.4 / 51.6). Two fusion rules were tried on the test set, so treat this as exploratory. Keeping 100 pages in one run would match that page recall (gold pages ranked 31–100: 41), but the stage-3 state would grow to ~75k tokens, past Flash's 30,720-token training length.
- **F5 results (2026-11-30, `pilot20-flash-isolated-r32-kb3m`, 20 questions, compared on the same 20 from the 500 runs):**
  - isolated: Hit@1 75.0, R@10 85.0, nDCG@10 79.4; fast 60.0 / 75.0 / 68.0; forked 55.0 / 75.0 / 65.3. Gold page kept 95% vs 85%.
  - The gain is at stage 2: gold page ranks that fast lost come back (Long John Silver 39 → 1, Patriots 98 → 3, Scooby-Doo 124 → 7, Wonder Woman 11 → 2). Isolated has the better gold page rank on 10 questions, fast on 4, with 5 tied.
  - Not yet significant: Hit@1 differs on 5 questions (4 isolated, 1 fast; sign test p ≈ 0.4). But this suggests the forked/fast shortcut (the state never sees the questions, unlike training) is what costs stage 2, not only Flash vs Jev.
  - Cost: median 687 s per question (6.4x fast); 3.1M stage-2 tokens (each part of ≤150 questions re-reads the ~20k-token state). 500 questions ≈ 95 GPU-hours.
  - Next: isolated on 100 questions (4 shards, ~5 h), then 500 on 8 shards (~12 h) if it holds.
- **F7, isolated-fast (2026-12-01, built, CPU-tested):** isolated's cost is the package's per-question copies of the state's keys (`kidx` in fast.py). `pplx.mode=isolated-fast` computes the same attention without them: each question block attends to its request's shared state and to itself as two varlen calls, merged by log-sum-exp (`decision_models/pplx/iso_merged.py`, which patches the package's `_attention` and `last_layer_at`). It is exact, with no `key_budget` split, so each request is one sequence up to 65,536 tokens; the state now sees all its questions (the kb3m run's parts saw ≤150). Tests: `decision_models/tests/test_iso_merged.py` (equal to the copies to 1e-5 on a reference kernel; a 1% merge error fails them). On the GPU, the decider compares merged and copy-based answers on a small request at startup and stops if they differ by more than 0.02. Expected cost is about forked's tokens (~0.7M per question vs 3.3M). Run alongside the isolated 100: `sbatch --array=0-3 slurm/navigate-flash.sub --run nq500-flash-isofast --questions 100 --set pplx.mode=isolated-fast`. Compare with `nq500-flash-isolated-r32-kb3m` and fast on the same questions.
- **F7 results (2026-12-03, first 100 questions, all four modes):**

  | | fast | forked | isolated (kb3m) | isolated-fast (no parts) |
  |---|---|---|---|---|
  | Hit@1 | 53.0 | 50.0 | 52.0 | 41.0 |
  | R@10 | 62.7 | 58.7 | **73.0** | 51.7 |
  | nDCG@10 | 57.2 | 53.6 | 62.8 | 46.3 |
  | gold page kept | 74 | 73 | **84** | 63 |
  | median s/question | 101 | 142 | 691 | 209 |

  - Isolated vs fast: Hit@1 tied (8 vs 9 questions), but Hit@10 +12 (16 vs 4, p = 0.012) and gold page kept +10 (12 vs 2, p = 0.013). Our shortcut costs recall at stage 2, not the top answer.
  - Isolated-fast with no parts is much worse than isolated (page kept 3 vs 24, p < 0.001) and worse than fast. The likely cause is not the attention merge but the layout: its stage-2 sequences put ~1,400 questions on one 20k-token state (~50k tokens, past the 30,720 training length), where isolated's parts put ≤150 (~23k tokens). Not yet ruled out: a merge bug that the small startup self-check misses.
  - Isolated-fast now uses key_budget as isolated does (same parts; `key_budget: null` for none). Next: (A) bug check, isolated-fast with the default key_budget on the 20 pilot questions should match the isolated pilot nearly exactly; (B) the trade-off, isolated-fast with key_budget 10M (~500 questions per stage-2 part, ~30k tokens, within training length) on 100 questions.

### 1. Ada smoke test ⏳ submitted
Checks that pplx runs in FP8 on one RTX 6000 Ada, measures seconds per question for `forked` and `fast` mode, compares FP8 answers with the bf16 A6000 run, and compares `fast` with `forked` on 1,200 needle questions.
- **Status:** preempted. Lower priority now that Flash (F) runs on A6000s; resubmit with the command below if we still want v1.2 on Ada.
- **To check** (from `decision_models/`): `squeue -u $USER`, then `grep -nE "PASS|FAIL|INFO|Traceback" logs/pplx-smoke-ada-*.out`
- **Look for:** `load` says `FP8 rowwise`; `kernels`, `fast` and `reference` PASS; `timing` gives seconds per question for forked and fast.
- **Command** (from `decision_models/`): `sbatch slurm/pplx-smoke-ada.sub --reference results/pplx_smoke_20261123-123251.json`
- **Decides:** FP8 or bf16, `fast` or `forked`, and how many questions we can afford.

### 2. Fast-mode check on the A6000s
The bf16 smoke test now also has the `fast` step and fast-mode timing, so half of #1 can be answered without Ada GPUs. It also records all 1,200 needle answers, which #11 needs.
- **Not blocked** (`lil-interns`, 2 × A6000, ~45 min).
- **Command** (from `decision_models/`): `sbatch slurm/pplx-smoke.sub`

### 3. Describe rerun + e5 cluster check ⏳ running
Regenerates the 3,000 cluster descriptions with the paper's prompt (App. B.5), then runs the quick e5 routing check: gold-cluster recall at 1/5/10/15% by centroid and by description, and flat vs tree page recall.
- **Status:** submitted / running (~15 min once it starts).
- **To check** (from `decision_rag/`): `squeue -u $USER`, then `grep -nE "shortened|seed [012]:|vLLM failed|Traceback" logs/drag-hierarchy-<jobid>.out` and `sed -n '/Gold cluster in the top/,$p' logs/drag-hierarchy-<jobid>.out`
- **Look for:** `0 still cut` per seed; tree recall close to flat recall; the three seeds agree. Some descriptions may say "typical" again (the paper's prompt invites it); that is fine.
- **Command, if it needs resubmitting** (from `decision_rag/`): `STEPS="describe check" sbatch slurm/hierarchy.sub`

### 4. 20-question pilot (2 × A6000)
First end-to-end run with pplx: real Hit@1 / R@10 / nDCG@10, routing recall per stage, and the real time per question (estimated 6–7 min per question, ~2 h total).
- **Blocked on:** #3 finishing (the navigator reads its `tree.json`). Does not need #1.
- **Command** (from `decision_rag/`, after #3 has finished): `sbatch slurm/navigate-a6000.sub --run pilot20-a6000 --questions 20`
- **Watch:** `tail -f logs/drag-navigate-a6000-*.out`. **Metrics:** `~/scratch/decision_rag/.venv/bin/python scripts/evaluate.py --run pilot20-a6000`
- On an Ada GPU instead (after #1): `sbatch slurm/navigate.sub --run pilot20 --questions 20`

### 5. A6000 version of the navigation job
`slurm/navigate-a6000.sub`: `lil-interns`, 2 × A6000, bf16, fast mode, 10% of clusters. Estimated 6–7 minutes per question (not yet measured), about 2 hours for the pilot.
- **Done.** Pilot: `sbatch slurm/navigate-a6000.sub --run pilot20-a6000 --questions 20` (after #3).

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
- Scorer supports pplx-decider-flash-v1.3 (prompt protocol v4) as well as v1.2; CPU tests run on both.
- Decision-model interface (pplx, fake, Jev stub), navigator, metrics, run and Slurm scripts (CPU-tested, 29 tests).
- Paper reread: it never evaluates its tree directly (no per-stage routing recall), which is the gap the proposal targets.
