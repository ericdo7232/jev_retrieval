# TODO

Tasks only. Results and findings: [decision_rag/RESULTS.md](decision_rag/RESULTS.md). Plans: [decision_rag/IMPLEMENTATION.md](decision_rag/IMPLEMENTATION.md) (milestone 1), [jev_rag/IMPLEMENTATION.md](jev_rag/IMPLEMENTATION.md) (milestone 2). Decision models: [decision_models/README.md](decision_models/README.md).

Status as of 2026-12-03.

## Milestone 2: jev_rag (first pass)

| # | Task | Status |
|---|---|---|
| J1 | Pilot data: NQ train splits (dev, tune_fit, tune_confirm, build) and 10k pilot pages | Built; run it (CPU) |
| J2 | Smoke build: 1,000 random pages, r = 50 (first GPU run of the builder) | Built; run it (1 × A6000) |
| J3 | Pilot build on the 10k pages | Ran (`pilot10k`) |
| J4 | Embedding baseline for a built tree | Built; after J2 or J3 (CPU) |
| J5 | Routing evaluation (both trees × Flash and e5 routing, gold-category recall at k) | Ran on `pilot10k`; results in [jev_rag/PILOT_V2.md](jev_rag/PILOT_V2.md) ("What version 1 showed") |
| J5b | Pilot version 2: ablations for centroid quality and cluster sizes (v2a refinement, ran; v2b refinement with the common prompt; v2c mini-batch growth; v2d LM descriptions on both trees, structure only), one level. Plan and commands: [jev_rag/PILOT_V2.md](jev_rag/PILOT_V2.md) | Done: v2a, v2b, v2c, v2d-0 ran; conclusion in PILOT_V2.md. v2d: deprioritized |
| J5b2 | Post-membership cleanup: cleanup (`cleanup_min_size: 5`) checks sizes before the final membership pass, so categories can end below 5 (v2c ended with 12 under 5, ~0.5% of pages). After the final membership, drop categories under the minimum and let their pages choose again among the rest; repeat until none remain (one membership call per pass) | Built (`build.final_cleanup_passes: 3`, on by default; 0 = old behaviour). Applies to new builds (v3); existing runs unchanged |
| J5c | Version 3: split oversized categories a level down (per-level settings, two-level routing, matched k-means tree). Plan and commands: [jev_rag/PILOT_V3.md](jev_rag/PILOT_V3.md) | split and split2 ran on `pilot10k`; results in [jev_rag/PILOT_V3.md](jev_rag/PILOT_V3.md). Check on split2 ran: against k-means with as many leaves, jev_split2 ties at 1–2% and wins at 5–10% (Flash); e5-centroid on k-means beats Flash on every tree (PILOT_V3.md, "Checks on split2"). Held-out questions: later, after more in-sample work |
| J5c2 | More titles: relabel trees with 15 exemplars per category and re-route with Flash, to test whether Flash's gap to e5-centroid is what it sees (PILOT_V3.md, "More titles") | Ran: +2 to +5 points for Flash on k-means trees, ~0 on jev; with 15 titles on both, jev_split2 loses to matched k-means at 1–2%, ties at 5%, wins at 10%; Flash still 5–8 points below e5-centroid |
| J5d | Recursive splitting: split again any leaf still over max_leaf (split2 left US History 367, Drama 339, Can't Get You Out of My Head 300), until none remain, so the tree becomes a real hierarchy rather than a fixed two levels; routing multiplies P down the path. Cheaper side check: `--floor-ratio 1.0` (no merging among children) | Ran as `jev_split2r` (309 leaves, depth 4): +2.3 / +0.8 over split2 at 1 / 2% (significant), 0 at 5–10%; vs k-means with 309 leaves unchanged (tie at 1–2%, jev better at 5–10%, Flash). Optional next: `--max-leaf 100` (PILOT_V3.md, "Recursive splitting") |
| J5e | Better pivots than 200 random ones. Random pivots land in proportion to density: big topics (music, film) get many pivots that merge away, rare topics get none and their pages fall into broad catch-all categories. Both ideas use Flash's "None of these" probability as the distance. **First a check:** does P(None) carry signal? For pages of the largest vs the tightest categories, compare P(None) against the other pivots (from the saved build calls if they hold "None" answers, else one short GPU job). Flash rarely picks "None" when asked for the most similar (IMPLEMENTATION.md), so this can fail. Then: **(a) k-means++-style seeding** (the proposal's option): start with a few random pivots; in rounds of ~20, a sample of pages picks among the current pivots plus "None", and new pivots are drawn in proportion to P(None) (pages the current pivots do not cover), until r = 200; everything after seeding unchanged. Preferred: changes only where pivots start. **(b) Leader algorithm** ("if it does not fit, make a new cluster"): pages in turn (or in batches) pick among the current clusters or "None"; P(None) over a threshold starts a new cluster. Order-dependent and threshold-sensitive, and close to v2c, which made fewer, larger clusters. Compare with v1 on the same table (equal pages read, matched k-means). Caveat: v2b showed uneven sizes come from near-ties in the membership question, which seeding does not touch; seeding targets coverage. After J5c2 (if Flash's routing is the bottleneck, a better tree will not close it) | (a) ran as `pilot10k-pp`: P(None) carries signal, but the tree has fewer, larger categories and is worse than v1 at every budget (PILOT_V3.md, "k-means++ seeding"). Dropped. (b) not built; deprioritized (it targets coverage the same way) |
| J5f | Parent-aware child prompts: in child splits, the parent's label opens every header and the questions ask about what is left beyond the shared topic, so children are described by what separates them (split2r's cores kept the parent's label). Variant: bar the parent's label pages from child labels. Against split2 and matched k-means (PILOT_V3.md, "Parent-aware child prompts") | Ran: worse than split2 at every budget (Flash 32.9 / 53.1 / 70.5 / 82.5 vs 40.1 / 55.4 / 74.7 / 84.5); fewer children, bigger cores (77% vs 60%); barring removed the parent's pivot from cores (0/19) but not the cores. Dropped. Open: does the core form at assign or at membership (CPU, from calls_split2.jsonl) |
| J5g | Bigger pilot: 30k pages (the 10k pilot + 20k random pages, same dev questions), root + recursive split2 + matched k-means, to steady the 1–2% comparisons and test a realistic gold share (PILOT_V3.md, "Bigger pilot") | Ran 2026-12-14 (`pilot30k`, `pilot30k-pp`); outcome in PILOT_V3.md, "Results on 30k". Open: lower max_leaf from split2r (`--max-leaf 300`) and/or a coarser child fan-out |
| J5h | Final membership fixes, simulated from the logged calls (CPU, e5 routing): no overlap (single-membership ablation), merged groups as children (membership adds overlap only), hub correction (p / child's mean p), sampled membership (seeds 0–2) instead of argmax. No capacity limits (PILOT_V3.md, "Final membership fixes") | Done 2026-12-15 (e5 routing; RESULTS.md, "Final membership fixes"). Open: Flash routing of the variants |
| J5i | Membership mode 2 (proposal, "Deciding membership"; IMPLEMENTATION.md, "Membership mode 2 with dataset questions"): place pages by routing questions about them instead of "which category does this page belong to?", so a page sits where Flash routes its questions. Test: keep split2r's children and labels, redo only the final membership: Qwen3-8B writes ~3 questions per page (NQ's build split covers few of the 30k pages, and LLM-written questions avoid build/dev leakage), each routed by Flash with the route_choice question; a page joins the children its questions pick (up to m). Compare with split2r and k-means root100 matched (Flash, equal pages read). Open: whether question routing also falls to the broad label | Not built (only `nq_build.jsonl` exists, from step 1). After J5h's results |
| J5j | Option B with Qwen's labels and no re-choice (PILOT_V3.md, "Qwen labels, no re-choice"): in split2t the Qwen subcategories only seed the first grouping, then exemplar-page labels and a free re-choice bring the core back, and the next level's proposals anchor on the child's pivot page. Simulated on CPU from split2t's logged first step: children = the proposed subcategories with their text as labels, first-step placement final (None pages to their best subcategory), dropoff overlap or none; and topics_exemplars, the same partition labelled by e5-central exemplar pages (a CPU stand-in for Flash's represent step) (two label channels: Qwen text only for partitioning, Flash routes on pages). Compare with jev_split2t as built and k-means root100 matched (Flash, equal pages read). If it works: a better proposer prompt (a partition; no exemplar page as the category's name) and the parser fix for the " - … \| …" format, then a real multi-level build | Agreed 2026-12-15: `scripts/topic_sim.py`, `slurm/topicsim.sub`; commands in PILOT_V3.md |
| J5k | Qwen labels, two channels, full build (PILOT_V3.md, "Qwen labels, two channels"): every category has a Qwen label (root: Qwen's one-sentence description from typical titles; children: the subcategory text) that only the proposer reads, and an exemplar-page label (picked by Flash's represent step over the child's own pages, as every jev label) that only Flash routes on. Each split: Qwen proposes from the Qwen label with the partition prompt, Flash's first placement is final (None to best subcategory, dropoff overlap, small subcategories dropped), no merge or re-choice; a guard rejects splits with None > 50%, < 2 children or one child > 80% (left a leaf, re-proposed at the next level). Parser fix for " \| "-separated items. Two levels on pilot30k-pp (split2q, split2q2) vs split2t / split2t2, split2r, the J5j simulation and k-means root100 matched | Agreed 2026-12-15: built (`propose_topics.py --qwen-labels`, `split_tree.py --topics-final`); commands in PILOT_V3.md |
| J5l | Other (PILOT_V3.md, "Other"): in the J5k build, pages whose top choice is "None" form one more child, Other (Flash-picked exemplars; Qwen label "<parent>, that fit none of: …"), instead of going to their best subcategory. Build the hierarchy the way it is routed, and let the next level split the leftovers on their own. None > 50% guard dropped, largest-child guard kept. Simulated at level 1 (`topics_other` vs `topics_exemplars`); full build split2qo / split2qo2 (level 1 with split2q's proposals) vs split2q / split2q2 and k-means root100 matched | Agreed 2026-12-15: built (`split_tree.py --topics-other`, `topic_sim.py` variant); commands in PILOT_V3.md |
| J6 | Set the merge threshold τ from the stored separability tests | After J3 |
| J7 | Ablations: stability of the build's choices, trained layout, 27B check | After J5 |
| J8 | Idea, not built: cheap embedding-based diagnostics after a build (size balance, coherence vs random, near-duplicate categories), as a sanity gate before routing. Not for picking hyperparameters: that would favour k-means-like trees | Optional |

- **J1** (from `jev_rag/`): `sbatch slurm/prepare.sub`, then `tail -60 logs/jev-prepare-*.out`. Writes `jev_rag/splits/` (four `nq_<split>.jsonl`, `pilot_pages.txt`, `stats.json`).
- **J2** (from `jev_rag/`): `sbatch slurm/build-flash.sub --run smoke1k --random 1000 --set build.r=50 --set build.merge.min_clusters=10`, then `tail -40 logs/jev-build-flash-*.out`.
- **J3** (from `jev_rag/`): `sbatch slurm/build-flash.sub --run pilot10k --pages splits/pilot_pages.txt`.
- **J4** (from `jev_rag/`): `sbatch slurm/baseline.sub --run <run>`, and again with `--hard` for plain k-means.
- **J5b** (from `jev_rag/`): commands for v2b and v2c in [jev_rag/PILOT_V2.md](jev_rag/PILOT_V2.md) ("Commands"). v2a ran as `pilot10k-v2`.
- **J5** (from `jev_rag/`, after J4): `sbatch slurm/route-e5.sub --run <run> --tree jev` and `--tree embedding` (CPU, minutes); `sbatch slurm/route-flash.sub --run <run> --tree jev` and `--tree embedding` (multiple choice, the main router, ~10 min each); optionally the same with `--method binary` (the yes/no check, ~75 min each). Submit the embedding-tree jobs only after J4 has finished (or use `--dependency=afterok:<baseline jobid>`). Table: `python scripts/route.py --run <run> --table`.

## Milestone 1: DecisionRAG reproduction (open)

| # | Task | Status |
|---|---|---|
| A | Isolated-fast bug check: with isolated's parts (default `key_budget`) on the 20 pilot questions, it should reproduce the isolated pilot | Ran (job 521230, all shards completed); compare with the isolated pilot. The GPU self-check passed (max difference 0.0025) |
| B | Isolated-fast with 5k-token page requests and no parts (stays within Flash's training length), 100 questions | 52/100 done (job 521248); 3 shards failed when the shared home disk filled. Resubmit the same command once there is space (finished questions are skipped) |
| C | Copy the small result files off scratch into `decision_rag/results/` | Not blocked |
| 9 | Tree seeds 1 and 2: how much k-means randomness alone moves the scores | Optional, GPU budget |
| 10 | Baseline: dense retrieval + Qwen3-Reranker-8B, run by us | Not written |
| 12 | Jev API backend, then rerun the 500 questions | Jev API access |
| 14 | 27B pplx-decider-v1.2 end to end (~15 min per question on 2 × A6000) | Planned as jev_rag's 27B check; optional here |
| 1, 2, 11 | v1.2 on Ada (FP8), A6000 fast-mode check, tighter FP8 check | Low priority since Flash; resubmit only if v1.2 is needed |
| 13 | Delete the old Kev/JEV attempt | Your call |

- **A** (from `decision_rag/`): `sbatch --array=0-3 slurm/navigate-flash.sub --run pilot20-flash-isofast-kb3m --questions 20 --set pplx.mode=isolated-fast`
- **B** (from `decision_rag/`): `sbatch --array=0-3 slurm/navigate-flash.sub --run nq500-flash-isofast-p5k --questions 100 --set pplx.mode=isolated-fast --set pplx.key_budget=null --set navigate.page_request_tokens=5000`
- **C** (from `decision_rag/`, login node is fine):
  ```bash
  mkdir -p results
  for r in nq500-flash-r32 nq500-flash-forked-r32 nq500-flash-isolated-r32-kb3m nq500-flash-isofast pilot20-flash-isolated-r32-kb3m; do
    mkdir -p results/$r && cp $DRAG_DIR/runs/$r/{run.json,metrics.json,results-*.jsonl} results/$r/ 2>/dev/null
  done
  ```
- **Metrics per run:** `$DRAG_DIR/.venv/bin/python scripts/evaluate.py --run <run>` (from `decision_rag/`).
- **1** (from `decision_models/`): `sbatch slurm/pplx-smoke-ada.sub --reference results/pplx_smoke_20261123-123252.json`. **2**: `sbatch slurm/pplx-smoke.sub`.
- **10:** embed the 2.68M paragraphs, retrieve the top 100 per question, rerank with Qwen3-Reranker-8B; no decision model, so it can run on A6000s in parallel. The paper's embedder for this baseline is still to check (the proposal lists Qwen3-Embedding-8B).
- **12:** fill in `decision_rag/src/decision_rag/deciders/jev.py` (the file lists what it must do, including `choices()` for jev_rag).
- **13:** `decision_models/kev/`, `jev27b/`, `bench.py`, `clients.py`, `compare.py`, `slurm/kev.sub`, `slurm/jev27b.sub` are unused; `clients.py` may help with #12.

## Done

Milestone 1 (results in [decision_rag/RESULTS.md](decision_rag/RESULTS.md)):
- DAPR NQ data, 500-question sample (`decision_rag/splits/nq_test500.txt`); e5 embeddings and k-means trees for seeds 0, 1, 2; cluster descriptions rerun with the paper's prompt and the e5 cluster check (job 949797).
- pplx scorer: forked and fast scoring, FP8, multiple choice, shared-context multiple choice (`choices()`), float32 readout; protocol v3 (v1.2) and v4 (Flash v1.3); CPU-tested.
- pplx-decider-flash-v1.3: download, smoke test on 1 × A6000 (all pass after the protocol-v4 kernels threshold).
- Decider modes `isolated` (the package as shipped, with `max_length` and `key_budget`) and `isolated-fast` (`decision_models/pplx/iso_merged.py`, exact merge, GPU self-check at startup).
- Runs: 20-question pilots (fast, forked; bf16 and fp32 readout), 500 questions fast and forked, isolated pilot (20) and isolated on 100, isolated-fast (no parts) on 100; offline fusion.
- Decision-model interface (pplx, fake, Jev stub), navigator with `--set navigate.*`, metrics, run and Slurm scripts.

Milestone 2:
- Plan ([jev_rag/IMPLEMENTATION.md](jev_rag/IMPLEMENTATION.md)) and proposal updates (merge rule, cleanup, category format, mode 2 with dataset questions, splits).
- `SharedChoiceRequest` and `choices()` in the decider interface (pplx, fake, Jev stub notes).
- Tree builder for one level (seed, assign, represent, merge with separability test, cleanup, membership), split preparation, embedding baseline; CPU-tested (15 tests).
