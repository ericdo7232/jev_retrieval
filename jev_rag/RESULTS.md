# jev_rag results: every tree version so far

One place for all routing results of milestone 2 (decision-model-built hierarchies vs k-means hierarchies). Numbers are copied from `results/<run>/routing.txt` and the results sections of [PILOT_V2.md](PILOT_V2.md) and [PILOT_V3.md](PILOT_V3.md); the design, commands and paired tests are there. Last updated 2026-12-14.

## How to read the tables

- **Metric:** recall at an equal share of pages read, at 1 / 2 / 5 / 10% of the corpus. Categories are read in the router's score order, and the gold page's category counts half its pages. Trees with uneven category sizes are compared at the same cost.
- **Questions:** 2,000 NQ dev questions, the same in every run.
- **Routers:**
  - **Flash:** pplx-decider-flash (4B), one multiple choice per node, level by level. A leaf's score is the product of probabilities down its path, asking children only for each question's top 10 categories. This is the main router; the claim is about trees routed by the model that built them.
  - **e5-centroid:** cosine between the question and each leaf's mean page embedding, flat over the leaves. Reference only: an embedding router needs no tree.
- **Significance:** McNemar paired tests (same questions, same router), given in PILOT_V2/V3. As a rule of thumb, differences under ~2 points between trees of the same run are usually not significant. Trees from different builds can't be paired, and build-to-build noise has never been measured (one build per setting).
- **Runs:**
  - `pilot10k`: 10k pages, 80% gold pages.
  - `pilot30k`: those pages plus 20k random ones, ~27% gold.
  - `pilot30k-pp`: the same 30k pages, with the root built from k-means++-style seeding.
- **Names:**
  - `jev_<x>`: a jev tree.
  - `k-means matched`: k-means with as many leaves (and total memberships) as the jev tree, its root the same size as the jev root.
  - `k-means R × c`: a k-means root of R categories split to the same leaves, about c children each.

## Headline

1. **On 30k pages, the best jev tree is on par with the k-means tree shaped like it, and 4–5 points behind the best k-means shape, under Flash.** pilot30k-pp, Flash: jev_split2r 45.6 / 59.5 / 72.7 / 80.0. k-means matched (145 × ~4): 46.9 / 59.2 / 71.8 / 79.3 (tie). k-means 100 × ~6: **49.4 / 63.6 / 77.5 / 84.9** (better at every budget, p ≤ 0.01).
2. **Splitting large categories is the only change that moved results at equal pages read.** Flash at 1%: jev 25.3 → jev_split2 40.1 → jev_split2r 42.4 (pilot10k).
3. **Every label- and prompt-side change failed:** refinement, mini-batch growth, LM descriptions, parent-aware prompts, k-means++ seeding, contrastive labels.
4. **Under e5, k-means beats jev on every tree, and flat k-means beats every hierarchy** (pilot30k-pp, e5-centroid: flat 610 clusters 64.8 / 75.6 / 86.9 / 92.8).
5. **The jev tree's remaining problem is a "core" child that takes most of a split's pages.** The diagnostic shows it forms at the final membership step, where every page re-chooses among the finished labels. It doesn't form at the first assignment.

## pilot10k (10k pages)

Flash and e5-centroid, recall at 1 / 2 / 5 / 10% of pages read.

| tree | leaves | Flash | e5-centroid | what it is |
|---|---|---|---|---|
| jev (v1) | 126 | 25.3 / 47.9 / 70.5 / **85.0** | 25.6 / 44.8 / 73.2 / 86.7 | one level: 200 random pivots, merge, membership |
| k-means | 126 | 38.9 / 49.1 / 69.2 / 80.6 | 45.8 / 57.5 / 75.9 / 86.7 | baseline for v1 |
| jev, v2a final (`pilot10k-v2`) | | 22.9 / 42.7 / 64.8 / 79.5 | | refinement loop, general prompt; vs its k-means 36.4 / 50.2 / 68.3 / 79.8 |
| jev, v2b final (`pilot10k-v2b`) | | 30.9 / 48.3 / 71.0 / 84.5 | | refinement loop, common prompt; its k-means 38.4 / 48.9 / 69.2 / 80.3 |
| jev, v2c (`pilot10k-v2c`) | 115 | 20.8 / 39.2 / 70.5 / 83.4 | | mini-batch growth; its k-means 35.8 / 48.5 / 68.8 / 80.7 |
| jev_qwen (v2d-0) | 126 | 20.7 / 37.1 / 61.2 / 80.5 | 25.6 / 44.8 / 73.2 / 86.7 | v1 relabelled with Qwen3-8B descriptions |
| k-means_qwen (v2d-0) | 126 | 36.6 / 47.3 / 69.0 / 83.0 | 45.8 / 57.5 / 75.9 / 86.7 | same, k-means |
| jev, k-means++ seeding (`pilot10k-pp`) | 111 | 22.1 / 29.2 / 65.2 / 79.8 | 23.2 / 29.2 / 66.7 / 79.9 | seeding by P(None); its k-means 34.7 / 47.8 / 69.0 / 81.3 |
| jev_split | 182 | 35.4 / 53.6 / 73.6 / 84.7 | 37.1 / 55.1 / 76.4 / 89.2 | v1's categories > max_leaf (218) split once, r = size/50 |
| jev_split2 | 269 | 40.1 / 55.4 / 74.7 / 84.5 | 46.3 / 62.0 / 79.8 / 90.0 | split with more pivots (size/25) and less merging |
| k-means matched to split2 | 269 | 40.0 / 54.1 / 71.1 / 79.4 | 54.1 / 65.8 / 80.8 / 89.7 | |
| jev_split2_e15 | 269 | 41.8 / 56.0 / 74.0 / 84.0 | | split2 shown with 15 exemplars instead of 5 |
| k-means matched, e15 | 269 | 45.3 / 58.9 / 75.1 / 81.5 | | same relabelling on k-means |
| jev_split2pc | 205 | 32.9 / 53.1 / 70.5 / 82.5 | 37.2 / 56.2 / 78.0 / 88.3 | parent-aware child prompts |
| jev_split2pcb | 207 | 34.0 / 53.2 / 69.8 / 81.5 | 38.4 / 58.2 / 76.4 / 88.8 | + parent's label pages barred |
| k-means matched to split2pc | 206 | 38.2 / 53.7 / 71.7 / 80.8 | 49.1 / 62.5 / 79.8 / 88.8 | |
| **jev_split2r** | 309 | **42.4 / 56.2 / 74.9** / 84.2 | 48.4 / 63.0 / 81.2 / 90.4 | split2's leaves split again, recursively (depth 4) |
| k-means matched to split2r | 309 | 41.9 / 55.4 / 71.8 / 79.9 | **56.8 / 67.3 / 81.7 / 90.1** | |
| k-means flat, 269 | 269 | (over Flash's 255 options) | 54.9 / 66.0 / 81.4 / 90.8 | |

**pilot10k under Flash:** jev_split2r ties its matched k-means at 1–2% and is better at 5–10%. Under e5, k-means is better at 1–2%.

## pilot30k (30k pages, random-seeded root)

| tree | leaves | Flash | e5-centroid |
|---|---|---|---|
| jev (root) | 115 | 21.4 / 37.2 / 68.1 / **83.5** | 21.1 / 33.5 / 64.2 / 81.1 |
| k-means (root) | 115 | 34.5 / 52.3 / 69.4 / 82.1 | 39.0 / 55.0 / 75.0 / 85.8 |
| jev_split2r | 560 | 39.6 / 55.0 / 71.5 / 80.3 | 47.6 / 62.8 / 82.2 / **91.8** |
| k-means matched | 560 | **48.4 / 60.5 / 74.9** / 83.1 | **58.2 / 70.7 / 83.5** / 90.7 |

**pilot30k under Flash:** k-means matched is better than jev_split2r at every budget (p ≤ 0.015).

## pilot30k-pp (30k pages, k-means++-seeded root)

| tree | leaves | Flash | e5-centroid | what it is |
|---|---|---|---|---|
| jev (root) | 145 | 24.4 / 43.7 / 65.8 / **84.9** | 24.8 / 42.0 / 64.5 / 85.5 | |
| k-means (root) | 145 | 38.4 / 51.0 / 70.1 / 79.6 | 46.2 / 59.7 / 77.2 / 87.2 | |
| k-means root 100 | 100 | 32.8 / 47.0 / 70.3 / 83.7 | | root only |
| k-means root 25 | 25 | 0.0 / 10.2 / 48.2 / 66.6 | | root only (a category is ~4% of the pages) |
| **jev_split2r** | 610 | 45.6 / 59.5 / 72.7 / 80.0 | 52.0 / 67.0 / 82.2 / 91.5 | recursive split, max_leaf 702 |
| jev_split2rc | 659 | 44.7 / 58.1 / 72.5 / 79.6 | 49.9 / 65.5 / 82.4 / 92.0 | + contrastive labels; no difference from split2r |
| jev_split2t / split2t2 | 145 | = root | = root | LLM-proposed subcategories; **did not run** (parser bug, nothing was split); rerun pending |
| k-means matched (145 × ~4) | 610 | 46.9 / 59.2 / 71.8 / 79.3 | 60.8 / 71.9 / 85.0 / 91.1 | tie with jev_split2r under Flash |
| k-means 25 × ~24 | 610 | 44.7 / 57.6 / 72.3 / 82.2 | 58.7 / 70.2 / 84.0 / 91.2 | tie with jev_split2r under Flash |
| **k-means 100 × ~6** | 608 | **49.4 / 63.6 / 77.5 / 84.9** | 58.1 / 69.8 / 84.4 / 91.8 | better than jev_split2r at every budget, Flash |
| k-means 100 × ~6, matched to split2rc | 657 | 50.0 / 63.1 / 76.6 / 84.9 | 60.4 / 70.9 / 85.2 / 92.0 | better than jev_split2rc at every budget |
| k-means flat, 610 | 610 | (over Flash's 255 options) | **64.8 / 75.6 / 86.9 / 92.8** | best of all under e5 |

**Notes on pilot30k-pp:**
- The k-means++ root helps the jev tree at 1–2% (jev_split2r +6.0 / +4.5 over pilot30k's), but that's one build each, so it can't be separated from build noise.
- At equal k, the jev leaves route far better (Flash recall@1 41.6 vs 27.0). They're bigger, though, so this disappears at equal pages read.
- Splitting costs 3–5 points at 10% under Flash (root 84.9 vs split 80.0): routing among ~29 children loses questions that the root had sent to the right category.

## Every version at a glance

Verdicts are under Flash at equal pages read unless noted.

| version | run | idea | verdict | details |
|---|---|---|---|---|
| v1 | pilot10k | one level: random pivots, merge (members test), membership with overlap | tie with k-means at 2–5%, better at 10%, worse at 1% (big categories) | IMPLEMENTATION.md |
| v2a | pilot10k-v2 | refinement loop, "general topic" representative | worse; sizes grow | PILOT_V2.md |
| v2b | pilot10k-v2b | refinement loop, "typical member" representative | doesn't settle (40–49% of pages move each round); same as v1 | PILOT_V2.md |
| v2c | pilot10k-v2c | mini-batch growth | fewer, larger categories; worse at 1–2% | PILOT_V2.md |
| v2d-0 | pilot10k | Qwen descriptions as labels | worse for Flash on jev; no gain on k-means | PILOT_V2.md |
| k-means++ seeding | pilot10k-pp | pivots drawn by P(None) | worse at every budget (fewer, bigger categories) | PILOT_V3.md |
| split | pilot10k | split categories > max_leaf one level down | **first real gain** (1%: 25.3 → 35.4) | PILOT_V3.md |
| split2 | pilot10k | more pivots per split, less merging | gain (1%: 40.1); ties matched k-means at 1–2%, better at 5–10% | PILOT_V3.md |
| e15 labels | pilot10k | 15 exemplars per label | helps k-means (+2 to +5), not jev | PILOT_V3.md |
| split2pc / pcb | pilot10k | parent-aware child prompts (+ bar the parent's label) | worse; bigger cores (77% vs 60%) | PILOT_V3.md |
| split2r | pilot10k | recursive splitting | small gain at 1–2% over split2 | PILOT_V3.md |
| 30k pilot | pilot30k, pilot30k-pp | 3× pages, realistic gold share | jev at best on par with matched k-means; behind on the random root | PILOT_V3.md |
| k-means shapes | pilot30k-pp | the best k-means hierarchy for the leaf budget | 100 × ~6 beats jev by 4–5 points | PILOT_V3.md |
| split2rc | pilot30k-pp | contrastive labels (typical × not claimed by other groups) | no change; core unchanged | PILOT_V3.md |
| split2t | pilot30k-pp | LLM (Qwen3-8B) proposes subcategories, Flash places pages | didn't run (parser bug); fixed, rerun pending | PILOT_V3.md |

## Where the core forms (diagnostic, 2026-12-14)

The largest group's share of its category after each step of a split. Mean over the splits that could be replayed from the logged calls.

| split | after assign | after merge | final membership (top choice) | in the tree (with overlap) |
|---|---|---|---|---|
| pilot10k split2 | 26% | 43% | 53% | 60% |
| pilot30k split2r | 11% | 19% | 31% | 37% |
| pilot30k-pp split2r | 10% | 22% | 33% | 42% |
| pilot30k-pp split2rc | 11% | 21% | 36% | 42% |

Most of the final core's pages were not in the largest assign group (13–18% on 30k). The core is a new pile-up at the last step, where every page re-chooses freely among labels of unequal breadth.

## Page-level check (agreed 2026-12-14, not run)

Every number above is cluster-level: is the gold page in the leaves read? None of them ranks pages. Diagnostic: per routing result and budget, read the leaves in the router's order up to exactly B pages, rank those pages by e5 cosine to the question, and report read / hit@1 / hit@10. Reference: dense e5 over all pages, no tree. Questions it answers:
- **Does "read" track the cluster metric?** It should, up to how the last leaf is counted.
- **Does hit@10 keep the same tree ordering as recall?** If jev and k-means swap at the page level, recall at equal pages read is not a safe stand-in.
- **Does the tree ever help a ranker?** That is, tree + e5 hit@10 above dense e5's, by removing distractors.

Diagnostic only: no tree is chosen from it. `scripts/page_rank.py`; `sbatch slurm/page-rank.sub pilot30k-pp pilot30k pilot10k` (writes `results/<run>/page_rank.txt`).

## Miss analysis and multiple membership (agreed 2026-12-14, not run)

The current multiple membership: at every membership step a page joins its top child, plus up to 2 more within a factor 2 of the top probability (`build.overlap`: dropoff, delta log 2, m 3; flagged pages under 0.1 join one). That gives ~1.35–1.4 copies per page at the root and ~1.66 at the leaves (pilot30k-pp split2r). Never ablated and never tuned, and the diagnostic shows most extra copies go to the core child.
- **Ablation** (`resplit_sim.py`, variant `single`): every page in its top child only, at every split. Routed with e5 beside the other variants: does the overlap rule help at equal pages read?
- **Miss analysis** (`scripts/miss_analysis.py`): for questions Flash missed at k = 1 / 5 / 10, the closest top-k leaf to a gold leaf. Same split (overlap inside a split could fix it), same root category (overlap higher up), or other root category (only membership across branches, J5i). For jev trees, also the factor each miss needed (p(top child) / p(the router's child) from the page's logged distribution) against the memberships each factor costs. Dev questions, so diagnostic only: it says which kind of membership to build. Settings would be fitted on tune_fit routing.

`sbatch slurm/page-rank.sub pilot30k-pp pilot30k pilot10k` runs it with the page-level check (`results/<run>/misses.txt`).

## Pending (agreed, not yet run)

- **J5h:** final membership fixes, simulated on CPU from the logged calls and routed with e5. Variants: merged groups as children, hub correction, sampled membership (PILOT_V3.md, "Final membership fixes").
- **split2t rerun:** after the parser fix (PILOT_V3.md, "LLM-proposed subcategories").
- **J5i:** membership mode 2, placing pages by routing LLM-written questions about them (TODO.md).
- **Not yet measured:** build-to-build noise (other seeds), and the 27B decision model as router.
