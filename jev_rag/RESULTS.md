# jev_rag results: every tree version so far

One place for all routing results of milestone 2 (decision-model-built hierarchies vs k-means hierarchies). Numbers are copied from `results/<run>/routing.txt` and the results sections of [PILOT_V2.md](PILOT_V2.md) and [PILOT_V3.md](PILOT_V3.md); the design, commands and paired tests are there. Last updated 2026-12-14.

## How to read the tables

- **Metric:** recall at an equal share of pages read, at 1 / 2 / 5 / 10% of the corpus. Categories are read in the router's score order, and the gold page's category counts half its pages. Trees with uneven category sizes are compared at the same cost.
- **Questions:** 2,000 NQ dev questions, the same in every run.
- **Routers:**
  - **Flash:** pplx-decider-flash (4B), one multiple choice per node, level by level. A leaf's score is the product of probabilities down its path, asking children only for each question's top 10 categories. This is the main router; the claim is about trees routed by the model that built them.
  - **e5-centroid:** cosine between the question and each leaf's mean page embedding, flat over the leaves. Reference only: an embedding router needs no tree.
- **Labels (rule from J5m on, agreed 2026-12-15):** jev vs k-means comparisons are read at **15 exemplars on both trees** (`relabel.sub --e 15`, then re-routed); 5-exemplar rows are reported alongside. Every earlier 30k comparison used 5, which under-describes k-means categories (e15 on pilot10k: +2–5 points for k-means under Flash, ~0 for jev): those rows are marked and their k-means numbers are likely understated. The seeding check (J5n) compares jev roots with each other and stays at 5.
- **Budgets for verdicts (rule, 2026-12-15; restores the original exit check):** verdicts are read at **2% and 5%** of pages read; 1% and 10% are reported but don't decide. The check was defined at 2–5% because 1% mostly measures category size (PILOT_V2.md), and later verdicts drifted to 1–2% (e.g. k-means++ adopted on +6.0 / +4.5 at 1–2%). Even with J5m's 160-page leaves, 1% of 30k (300 pages) is about two leaves.
- **Baselines and leaf counts (rule, 2026-12-15):** the k-means shape (root25 / root100 / the jev root's size) was picked as the best of three on dev, which favours k-means: a jev loss to "k-means 100 × ~6" is slightly overstated, a jev win slightly understated. No held-out questions yet (decided 2026-12-07). **Two jev trees are compared only at matched leaf counts**, or by each one's gap to its own matched k-means: at different leaf counts, a tree that is better at 5–10% and worse at 1–2% mostly has bigger leaves.
- **Significance:** McNemar paired tests (same questions, same router), given in PILOT_V2/V3. As a rule of thumb, differences under ~2 points between trees of the same run are usually not significant. Trees from different builds can't be paired, and build-to-build noise has never been measured (one build per setting).
- **Runs:**
  - `pilot10k`: 10k pages, 80% gold pages.
  - `pilot30k`: those pages plus 20k random ones, ~27% gold.
  - `pilot30k-pp`: the same 30k pages, with the root built from k-means++-style seeding. **The root for all later 30k work** (split2rc, split2t/t2, J5h, k-means shapes, J5m), chosen after it beat pilot30k's random root at 1–2% on the dev questions, one build each. k-means++ was "dropped" on pilot10k, but there as an unsplit root; on 30k it was re-tried because splitting changes what a root's category size costs. Whether it is really better than random is **unverified** (no seed noise measured).
- **Names:**
  - `jev_<x>`: a jev tree.
  - `k-means matched`: k-means with as many leaves (and total memberships) as the jev tree, its root the same size as the jev root.
  - `k-means R × c`: a k-means root of R categories split to the same leaves, about c children each.

## Headline

0. **Update 2026-12-23 (J5m–J5p; details in "Fixed fan-out, membership fixes, seeding"):** at the agreed reading (15 exemplars on both trees, 2% and 5%), **both fixed fan-out trees lose clearly to the best k-means shape**: splitf6 61.5 / 73.9 vs 73.0 / 81.0, splitf10 67.7 / 75.2 vs 74.5 / 81.3 (p < 0.001), and tie at best with k-means shaped like them. 15 exemplars helped k-means by 3–5 points at 2% and jev by ~0, as on pilot10k. The loss to root100 k-means holds on **all four builds** (two seeds × two seedings; 5 exemplars; significant on three). Fixing the shape is exhausted. **Hub correction** of the final membership is the only change that narrowed the gap (splitf6: +4.3 / +2.9 at 2 / 5%, 15 exemplars), but it is simulated with e5 placement for moved pages (5,158 fallbacks) and still loses to root100 k-means. Parent-aware prompts failed on 30k too (cores 84%). Build-to-build noise is large: splitf6's gap to its own matched k-means ranges −6.9 to +0.7 at 2% across builds.

0b. **Update 2026-12-24 (J5k, J5l; "Qwen proposals, two channels, Other"):** keeping Qwen's partition as the final placement (no re-choice) is clearly worse (−5 to −9 points at 2%), better proposals add little, and the level-2 trees lose to root100 k-means by about 6 points at 2% and 5% (15 exemplars), like the fixed fan-out trees.

1. **On 30k pages, the best jev tree is on par with the k-means tree shaped like it, and 4–5 points behind the best k-means shape, under Flash.** pilot30k-pp, Flash: jev_split2r 45.6 / 59.5 / 72.7 / 80.0. k-means matched (145 × ~4): 46.9 / 59.2 / 71.8 / 79.3 (tie). k-means 100 × ~6: **49.4 / 63.6 / 77.5 / 84.9** (better at every budget, p ≤ 0.01). (5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15; the tie would likely become a loss. Also max_leaf 702 (copied from pilot30k) is bigger than the whole 1% budget (300 pages), so the 1% column penalises jev's leaves by construction; J5m caps leaves at L = 160.)
2. **Splitting large categories is the only change that moved results at equal pages read.** Flash at 1%: jev 25.3 → jev_split2 40.1 → jev_split2r 42.4 (pilot10k).
3. **Every label- and prompt-side change failed:** refinement, mini-batch growth, LM descriptions, parent-aware prompts, k-means++ seeding, contrastive labels. (NOTE 2026-12-15: parent-aware prompts were tested on pilot10k only (5–15 pivots per split, 60% cores) and never on 30k; retry on splitf6 only if J5m's cores are large. k-means++ is re-checked with seed noise in J5n.)
4. **Under e5, k-means beats jev on every tree, and flat k-means beats every hierarchy** (pilot30k-pp, e5-centroid: flat 610 clusters 64.8 / 75.6 / 86.9 / 92.8).
5. **The jev tree's remaining problem is a "core" child that takes most of a split's pages.** The diagnostic shows it forms at the final membership step, where every page re-chooses among the finished labels. It doesn't form at the first assignment. **Simulated fixes to that step (merged groups, hub correction, sampling, no overlap) change nothing at equal pages read** (e5-centroid). (NOTE 2026-12-15: e5 only, not a verdict; Flash scoring on the J5m trees is J5o.)
6. **LLM-proposed subcategories (split2t2, 264 leaves, ~7 children per split) tie their matched k-means under Flash** and keep the root's 10% recall (85.3 vs 84.9) while gaining at 1–2% over the root. split2r loses 5 points at 10% to the root. (5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15. Also split2t2 vs split2r is 264 vs 610 leaves: the 10% gain and the 1–2% trade-off are mostly leaf size, not option B; and root100 matched is not the best k-means shape at 264 leaves (never searched there).)
7. **Most misses are at the root, not inside a split.** For jev_split2r under Flash at k = 10, 61% of the misses have no top-10 leaf under the gold page's root category. More sibling overlap would fix few of them, at a high cost in memberships.
8. **Recall at equal pages read is a faithful stand-in for page retrieval.** Ranking the pages read by e5 keeps the tree ordering (hit@10 ≈ 0.92 × read for every tree). Dense e5 over all pages (hit@10 88.6 on 30k) beats every tree + e5 at every budget.

## Experiment tree (status as of 2026-12-24)

Every variant run so far. Each indented line changes one thing from its parent. Brackets give status, not results; results are in the tables below and in PILOT_V2/V3. k-means baselines (matched leaf counts) are left out except the root shapes.

```
v1: jev root, one level (pilot10k)                         [done]
│   200 random pivots → merge → membership with overlap
├── v2a: refinement loop, "general topic" prompt           [done]
├── v2b: refinement loop, "common / typical member" prompt [done]
├── v2c: mini-batch growth                                 [done]
├── v2d-0: Qwen3-8B descriptions as labels                 [done]
├── k-means++ seeding, unsplit (pilot10k-pp)               [done]
└── split: split big categories one level down             [done]
    └── split2: more pivots per split, less merging        [done]
        ├── e15: 15 exemplars per label (both trees)       [done]
        ├── split2pc: parent-aware child prompts           [done]
        │   └── split2pcb: + bar the parent's label pages  [done]
        └── split2r: recursive splitting                   [done]
            │
            └── scale to 30k pages
                ├── pilot30k: random-seeded root           [done]
                │   ├── jev_split2r                        [done]
                │   └── J5n: splitf6 (seed 0)              [done]
                ├── pilot30k-s1: random root, seed 1       [done]  (J5n)
                │   └── splitf6                            [done]
                ├── pilot30k-pp-s1: k-means++ root, seed 1 [done]  (J5n)
                │   └── splitf6                            [done]
                └── pilot30k-pp: k-means++ root  ← base of everything below   [done]
                    ├── k-means baselines: roots of 25 / 100 / 145, matched   [done]
                    └── jev_split2r                        [done]
                        ├── split2rc: contrastive labels   [done]
                        ├── split2t: Qwen proposes subcategories, 1 level   [done]
                        │   └── split2t2: same, 2 levels   [done]
                        │       ├── J5k: two label channels, full build (split2q, split2q2)   [done]
                        │       ├── J5l: "Other" child for leftovers (split2qo, split2qo2) [done]
                        │       └── level-1 2×2: new proposals (split2tq), final placement (split2tf)   [done]
                        ├── J5h: final-membership variants (CPU sim, e5)       [done]
                        │   ├── single, merged, hub, sample ×3                 [done, e5]
                        │   ├── hub, single: real Flash routing                [done]
                        │   └── all variants rescored with Flash               [done]
                        └── J5m: fixed fan-out N + leaves ≤ 160 pages
                            ├── splitf6  (N = 6)           [done]
                            │   ├── e15 relabel + routes   [done]
                            │   ├── J5o: membership variants, Flash   [done]
                            │   ├── J5p: splitf6pc, parent-aware prompts   [done]
                            │   └── J5n: seeding check (splitf6 under the 4 roots above, + root100 k-means on each)   [done]
                            └── splitf10 (N = 10)          [done]
                                ├── e15 relabel + routes   [done]
                                └── J5o: membership variants, Flash   [done]
```

Analyses (diagnostics, no new trees), all on pilot30k-pp's split2r: where the core forms, page-level check, miss analysis. Ready, not run: J5i (place pages by routing Qwen-written questions about them; PILOT_V3.md, "Membership by routed questions"). Not started: J9 (routing with verification and backtracking), J6 (fit τ; deprioritized), J7 (scoring-mode check; far future), J8 (embedding-based checks after a build; optional). Dropped: J5j (CPU simulation of option B; J5k tests it as a real build).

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

**pilot30k under Flash:** k-means matched is better than jev_split2r at every budget (p ≤ 0.015). (5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15.)

## pilot30k-pp (30k pages, k-means++-seeded root)

| tree | leaves | Flash | e5-centroid | what it is |
|---|---|---|---|---|
| jev (root) | 145 | 24.4 / 43.7 / 65.8 / **84.9** | 24.8 / 42.0 / 64.5 / 85.5 | |
| k-means (root) | 145 | 38.4 / 51.0 / 70.1 / 79.6 | 46.2 / 59.7 / 77.2 / 87.2 | |
| k-means root 100 | 100 | 32.8 / 47.0 / 70.3 / 83.7 | | root only |
| k-means root 25 | 25 | 0.0 / 10.2 / 48.2 / 66.6 | | root only (a category is ~4% of the pages) |
| **jev_split2r** | 610 | 45.6 / 59.5 / 72.7 / 80.0 | 52.0 / 67.0 / 82.2 / 91.5 | recursive split, max_leaf 702 (copied from pilot30k; > the 1% budget of 300 pages) |
| jev_split2rc | 659 | 44.7 / 58.1 / 72.5 / 79.6 | 49.9 / 65.5 / 82.4 / 92.0 | + contrastive labels; no difference from split2r |
| jev_split2t2 | 264 | 40.8 / 56.8 / 76.4 / **85.3** | 40.2 / 57.3 / 78.6 / 89.2 | LLM-proposed subcategories (Qwen3-8B), Flash places pages; two levels, ~7–8 children per split |
| k-means root 100, matched to split2t2 | 264 | 41.2 / 56.6 / 74.8 / 84.0 | 47.8 / 62.4 / 79.7 / 88.4 | tie with jev_split2t2 under Flash (p ≥ 0.19) |
| jev_split2r, membership variants (simulated) | 610 | | single 52.9 / 66.6 / 82.7 / 91.5; merged 51.6 / 66.2 / 82.2 / 91.5; hub 51.9 / 67.2 / 83.2 / 91.7; sample (3 seeds) 50.4–51.5 / 65.6–65.8 / 80.9–81.5 / 90.5–90.9 | J5h; see "Final membership fixes" below |
| k-means matched (145 × ~4) | 610 | 46.9 / 59.2 / 71.8 / 79.3 | 60.8 / 71.9 / 85.0 / 91.1 | tie with jev_split2r under Flash |
| k-means 25 × ~24 | 610 | 44.7 / 57.6 / 72.3 / 82.2 | 58.7 / 70.2 / 84.0 / 91.2 | tie with jev_split2r under Flash |
| **k-means 100 × ~6** | 608 | **49.4 / 63.6 / 77.5 / 84.9** | 58.1 / 69.8 / 84.4 / 91.8 | better than jev_split2r at every budget, Flash |
| k-means 100 × ~6, matched to split2rc | 657 | 50.0 / 63.1 / 76.6 / 84.9 | 60.4 / 70.9 / 85.2 / 92.0 | better than jev_split2rc at every budget |
| k-means flat, 610 | 610 | (over Flash's 255 options) | **64.8 / 75.6 / 86.9 / 92.8** | best of all under e5 |

**Notes on pilot30k-pp:**
- **Labels:** every Flash row in this table is read at 5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15. e5-centroid does not read labels and is unaffected.
- The k-means++ root helps the jev tree at 1–2% (jev_split2r +6.0 / +4.5 over pilot30k's), but that's one build each, so it can't be separated from build noise. It was nevertheless used as the root for every later 30k experiment, so their results inherit this unverified choice (and the selection on dev).
- At equal k, the jev leaves route far better (Flash recall@1 41.6 vs 27.0). They're bigger, though, so this disappears at equal pages read.
- Splitting costs 3–5 points at 10% under Flash (root 84.9 vs split 80.0): routing among ~29 children loses questions that the root had sent to the right category.
- split2t2 doesn't pay that cost: 85.3 at 10%, with ~7 children per split instead of ~29. Against jev_split2r it is worse at 1–2% (fewer, bigger leaves: 264 vs 610) and better at 5–10% (p ≤ 0.001). Its cores are bigger, though: the largest child keeps 59% of its parent on average (split2r 40%).
- The fair k-means comparison for split2t2 is the best k-means shape at 264 leaves. Only root 100 matched has been run so far.

## Fixed fan-out, membership fixes, seeding (J5m–J5p, 2026-12-23)

All pilot30k-pp unless noted; Flash, recall at 1 / 2 / 5 / 10% of pages read; verdicts at 2% and 5%. Sources: `results/pilot30k-pp/routing.txt`, `rescore_splitf*.txt`, `resim_splitf*.txt`, `results/compare/seeding_splitf6*.txt`.

**J5m: fixed fan-out (N children per split, leaves ≤ 160 pages).** splitf6: 1522 leaves, 7.1 children per split, cores 62%. splitf10: 1942 leaves, 9.7 children, cores 58%. (L = 160 gave 2.5–3× split2r's 610 leaves, so splitf vs split2r is not leaf-matched.)

| tree | 5 exemplars | 15 exemplars |
|---|---|---|
| jev_splitf6 | 52.7 / 61.6 / 75.2 / 82.6 | 53.2 / 61.5 / 73.9 / 80.8 |
| k-means matched (145 root) | 54.1 / 62.8 / 74.1 / 80.5 | 58.2 / 67.2 / 74.9 / 79.8 |
| k-means matched, root100 | 56.6 / 68.1 / 80.2 / 86.1 | **62.1 / 73.0 / 81.0 / 85.9** |
| jev_splitf10 | 59.0 / 67.3 / 76.2 / 80.5 | 59.6 / 67.7 / 75.2 / 79.1 |
| k-means matched (145 root) | 57.7 / 65.8 / 75.2 / 81.0 | 61.0 / 69.0 / 75.3 / 80.0 |
| k-means matched, root100 | 59.7 / 70.2 / 80.3 / 86.1 | **64.8 / 74.5 / 81.3 / 85.8** |

At 15 exemplars: splitf6 vs root100 k-means −11.5 / −7.1 (p < 0.001); vs 145-root k-means −5.7 (p < 0.001) / −1.0 (tie). splitf10 vs root100 −6.8 / −6.1 (p < 0.001); vs 145-root tie (p ≥ 0.36). 15 vs 5 exemplars: k-means +3–5 at 2%, jev ~0 (and −1 to −2 at 5–10%).

**Same comparison on four builds (J5n roots; 5 exemplars; jev_splitf6 minus root100 k-means matched to it):**

| build | 2% | 5% | p (2%, 5%) |
|---|---|---|---|
| pilot30k (random, seed 0) | −6.9 | −6.2 | < 0.001, < 0.001 |
| pilot30k-s1 (random, seed 1) | −0.5 | −1.9 | 0.73, 0.09 |
| pilot30k-pp (k-means++, seed 0) | −6.6 | −5.0 | < 0.001, < 0.001 |
| pilot30k-pp-s1 (k-means++, seed 1) | −7.0 | −3.1 | < 0.001, 0.008 |

The loss holds in every build (same sign at every budget), significant in three.

**J5n: seeding and build noise (splitf6 under four roots).** Raw recall at 2%: 62.1, 68.0, 61.6, 61.4; gap to own 145-root matched k-means at 2%: −5.2, +0.7, −1.2, −6.9. Random minus k-means++: +3.5 at 2%, +0.2 at 5%, within the seed spread (5.9, 5.1): no evidence either way. k-means++ stays the base but is not "better". Build noise is a few points even in gaps, so single-build differences of that size between jev variants are not evidence.

**J5o: final-membership variants under Flash** (rescored from each source's Flash routing; check: the rescored split2r hub and single match their real routing exactly). Gain over the source tree, 2% / 5%:

| variant | split2r (5 ex.) | splitf6 (5 / 15 ex.) | splitf10 (5 / 15 ex.) | e5 fallbacks (splitf6) |
|---|---|---|---|---|
| hub | +1.2 / +1.3 | **+5.0 / +1.8; +4.3 / +2.9** | +1.7 / +1.6; +1.3 / +2.9 | 5,158 |
| merged | −0.1 / +0.9 | +0.4 / +1.0; −0.5 / +1.3 | +1.0 / +1.6; +0.9 / +1.8 | 10,264 |
| sample (3 seeds) | ~0 | ~0 / +0.9; ~0 / +1.2 | ~0 / +0.6; ~0 / +0.9 | ~7,800 |
| single | −1.1 / −1.8 | −2.0 / −3.4; −2.5 / −4.5 | −2.1 / −3.7; −3.2 / −4.3 | 0 |

Hub cuts splitf6's cores from 62% to 49%, and its gains are significant at 2% and 5% everywhere. It does not close the gap: splitf6 hub at 15 exemplars 65.8 / 76.8 vs root100 k-means 73.0 / 81.0. **Caveat:** moved pages reach child splits that never asked about them and are placed by e5 centroid (fallbacks above), so part of any gain may be embedding information; single has none and is clean (overlap pays for itself). A real build with hub membership would settle it.

**J5p: parent-aware prompts on 30k (splitf6pc).** 619 leaves, 4.1 children per split, **cores 84%** (splitf6 62%). 38.5 / 49.3 / 69.7 / 80.3; vs its 145-root matched k-means −9.4 / −1.9 at 2 / 5% (splitf6: −1.2 / +1.1); vs root100 −14.1 / −8.1. Same as pilot10k: bigger cores, worse. Dropped.

## Qwen proposals, two channels, Other (J5k, J5l and the level-1 2 × 2, 2026-12-24)

pilot30k-pp, max_leaf 702; Flash, recall at 1 / 2 / 5 / 10% of pages read; "gap" = tree minus its own matched k-means (145 root), at 2% / 5%. Sources: `results/pilot30k-pp/routing.txt`, `cores.txt`, `proposals.txt`, `split_logs.txt`.

**Level 1, 2 × 2: proposals (old: pivot page + old prompt; new: Qwen label + partition prompt) × what follows placement (re-choice: represent → merge → final membership, as split2t; final: first placement kept).**

| tree | proposals | after placement | leaves | cores | Flash | gap |
|---|---|---|---|---|---|---|
| split2t | old | re-choice | 249 | 53% | 40.1 / 56.6 / 76.0 / 85.5 | +2.0 / **+4.8** |
| split2tq | new | re-choice | 271 | 49% | **42.5 / 58.3 / 75.0 / 84.0** | **+2.9 / +3.8** |
| split2tf | old | final | 268 | 44% | 34.6 / 50.2 / 71.1 / 80.3 | **−5.3** / +0.1 |
| split2q (J5k) | new | final | 279 | 46% | 35.4 / 49.6 / 69.5 / 78.8 | **−5.9** / −1.2 |
| split2qo (J5l) | new | final + Other | 308 | 45% | 37.7 / 53.8 / 70.9 / 79.9 | −2.2 / +0.6 |

- **Keeping the first placement final is clearly worse**, though it shrinks the core: split2tf vs split2t −6.4 / −4.9 at 2 / 5% (p < 0.001), split2q vs split2tq −8.7 / −5.5. The re-choice that builds the core also makes each page's membership agree with the labels Flash routes on; placing pages against Qwen's text and routing on page labels loses that agreement.
- **The new proposals barely matter:** split2tq vs split2t +1.7 at 2% (p = 0.030), −1.0 at 5% (p = 0.15); split2q vs split2tf −0.6 / −1.6. The lists are better at the top (Popular music: genres instead of 29 "Songs with notable …" facets) but still drift into facets (music videos, awards, history, theory), repeat themselves (four "animated feature" variants in the film category) and cite example titles that are not in the category.
- **Other helps forced placement** (split2qo vs split2q +4.2 at 2%, p < 0.001) but does not reach the re-choice trees.
- The guard rejected some splits: at level 1, NBA (None for 70% of pages); at level 2, three leaves (comedy films and two music leaves: one child over 80%). split2q and split2tf kept 12 of 14 level-1 splits, split2qo 13.

**Level 2 (J5k, J5l), 15 exemplars on both trees:** split2q2 (318 leaves) 38.8 / 54.3 / 69.2 / 77.2: vs 145-root k-means tie (55.7 / 70.6, p ≥ 0.29); vs root100 k-means 59.5 / 75.6, **−5.2 / −6.4** (p < 0.001). split2qo2 (337 leaves) 40.7 / 53.4 / 69.3 / 77.6: vs 145-root k-means −3.1 (p = 0.031) / −1.2 (tie); vs root100 59.2 / 75.6, **−5.8 / −6.3** (p < 0.001). Level 2 split few leaves (17 splits; 279 → 318 leaves). Same gap to the best k-means shape as the fixed fan-out trees.

**Reading:** option B's two-channel design does not help: making Qwen's partition final costs 5–9 points at 2%, and better proposals add little. The best tree of this group is split2tq (new proposals, split2t's re-choice), which ties or slightly beats its matched k-means, like split2t. None closes the gap to root100 k-means.

## Every version at a glance

Verdicts are under Flash at equal pages read unless noted.

| version | run | idea | verdict | details |
|---|---|---|---|---|
| v1 | pilot10k | one level: random pivots, merge (members test), membership with overlap | tie with k-means at 2–5%, better at 10%, worse at 1% (big categories) | IMPLEMENTATION.md |
| v2a | pilot10k-v2 | refinement loop, "general topic" representative | worse; sizes grow | PILOT_V2.md |
| v2b | pilot10k-v2b | refinement loop, "typical member" representative | doesn't settle (40–49% of pages move each round); same as v1 | PILOT_V2.md |
| v2c | pilot10k-v2c | mini-batch growth | fewer, larger categories; worse at 1–2% | PILOT_V2.md |
| v2d-0 | pilot10k | Qwen descriptions as labels | worse for Flash on jev; no gain on k-means | PILOT_V2.md |
| k-means++ seeding | pilot10k-pp | pivots drawn by P(None) | worse at every budget as an unsplit root (fewer, bigger categories); re-tried with splitting on 30k (pilot30k-pp), ahead of the random root at 1–2% with one build each, and used as the 30k root since (unverified, see Runs) | PILOT_V3.md |
| split | pilot10k | split categories > max_leaf one level down | **first real gain** (1%: 25.3 → 35.4) | PILOT_V3.md |
| split2 | pilot10k | more pivots per split, less merging | gain (1%: 40.1); ties matched k-means at 1–2%, better at 5–10% | PILOT_V3.md |
| e15 labels | pilot10k | 15 exemplars per label | helps k-means (+2 to +5), not jev | PILOT_V3.md |
| split2pc / pcb | pilot10k | parent-aware child prompts (+ bar the parent's label) | worse; bigger cores (77% vs 60%) | PILOT_V3.md |
| split2r | pilot10k | recursive splitting | small gain at 1–2% over split2 | PILOT_V3.md |
| 30k pilot | pilot30k, pilot30k-pp | 3× pages, realistic gold share | jev at best on par with matched k-means; behind on the random root | PILOT_V3.md |
| k-means shapes | pilot30k-pp | the best k-means hierarchy for the leaf budget | 100 × ~6 beats jev by 4–5 points | PILOT_V3.md |
| split2rc | pilot30k-pp | contrastive labels (typical × not claimed by other groups) | no change; core unchanged | PILOT_V3.md |
| split2t2 | pilot30k-pp | LLM (Qwen3-8B) proposes subcategories, Flash places pages | ties matched k-means; keeps the root's 10% recall; best jev tree at 5–10% | PILOT_V3.md |
| membership fixes (J5h) | pilot30k-pp | simulated: no overlap, merged groups, hub correction, sampling | no change at equal pages read (e5); sampling ~1 point worse | PILOT_V3.md |

## Where the core forms (diagnostic, 2026-12-14)

The largest group's share of its category after each step of a split. Mean over the splits that could be replayed from the logged calls.

| split | after assign | after merge | final membership (top choice) | in the tree (with overlap) |
|---|---|---|---|---|
| pilot10k split2 | 26% | 43% | 53% | 60% |
| pilot30k split2r | 11% | 19% | 31% | 37% |
| pilot30k-pp split2r | 10% | 22% | 33% | 42% |
| pilot30k-pp split2rc | 11% | 21% | 36% | 42% |
| pilot30k-pp split2t | 30% | 32% | 44% | 53% |
| pilot30k-pp split2t2 (5 replayable splits) | 18% | 23% | 65% | 74% |

Most of the final core's pages were not in the largest assign group (13–18% on 30k). The core is a new pile-up at the last step, where every page re-chooses freely among labels of unequal breadth. split2t's proposed subcategories pile up the same way: the core again forms at the final membership.

## Final membership fixes, simulated (J5h, 2026-12-15)

Rebuilt from split2r's logged calls on CPU (the replay reproduces the built tree exactly: 0 pages placed differently), then routed with e5. Same 610 leaves and labels; only which pages join which child changes. e5-centroid, recall at 1 / 2 / 5 / 10% of pages read; McNemar against split2r.

| variant | what changes | memberships per page | largest child | e5-centroid | vs split2r |
|---|---|---|---|---|---|
| split2r (as built) | | 1.66 | 40% | 52.0 / 67.0 / 82.2 / 91.5 | |
| single | top child only, no overlap, at every split | 1.37 (the root's overlap stays) | 32% | 52.9 / 66.6 / 82.7 / 91.5 | tie (p ≥ 0.16) |
| merged | merged groups' members stay together | | | 51.6 / 66.2 / 82.2 / 91.5 | tie |
| hub | p / child's mean p | | | 51.9 / 67.2 / 83.2 / 91.7 | tie |
| sample, seeds 0–2 | main child drawn from p | | | 50.4–51.5 / 65.6–65.8 / 80.9–81.5 / 90.5–90.9 | ~1 point worse (seed 0 p ≤ 0.008) |

- **The sibling overlap pays exactly for itself.** Its copies raise recall@k (e5-label @10: 49.1 with overlap vs 45.3 single), but they make leaves bigger by the same amount. At equal pages read it's a tie.
- **Shrinking the core doesn't help on its own.** single cuts the largest child from 40% to 32% with no change in recall.
- **Caveat:** e5 routing only. Flash, the main router, hasn't routed these trees.
- **NOTE (2026-12-15): not a verdict.** The fixes target a Flash failure (questions falling to the broad core child) that e5-centroid routing doesn't share, so an e5 tie doesn't predict a Flash tie. Superseded by J5o: the same variants on the J5m trees, scored with Flash (CPU, reusing the source tree's Flash scores).

## Page-level check (2026-12-15)

Per routing result and budget: read the leaves in the router's order up to exactly B pages, rank those pages by e5 cosine to the question, and report read / hit@1 / hit@10. Reference: dense e5 over all pages, no tree. Diagnostic only. `results/<run>/page_rank.txt`.

| run | tree, router | 1%: read / hit@10 | 10%: read / hit@10 |
|---|---|---|---|
| pilot30k-pp | dense e5, all pages | 96.7 / 88.6 | 99.9 / 88.6 |
| pilot30k-pp | k-means flat 610, e5-centroid | 64.6 / 61.1 | 92.9 / 83.8 |
| pilot30k-pp | jev_split2r, Flash | 44.8 / 42.9 | 79.9 / 73.2 |
| pilot30k-pp | k-means 100 × ~6, Flash | 49.5 / 46.7 | 85.0 / 76.5 |
| pilot10k | dense e5, all pages | 96.3 / 92.0 | 99.9 / 92.0 |
| pilot10k | jev_split2r, Flash | 39.6 / 39.1 | 84.0 / 80.5 |

- **"read" matches the cluster metric** within about a point everywhere (the last leaf is cut instead of half-counted).
- **The page ranking keeps the tree ordering.** hit@10 is about 0.90–0.97 of "read" for every tree and router, so no two trees swap. Recall at equal pages read is a safe stand-in.
- **No tree helps the ranker.** Dense e5 over all pages beats every tree + e5 at every budget: its top 1% of pages already holds the gold page 96–97% of the time. At this scale, the tree's case has to rest on the decision model's routing, not on cutting distractors for an embedding ranker.

## Miss analysis (2026-12-15)

For questions Flash missed at k = 1 / 5 / 10 leaves: the closest top-k leaf to a gold leaf. `results/<run>/misses.txt`.

| run, tree | misses at k = 10 | same split | same root | other root |
|---|---|---|---|---|
| pilot30k-pp jev_split2r | 481 (24.1%) | 31% | 9% | 61% |
| pilot30k-pp k-means matched | 743 (37.1%) | 24% | 0% | 76% |
| pilot30k-pp k-means 100 × ~6 | 651 (32.5%) | 35% | 0% | 65% |
| pilot30k jev_split2r | 508 (25.4%) | 29% | 15% | 56% |
| pilot10k jev_split2r | 392 (19.6%) | 14% | 6% | 80% |

(k-means trees have two levels, so "same root" is empty for them.)

**What more sibling overlap would buy** (pilot30k-pp jev_split2r): a page joins every child within a factor f of its top child. The table counts the misses at k = 10 that a copy at the common ancestor fixes (same split exact, same root at most), and what it costs.

| factor | memberships at the split nodes | misses fixed at k = 10 (of 481) |
|---|---|---|
| 2 (≈ current rule) | 31.8k (1.03×) | 4 + 2 |
| 3 | 39.8k (1.29×) | 29 + 7 |
| 5 | 54.1k (1.75×) | 48 + 13 |
| 10 | 85.3k (2.76×) | 86 + 29 |
| 50 | 268k (8.69×) | 119 + 45 |

- **The misses are mostly at the root.** 56–80% of jev_split2r's misses at k = 10 have no top-10 leaf under the gold page's root category. Only membership across root branches (J5i), or better root routing, can reach those.
- **Sibling overlap is expensive for what it fixes.** Even 2.76× the memberships fixes under a quarter of the misses. Together with the J5h ablation (no overlap ties the current rule), widening the sibling rule is not worth building.

## Pending

- **Flash routing of the J5h variants** (at least single), to confirm the e5 tie under the main router.
- **The best k-means shape at 264 leaves**, the fair comparison for split2t2.
- **J5k:** the full two-channel build, two levels (split2q, split2q2): Qwen labels for proposing, exemplar labels for routing, no re-choice (PILOT_V3.md, "Qwen labels, two channels").
- **J5l:** the same with an Other child for pages that fit no subcategory (split2qo, split2qo2; simulated as topics_other; PILOT_V3.md, "Other").
- **J5i:** membership mode 2, placing pages by routing LLM-written questions about them (TODO.md). The miss analysis points at cross-branch membership, which mode 2 allows.
- **Multi-path routing with verification** (Extensions idea 2): most misses are a wrong root branch.
- **Not yet measured:** build-to-build noise (other seeds), and the 27B decision model as router.
