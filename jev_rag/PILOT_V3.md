# Pilot tree, version 3: split the large categories one level down

Version 2 ([PILOT_V2.md](PILOT_V2.md)) showed that no change to how labels are picked or updated evens out the jev tree's category sizes, and that the jev tree's lead at equal k (49 vs 40 at k = 1 on `pilot10k`) disappears at an equal number of pages read because its top categories are large. Version 3 keeps the root as it is and splits the large categories a level down, so a question that reaches a large category reads only one of its children.

Status (2026-12-08): split, split2, the matched k-means checks and "More titles" ran. Key findings below. Code: `src/jev_rag/split.py`, `scripts/split_tree.py`, two-level routing in `scripts/route.py`; Slurm `slurm/split-flash.sub` (GPU), `slurm/split-kmeans.sub` (CPU); tests `tests/test_split.py`.

## Key findings so far (pilot only: `pilot10k`, 2,000 dev questions; 2026-12-08)

Recall at equal pages read (1 / 2 / 5 / 10%). Details in the sections below.

1. **Splitting fixed the size penalty.** jev 25.3 / 47.9 / 70.5 / 85.0 → jev_split2 (269 leaves) 40.1 / 55.4 / 74.7 / 84.5 under Flash. The only change in versions 2–3 that moved results at equal pages read.
2. **Against k-means with the same leaves, the jev tree's Flash advantage is small and depends on the labels.** With the build's 5-exemplar labels: tie at 1–2%, jev better at 5–10%. With 15 exemplars on both trees: k-means better at 1% (p = 0.017) and 2% (p = 0.052), tie at 5%, jev better only at 10% (p = 0.023).
3. **Richer labels help Flash on k-means trees (+2 to +5 points) but not on jev trees.** jev members were placed by Flash reading those very labels, so the labels already match how Flash routes; k-means members were never chosen against their labels, so 5 titles under-describe them. The earlier 5% win was partly the k-means tree's weaker labels.
4. **Embedding routing beats Flash routing on every tree.** e5-centroid on matched k-means: 54.1 / 65.8 / 80.8 / 89.7; best Flash result: 45.3 / 58.9 / 75.1 / 81.5 (matched k-means, 15 titles). Richer labels closed a third to a half of this gap on k-means and none on jev, so what Flash sees explains part of it, not all.
5. **Under embedding routing, k-means groups are better than jev's** at 1–2% (same count and mean size) and equal at 5–10%. The jev tree's edge exists only under Flash.
6. **Parent-aware child prompts made the split worse** (2026-12-13). Telling Flash the shared topic gave fewer children (5.2 vs 8.5 per split) and bigger cores (the largest child keeps 77% of its parent vs 60%), and recall at equal pages read fell (Flash: 32.9 / 53.1 / 70.5 / 82.5 vs split2's 40.1 / 55.4 / 74.7 / 84.5). Barring the parent's label pages removed the parent's pivot from every core (0/19 vs 14/19) but the cores stayed (76%): the returning label is a symptom, not the cause.
7. **Recursive splitting gives a small gain at 1–2% only** (2026-12-13). jev_split2r (309 leaves, depth 4): 42.4 / 56.2 / 74.9 / 84.2 under Flash, vs jev_split2 +2.3 / +0.8 at 1 / 2% (p < 0.001, 0.001), equal at 5–10%. Against k-means with 309 leaves the picture is unchanged: tie at 1–2%, jev better at 5–10% (Flash); k-means better at 1–2% under e5-centroid. Each split peels off small children and leaves a ~200-page core, so leaves stay near max_leaf.
8. **k-means++-style seeding made the tree worse** (2026-12-09). Flash's P(None) does mark uncovered pages, but diverse pivots gave fewer, larger categories (111; 10 largest hold 41.3% vs 31.7%), and recall at equal pages read fell at every budget (Flash, jev: 22.1 / 29.2 / 65.2 / 79.8 vs v1's 25.3 / 47.9 / 70.5 / 85.0). Balanced sizes matter more than coverage.
10. **On 30k pages the jev hierarchy is at best on par with k-means shaped like it, and behind the best k-means shape** (2026-12-14; 30k = pilot10k + 20k random pages, ~27% gold). Flash, jev_split2r vs k-means with as many leaves: random-seeded root 39.6 / 55.0 / 71.5 / 80.3 vs **48.4 / 60.5 / 74.9 / 83.1** (k-means better everywhere); k-means++ root 45.6 / 59.5 / 72.7 / 80.0 vs 46.9 / 59.2 / 71.8 / 79.3 (tie). At equal k the jev leaves route far better (k = 1: 39–42 vs 27), but they are larger (up to 702 pages) and Flash loses questions among ~29 children per split. Against k-means of standard shapes with the same 610 leaves (pilot30k-pp): a 100-category root with ~6 children each beats jev_split2r under Flash at every budget (49.4 / 63.6 / 77.5 / 84.9, p ≤ 0.01); under e5, flat k-means beats every tree ("k-means baselines of other shapes").
11. **The DecisionRAG paper never tested this.** Checked against its full text (2026-12-07): e5 builds the tree only; every routing experiment uses Jev or GPT-5; no embedding router on the same tree and no hierarchical-retrieval baseline. Its win is end to end (Hit@1 65.4 vs dense 46.2); dense retrieval has higher recall@10 (87.2 vs 86.7) and contains the gold evidence more often in the top 100 (98.4% vs 94.0%). So our finding does not contradict the paper; it tests a comparison the paper left out.

**Open:** is the router gap Flash (4B) or decision-model routing itself (27B check)? Is the label ceiling reached (25 titles / `all_sentences` on the matched k-means tree)? Or reframe: embeddings to shortlist, the decision model to rank. To discuss with Kilian before more tuning.

## Decisions (agreed 2026-12-06)

| Choice | Decision | Alternative not taken |
|---|---|---|
| Root | **Reuse v1's root** (`pilot10k/tree.json`, and its k-means tree `embedding_tree.json`) and split only its large categories. The root's routing scores are reused, so any change comes from the split alone, at about half the cost of a full build | Rebuild the root at depth 2 (cleaner as a method, twice the cost) |
| Which categories split | More than **max_leaf = 2 × the jev root's mean category size** pages (~150 on `pilot10k`, about 1.5% of the corpus). The same max_leaf for both trees: the k-means tree, which is more even, gets fewer splits | A fixed max_leaf (100 or 200) |
| Depth | **One extra level.** Children are not split again | Recursive splitting |
| Children routed per question | A split category's children are asked only for questions that rank it in their **top 10** root categories | Every split category for every question (≈2.5× the cost) |
| k-means children | Each k-means category over max_leaf is split by k-means on its members with **k = round(size / the jev split's mean leaf size)**, at least 2: both trees aim at the same leaf size | The same number of children as the jev split of a similar-sized category |

## How a jev category is split

The same `split_node` as the root, on the category's members (all of them, overlap included), with the current defaults: common represent prompt, no refinement, cleanup at 5 pages, the final cleanup on final sizes, and the overlap rule. Settings scaled to the node:

- **r = members / 50**, rounded, at least 4 and at most 200 (the root: 10,000 pages / r = 200 = 50 pages per pivot);
- **merge floor = max(2, r / 4)** (the root: 50 / 200);
- everything else as at the root (e = 5, τ = 0.75).

Every member of the parent ends in some child (the final membership places every page).

## Routing through two levels

- **Leaves:** the root categories that are not split, plus the children of those that are. Recall@k, pages kept@k and recall at equal pages read are all computed over leaves, unchanged otherwise.
- **Leaf score:** P(parent) × P(child | parent); an unsplit category scores P(parent). Scores still sum to 1 over the leaves.
- **Root scores** come from the existing `routing/jev__flash-choice.json` (and `embedding__flash-choice.json`); route the unsplit tree first.
- **Child questions:** for each split category, one shared multiple-choice context over its children (the same header and question as the root), with the questions that rank it in their top 10 root categories. Children of other split categories get P(parent) spread evenly.
- **e5** (reference only): label and centroid similarity flat over all leaves.
- **Also reported:** the child level on its own: over (question, gold parent) pairs where the parent is split and was asked, how often the top child holds the gold page (`child_accuracy` in the result file).

## Exit check

As version 2: `jev_split` beats `embedding_split` at **2–5% of pages read**, paired McNemar test significant, and keeps its lead at 10%. Also watch whether `jev_split` beats unsplit `jev`: if not, the child level is losing more than the size penalty it removes.

## Commands (from `jev_rag/`)

```bash
s=$(sbatch --parsable slurm/split-flash.sub --run pilot10k)                          # writes tree_split.json
k=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run pilot10k)  # writes embedding_tree_split.json
sbatch --dependency=afterok:$s slurm/route-flash.sub --run pilot10k --tree jev_split
sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k --tree embedding_split
sbatch --dependency=afterok:$s slurm/route-e5.sub    --run pilot10k --tree jev_split
sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k --tree embedding_split
```

Then `scripts/route.py --run pilot10k --table`; the split trees appear next to v1's, paired `jev_split` vs `embedding_split`. Optional: `--max-leaf N` on both split scripts to try another threshold (use a new run copy or delete the split files first; the script refuses to overwrite).

Cost: the split job builds ~20–25 child nodes over roughly the same number of pages as the root (about half the root build's time, since r is much smaller); each two-level routing run asks ~2,000 × (split categories in the top 10) child questions in ~25 small contexts, about one root routing run (~10 min).

## Results (`pilot10k`, 2,000 dev questions, 2026-12-06)

Leaves: jev 126 → **182** (large categories split); k-means 126 → **132** (only 3 categories were over max_leaf). Flash multiple choice:

| Tree | leaves | recall@1 | @5 | 1% pages | 2% pages | 5% pages | 10% pages | median gold position |
|---|---|---|---|---|---|---|---|---|
| jev (v1, unsplit) | 126 | **49.0** | **80.8** | 25.3 | 47.9 | 70.5 | **85.0** | 2.12% |
| **jev_split** | 182 | 44.2 | 74.0 | 35.4 | **53.6** | **73.6** | 84.7 | **1.59%** |
| embedding_split | 132 | 39.0 | 70.4 | **40.5** | 48.9 | 69.3 | 80.7 | 2.08% |

Paired, jev_split vs embedding_split at equal pages read: 1% 385/488 (p = 0.001, worse); **2% 491/397 (p = 0.002), 5% 383/298 (p = 0.001), 10% 284/205 (p < 0.001), better.**

- **The exit check passes:** jev_split beats the k-means tree at 2% and 5% of pages read, significantly, and keeps the lead at 10%. First variant to do so.
- **Splitting helped the jev tree at 1–5%** (+10.1, +5.7, +3.1 over unsplit jev) and cost nothing at 10% (84.7 vs 85.0). The k-means tree barely changed (it had few large categories), so the gain comes from removing the jev tree's size penalty.
- **Recall at equal k fell** (49.0 → 44.2 at k = 1) because there are more, smaller leaves and the child level adds a second chance to miss: expected, and not comparable across different leaf counts. Equal pages read is the comparison that holds.
- **e5-centroid on jev_split also improves** at 1–2% (37.1 / 55.1 vs 25.6 / 44.8), so the children are coherent groups, not just smaller ones.
- **1% is still lost** to k-means (35.4 vs 40.5): the smallest budget still rewards k-means's smaller, even leaves.

**The split itself (9.3 min on one A6000):** max_leaf came out at **218**, not ~150 (the mean root size counts overlapping memberships: 109 per category), so 19 categories were split. The children repeat the root's imbalance: in most splits **one child keeps most of the parent** (List of sports 526 → largest child 512; Drama 460 → 385; Patrick Dempsey 505 → 373; Constitution 395 → 2 children, 316; Pathology 228 → 221), and 8 splits ended with only 2–3 children from r = 5–11 pivots. Leaves range 2–512 (mean 84). Likely cause: inside one topic the members test finds most pivot pairs inseparable at τ = 0.75, so merging runs down to the floor (r / 4, often 2). So the gain above comes from a partial split; splitting further (more children, a second pass on leaves still over max_leaf) has room to help.

### split2: more pivots, less merging at the child level (agreed 2026-12-06, ran)

Same root, same max_leaf (218, so the same 19 categories), same routing; only the child settings change, aimed at the merge collapse:
- **r = members / 25** (was / 50): twice the pivots (758 pages: r 30; 219 pages: r 9);
- **merge floor = r / 2** (was r / 4): merging stops at half the pivots (758 pages: 15; 219 pages: 4).

Compared on the same table as `jev_split2` vs `embedding_split2` (the k-means tree split to split2's mean leaf size), and against `jev_split`. Commands (from `jev_rag/`):

```bash
s=$(sbatch --parsable slurm/split-flash.sub --run pilot10k --name split2 --pages-per-pivot 25 --floor-ratio 0.5)
k=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run pilot10k --name split2)
sbatch --dependency=afterok:$s slurm/route-flash.sub --run pilot10k --tree jev_split2
sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k --tree embedding_split2
sbatch --dependency=afterok:$s slurm/route-e5.sub    --run pilot10k --tree jev_split2
sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k --tree embedding_split2
```

#### split2 results (`pilot10k`, 2,000 dev questions, 2026-12-06)

**The split (14.2 min):** the same 19 categories → **269 leaves** (sizes 2/33/367, mean 58.3; split: 182, mean 84). The k-means tree split to that leaf size: 3 categories → **135 leaves**. The largest child shrank in most splits (List of sports 526: 512 → 216; Patrick Dempsey 505: 373 → 226; Constitution 395: 316 → 148; Pathology 228: 221 → 151; Drama 460: 385 → 339), but some still hold most of the parent (History of the United States 424 → 367; Can't Get You Out of My Head 758 → 300). Most splits still ended at or near the merge floor (r 18 → 9, r 20 → 10 then 9 after cleanup), so merging still runs down to the floor; the higher floor is what kept more children.

**Child level** (pairs where the gold parent is split and was asked, 1,192 pairs): top child right **76.4%** (split: 82.0%), with more children per parent. k-means: 60.6% (split: 73.4%, 109 pairs).

Flash multiple choice:

| Tree | leaves | recall@1 | @5 | 1% pages | 2% pages | 5% pages | 10% pages | median gold position |
|---|---|---|---|---|---|---|---|---|
| jev (v1, unsplit) | 126 | **49.0** | **80.8** | 25.3 | 47.9 | 70.5 | **85.0** | 2.12% |
| jev_split | 182 | 44.2 | 74.0 | 35.4 | 53.6 | 73.6 | 84.7 | **1.59%** |
| **jev_split2** | 269 | 42.2 | 72.9 | 40.1 | **55.4** | **74.7** | 84.5 | 1.68% |
| embedding_split2 | 135 | 38.9 | 70.0 | **40.5** | 49.0 | 69.3 | 80.8 | 2.11% |

Paired, jev_split2 vs embedding_split2 at equal pages read: **1% 433/442 (p = 0.79, a tie)**; **2% 503/377 (p < 0.001), 5% 375/268 (p < 0.001), 10% 273/199 (p = 0.001), better.**

- **The 1% gap is closed** (35.4 → 40.1, k-means 40.5, not significant), and the lead at 2–10% holds and grows at 2% and 5% (+6.4 and +5.4 points over k-means; split: +4.7, +4.3).
- **Over jev_split:** +4.7 / +1.8 / +1.1 / −0.2 at 1 / 2 / 5 / 10%. Not paired-tested; the 1% gain is the only clearly large one.
- **e5-centroid on jev_split2 beats this k-means tree at 2–10%** (62.0 / 79.8 / 90.0 vs 57.5 / 76.2 / 86.6, p ≤ 0.001), and ties at 1%. *Withdrawn as evidence of better groups: against k-means with as many leaves, the k-means groups do better (see the checks below).* e5-label on jev stays far behind (the labels are titles plus first sentences, which suit Flash better than e5).
- **Leaf counts now differ by 2×** (269 vs 135): the k-means tree is already even, so it barely splits. Equal pages read accounts for leaf size, but k-means with ~269 leaves is the check that settles the 1% budget (still to run).

### Checks on split2 (agreed 2026-12-06, ran 2026-12-07)

1. **k-means with as many leaves.** `embedding_split2` has 135 leaves against `jev_split2`'s 269, because the k-means root is already even and few of its categories pass max_leaf. Two matched baselines:
   - **`embedding_split2_matched`** (the Flash check): the k-means tree split to ~269 leaves. Every k-means category gets k = round(size / L) children by k-means on its members, with one leaf size L chosen so the leaves add up to jev_split2's count, and is split wherever k ≥ 2. The children's overlap is set so all leaves together hold as many memberships as jev_split2's, so the mean leaf size matches too (the first try kept the root's overlap at the child level, so overlap compounded: mean leaf 67.4 pages vs jev's 58.3, a ~16% handicap for k-means at equal pages read; discarded). Routed through two levels exactly like jev_split2 (root scores reused, children asked for the top 10 parents). A flat 269-category tree cannot be routed by Flash: multiple choice takes at most 255 options.
   - **`embedding_flat_split2`** (e5 only): flat k-means with k = 269 and jev_split2's memberships per page over its leaves. Tests with e5-centroid whether the jev leaves are better groups than k-means at the same count, with no hierarchy on either side.
   - The table now also pairs jev_split2 against unsplit jev and against jev_split.

#### Results of the checks (`pilot10k`, 2,000 dev questions, 2026-12-07)

The matched k-means tree: 92 of 126 categories split (leaf size 52.25, children's memberships per page 1.165) → **269 leaves, mean 58.3 pages** (sizes 13/59/117), the same count and mean as jev_split2 (sizes 2/33/367). Child level (Flash): top child right given the right parent 73.4% over 1,655 pairs (jev_split2: 76.4%).

Recall at equal pages read:

| Router | Tree | leaves | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|
| Flash choice | **jev_split2** | 269 | 40.1 | 55.4 | **74.7** | **84.5** |
| Flash choice | embedding_split2_matched | 269 | 40.0 | 54.1 | 71.1 | 79.4 |
| Flash choice | embedding_split2 (earlier baseline) | 135 | 40.5 | 49.0 | 69.3 | 80.8 |
| e5-centroid | jev_split2 | 269 | 46.3 | 62.0 | 79.8 | 90.0 |
| e5-centroid | embedding_split2_matched | 269 | 54.1 | 65.8 | 80.8 | 89.7 |
| e5-centroid | embedding_flat_split2 | 269 | **54.9** | **66.0** | **81.4** | **90.8** |

Paired (first tree only / second only, McNemar p):
- Flash, jev_split2 vs embedding_split2_matched: 1% 411/409 (p = 0.97), 2% 432/407 (p = 0.41), **5% 358/287 (p = 0.006), 10% 298/195 (p < 0.001)**.
- e5-centroid, jev_split2 vs embedding_split2_matched: 1% 280/436 (p < 0.001), 2% 267/343 (p = 0.002), worse; 5% and 10% tied. vs flat: the same pattern.
- Flash, jev_split2 vs jev_split: 1% 143/49 (p < 0.001), 2% 115/81 (p = 0.018), better; 5% p = 0.09; 10% tied.

What this changes:
- **Much of the earlier 2% lead came from leaf size.** With k-means given as many leaves, jev_split2 ties at 1–2% and leads only at 5% (+3.6) and 10% (+5.1), significantly. The exit check (2–5%) now holds at 5% only.
- **The jev leaves are not better groups by embedding.** Under e5-centroid, k-means groups of the same count and size win at 1–2% and tie at 5–10%. The jev tree's edge is specific to Flash routing over its labels.
- **e5-centroid on k-means beats Flash on every tree, at every budget**: flat k-means 54.9 / 66.0 / 81.4 / 90.8 vs the best Flash numbers 40.1 / 55.4 / 74.7 / 84.5 (different routers, so not paired-tested here; gaps of 6–15 points on 2,000 questions). It was already so on version 1's trees (k-means: e5-centroid 45.8 / 57.5 / 75.9 / 86.7 vs Flash 38.9 / 49.1 / 69.2 / 80.6). Likely cause: e5-centroid scores a category by the mean of *all* its members' embeddings, while Flash sees only its label (an exemplar's title and first sentence plus a few more titles, e = 5). So the decision model's routing is not yet adding value over embedding routing at this level, and that matters more than which tree wins under Flash.

Held-out questions: not yet (decided 2026-12-07). Keep improving on dev first; `tune_fit` / `tune_confirm` stay unseen until then (`route.py --split <name>` writes to `routing_<name>/`, ready for that).

Commands (from `jev_rag/`):

```bash
# matched k-means trees (CPU), then dev routing
k=$(sbatch --parsable slurm/split-kmeans.sub --run pilot10k --name split2 --match-leaves)   # embedding_tree_split2_matched.json
f=$(sbatch --parsable slurm/baseline.sub --run pilot10k --match jev_split2)                 # embedding_tree_flat_split2.json
sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k --tree embedding_split2_matched
sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k --tree embedding_split2_matched
sbatch --dependency=afterok:$f slurm/route-e5.sub    --run pilot10k --tree embedding_flat_split2
```

Table: `scripts/route.py --run pilot10k --table`.

Caveats: the k-means baseline has 132 leaves against jev's 182 (split2: 135 vs 269; matched baselines above); jev trees are now paired against each other in the table. Dev questions only (the same 2,000 used throughout version 2).

## More titles: richer labels for Flash (agreed 2026-12-08, ran 2026-12-08)

**Question:** on the same tree, e5-centroid beats Flash by 5–7 points at every budget (jev_split2: 46.3 / 62.0 / 79.8 / 90.0 vs 40.1 / 55.4 / 74.7 / 84.5). e5-centroid scores a category by the mean of all its ~58 pages; Flash sees a label of 5 exemplars (the pivot's title and first sentence, then 4 titles). Is Flash losing because it sees too little of each category?

**Change:** labels only, no rebuild. Each category (and each child) is shown by **15 exemplars**: the build's 5 first, in their order, then its other members by their stored score (jev: Flash's membership probability; k-means: cosine to the centroid), the same rule on both trees. Same format (`pivot_sentence`): the pivot's title and first sentence, then "Also:" and 14 titles. Categories and memberships unchanged. The root context grows from ~55 to ~100 tokens per category (~12k tokens for 126 categories, under Flash's 30,720).

**Routing:** the roots (jev_e15, embedding_e15) are routed first, and the split trees reuse *those* root scores (`--root`), so both levels see the new labels. e5-centroid does not read labels, so its numbers stand as they are.

**Read:** jev_split2_e15 vs jev_split2 and vs e5-centroid's 46.3 / 62.0 / 79.8 / 90.0; the same for the matched k-means tree. If Flash closes most of the gap, the gap is what Flash sees (then try e = 25, or first sentences for more exemplars); if not, it is the model (then the 27B check). Also whether the jev tree's lead over matched k-means holds.

Commands (from `jev_rag/`):

```bash
r=$(sbatch --parsable slurm/relabel.sub --run pilot10k --trees jev embedding jev_split2 embedding_split2_matched --e 15)
j=$(sbatch --parsable --dependency=afterok:$r slurm/route-flash.sub --run pilot10k --tree jev_e15)
e=$(sbatch --parsable --dependency=afterok:$r slurm/route-flash.sub --run pilot10k --tree embedding_e15)
sbatch --dependency=afterok:$j slurm/route-flash.sub --run pilot10k --tree jev_split2_e15 --root jev_e15
sbatch --dependency=afterok:$e slurm/route-flash.sub --run pilot10k --tree embedding_split2_matched_e15 --root embedding_e15
```

Code: `src/jev_rag/relabel.py`, `scripts/relabel_tree.py`, `slurm/relabel.sub`; `--root` in `scripts/route.py`; tests in `tests/test_split.py`.

### Results (`pilot10k`, 2,000 dev questions, 2026-12-08)

Flash multiple choice, recall at equal pages read (e5-centroid on the same tree for reference; it does not read labels):

| Tree | labels | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| jev (root only) | 5 | 25.3 | 47.9 | 70.5 | 85.0 |
| jev (root only) | 15 | 27.5 | 45.9 | 70.8 | 84.5 |
| k-means (root only) | 5 | 38.9 | 49.1 | 69.2 | 80.6 |
| k-means (root only) | 15 | 41.3 | 52.6 | 71.0 | 82.2 |
| jev_split2 | 5 | 40.1 | 55.4 | 74.7 | 84.5 |
| jev_split2 | 15 | 41.8 | 56.0 | 74.0 | 84.0 |
| embedding_split2_matched | 5 | 40.0 | 54.1 | 71.1 | 79.4 |
| embedding_split2_matched | 15 | **45.3** | **58.9** | **75.1** | 81.5 |
| *e5-centroid, jev_split2* | | *46.3* | *62.0* | *79.8* | *90.0* |
| *e5-centroid, embedding_split2_matched* | | *54.1* | *65.8* | *80.8* | *89.7* |

Paired, 15 vs 5 titles: k-means trees better at every budget (matched: p ≤ 0.001 throughout; root: p ≤ 0.03); jev_split2 better only at 1% (p = 0.025), tied at 2–10%; jev root mixed (1% better, 2% worse). jev_split2_e15 vs embedding_split2_matched_e15: **1% worse (p = 0.017), 2% worse (p = 0.052), 5% tie (p = 0.38), 10% better (p = 0.023).**

- **More titles help Flash on the k-means trees (+2 to +5 points) and barely on the jev trees.** Likely reason: jev memberships were decided by Flash reading the 5-exemplar labels, so those labels already match what Flash routes by and more members add little; k-means members were never chosen against their labels, so 5 nearest-to-centroid titles under-describe them.
- **With equally informative labels, the jev tree's lead under Flash shrinks to 10% only.** The earlier 5% win (74.7 vs 71.1) was partly the k-means tree's weaker labels; at 1–2% k-means now leads.
- **Flash still trails e5-centroid by 5–8 points on both trees** (matched k-means: 45.3 / 58.9 / 75.1 / 81.5 vs 54.1 / 65.8 / 80.8 / 89.7). Richer labels closed about a third to a half of the gap on k-means and none on jev. So what Flash sees explains part of the router gap, not all of it.

## k-means++ seeding (TODO J5e a; agreed 2026-12-08, ran 2026-12-09 as `pilot10k-pp`)

**Idea:** random pivots land in proportion to density, so big topics get many pivots (which merge away) and rare topics get none (their pages fall into broad catch-all categories). Seed instead like k-means++, with Flash's "None" as the distance.

**Method** (`build.seeding.method: plusplus`; everything after seeding unchanged):
1. 20 random pivots.
2. Each round, 1,000 other pages (sampled) answer the assign question with a "None" option added: `Choose "None" if no reference page is similar in topic. Which reference page is this page most similar to in topic?`
3. 20 new pivots are drawn without replacement in proportion to P(None) (power 1; k-means++ uses distance squared, gentler here on odd pages).
4. Repeat until r = 200 (9 rounds, ~9,000 questions: about one more assign pass).

**The check comes with it:** each round logs how P(None) is spread (mean, median, 90th percentile, share where None is the top choice, the picked pages' P(None), and its correlation with 1 − P(top pivot)). If P(None) is flat (Flash rarely picks None), the draw is close to random and the build will look like v1; the log says so before reading any routing.

**Comparison:** the root against v1 (`pilot10k`), same settings except seeding, with `final_cleanup_passes=0` as in v1; each against a k-means tree with the same number of categories. Watch the size distribution first (largest categories, 10 largest's share; v1: largest 758, 10 largest 31.7%), then recall at equal pages read. On the synthetic corpus (fake decider, one topic 16× the others), it covers 4.0 of 5 topics with 5 pivots vs 2.6 for random.

Commands (from `jev_rag/`):

```bash
b=$(sbatch --parsable slurm/build-flash.sub --run pilot10k-pp --pages splits/pilot_pages.txt \
      --set build.seeding.method=plusplus --set build.final_cleanup_passes=0)
k=$(sbatch --parsable --dependency=afterok:$b slurm/baseline.sub --run pilot10k-pp)
sbatch --dependency=afterok:$b slurm/route-flash.sub --run pilot10k-pp --tree jev
sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k-pp --tree embedding
sbatch --dependency=afterok:$b slurm/route-e5.sub    --run pilot10k-pp --tree jev
sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k-pp --tree embedding
```

Code: `Builder.seed_plusplus` in `src/jev_rag/build.py`, `build.seeding` in `config.yaml`; tests in `tests/test_build.py`.

### Results (`pilot10k-pp` vs `pilot10k`, 2,000 dev questions, 2026-12-09; build job 718467)

**P(None) carries signal.** The pages drawn as new pivots had P(None) 0.54 vs a mean of 0.30 in round 1, and 0.24 vs 0.05 in round 9; P(None) correlates 0.57–0.91 with 1 − P(top pivot). "None" was the top choice for 39% of sampled pages in round 1 and 10% in round 9, so coverage improved as intended.

**But the categories are fewer and more uneven.**

| | v1 `pilot10k` | `pilot10k-pp` |
|---|---|---|
| Categories | 126 | 111 |
| Largest | 758 | 938 (Horror fiction), then 847 (Single (music)), 573 (Judy Garland) |
| 10 largest hold | 31.7% | 41.3% |

**Recall at equal pages read (1 / 2 / 5 / 10%):**

| Router | Tree | v1 `pilot10k` | `pilot10k-pp` |
|---|---|---|---|
| flash-choice | jev | 25.3 / 47.9 / 70.5 / 85.0 | 22.1 / 29.2 / 65.2 / 79.8 |
| flash-choice | k-means (same count) | 38.9 / 49.1 / 69.2 / 80.6 | 34.7 / 47.8 / 69.0 / 81.3 |
| e5-centroid | jev | 25.6 / 44.8 / 73.2 / 86.7 | 23.2 / 29.2 / 66.7 / 79.9 |
| e5-centroid | k-means (same count) | 45.8 / 57.5 / 75.9 / 86.7 | 42.6 / 56.5 / 75.4 / 86.2 |

- k-means++ is worse than v1 at every budget, under both routers; worst at 2% (−18.7 under Flash), where the top category alone (3.3% of pages on average, vs 2.1% in v1) often does not fit.
- Within the run, Flash on jev now loses to k-means at 1–5% (p ≤ 0.008) and ties at 10% (p = 0.22); in v1 it tied at 2–5% and won at 10%.
- Counted by categories instead (recall@k), k-means++ looks better (Flash @1: 52.8 vs 49.0), only because its categories are bigger.
- No paired test across runs (separate builds); the gaps at 2–10% are far larger than the within-run differences that reach significance. One build each, so build-to-build noise is not measured.

**Reading.** Seeding did what it was built to do (cover rare topics), and that is the wrong target for recall at equal pages read. Random pivots land in proportion to density, which spreads the dense topics over many pivots; diverse pivots leave the dense topics (fiction, music singles) with few, and those become the largest categories. What matters here is balanced sizes, not coverage. This also argues against J5e (b), the leader algorithm, which targets coverage the same way (and resembles v2c, which also made fewer, larger categories). Not worth splitting this tree like split2: the split would have to undo a worse root.

**Note (2026-12-15):** this verdict is for k-means++ as an *unsplit* root. It was re-tried with splitting on 30k ("k-means++ root on 30k, split"), where it came out ahead of the random root at 1–2%, and `pilot30k-pp` became the root for all later 30k work. That choice is unverified: one build per seeding, compared on dev, no seed noise measured (see "Results on 30k").

## Recursive splitting (TODO J5d; agreed 2026-12-12, ran 2026-12-13 as `jev_split2r`)

**Why:** split and split2 split the root's large categories once ("Depth: one extra level", Decisions above), so split2 still has leaves far over max_leaf = 218 (History of the United States 367, Drama 339, Can't Get You Out of My Head 300, Patrick Dempsey 226). Large leaves are what cost recall at 1–2% of pages read, where jev_split2 ties or trails matched k-means.

**Method** (`split_tree.py --from split2 --name split2r`):
- Start from `tree_split2.json` unchanged; every leaf still over max_leaf is split by the same `split_node` with split2's settings (max_leaf 218, r = members / 25, merge floor r / 2; all read from split2's stats).
- New children over max_leaf are split again, down to 6 levels (in practice: until none remain).
- Guard: a child that kept more than 90% of its parent's pages is not split again (the split did not take; repeating it recurses on nearly the same pages). Leftovers are listed in `stats.split.not_split` and printed.

**Routing, level by level** (generalizes the two-level rule; with two levels it is the same):
- leaf score = product of P(child | parent) down its path, P(root category) from `routing/jev__flash-choice.json`;
- at each depth, a split category's children are asked for the questions that rank it among their top 10 categories of that depth by path score; otherwise its score is spread evenly over its children.
- The level-2 questions are the same as jev_split2's (same root scores, same contexts), so jev_split2r vs jev_split2 isolates the extra levels.
- `child_accuracy` is reported by depth.

**Comparison:** jev_split2r vs k-means split to as many leaves (`--kmeans --match-leaves`, two levels: the k-means root is already even, so it needs no deeper levels to reach the same leaf size; memberships matched as before), and vs jev_split2. Watch 1–2% of pages read. Expect a modest change: only the few leaves over 218 (~4) are split. If it helps, a lower max_leaf (`--max-leaf 120`, new `--name`) splits more.

Commands (from `jev_rag/`):

```bash
s=$(sbatch --parsable slurm/split-flash.sub --run pilot10k --from split2 --name split2r)
k=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run pilot10k --name split2r --match-leaves)
sbatch --dependency=afterok:$s slurm/route-flash.sub --run pilot10k --tree jev_split2r
sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k --tree embedding_split2r_matched
sbatch --dependency=afterok:$s slurm/route-e5.sub    --run pilot10k --tree jev_split2r
sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k --tree embedding_split2r_matched
```

Code: `split_jev` (`max_depth`), `categories_at`, `node_scores`, `path_scores` in `src/jev_rag/split.py`; `--from`, `--max-depth` in `scripts/split_tree.py`; tests in `tests/test_split.py` (`test_split_jev_recursive`, `test_leaves_and_scores_at_any_depth`, `test_route_script_three_levels_end_to_end`).

### Results (`pilot10k`, 2,000 dev questions, 2026-12-13)

**The split (5.5 min):** 5 leaves were over 218; 8 splits in all (3 at depth 3), **309 leaves, depth 4**, sizes 2/29/219 (mean 52.7; split2: 269 leaves, 2/33/367, mean 58.3). One leaf was left over max_leaf: Wah-Wah's child (219 of 241 pages, did not shrink). The same pattern as split and split2: **each split peels off small children and leaves one large core** (History of the United States 367 → largest child 244 → 194; Drama 339 → 272 → 199; Hey Joe 300 → 241 → 219; Michael Fassbender 226 → 201). The matched k-means tree: 102 root categories split, 309 leaves, sizes 9/53/95 (mean 52.7). So the jev tree's largest leaves are ~2× k-means's largest.

Recall at equal pages read (1 / 2 / 5 / 10%):

| Router | jev_split2 | **jev_split2r** | k-means, 269 leaves | k-means, 309 leaves |
|---|---|---|---|---|
| flash-choice | 40.1 / 55.4 / 74.7 / 84.5 | **42.4 / 56.2 / 74.9 / 84.2** | 40.0 / 54.1 / 71.1 / 79.4 | 41.9 / 55.4 / 71.8 / 79.9 |
| e5-centroid | 46.3 / 62.0 / 79.8 / 90.0 | 48.4 / 63.0 / 81.2 / 90.4 | 54.1 / 65.8 / 80.8 / 89.7 | 56.8 / 67.3 / 81.7 / 90.1 |

Paired at equal pages read:
- **jev_split2r vs jev_split2, Flash:** 1% 48/0 (p < 0.001), 2% 23/5 (p = 0.001), 5% 23/19 (p = 0.64), 10% 14/22 (p = 0.24). The gain is small and one-sided where expected (smaller leaves cost fewer pages), nothing at 5–10%. e5-centroid also improves at 1–5%.
- **jev_split2r vs k-means with 309 leaves, Flash:** 1% 427/415 (p = 0.71), 2% 420/403 (p = 0.58), 5% 342/280 (p = 0.014), 10% 291/206 (p < 0.001). The same verdict as split2 vs its matched k-means: tie at 1–2%, jev better at 5–10%. k-means gains about as much from the extra leaves.
- **e5-centroid:** k-means better at 1% (282/448) and 2% (262/348), tie at 5–10%; unchanged.

**Reading.** Splitting the last large leaves helps a little, but it does not change the comparison with k-means, because k-means also improves with more leaves. max_leaf = 218 is now the binding limit: every jev split stops at a core of ~200 pages, about 2× the largest k-means leaf. Next, if any: `--max-leaf 100` from split2r (splits the ~200-page cores and other leaves over 100; same commands with a new `--name`), with its own matched k-means. The peel-off pattern suggests the split will again leave cores just under the new max_leaf.

## Parent-aware child prompts (TODO J5f; agreed 2026-12-13, ran 2026-12-13 as `split2pc`, `split2pcb`)

**Why:** every split so far ran the root's prompts unchanged, and none of them know that the pages already share a topic. Inside a category that shared topic is the most obvious common ground, so each step drifts back to it: assign compares pages mostly on the parent topic (near-ties), represent ("what the pages in this group have in common") picks the most general page, and in the final membership the child labelled like its parent absorbs most pages. split2r shows it: the 244-page child of History of the United States is labelled "History of the United States" again, and so is its 194-page child. Children should be described by what separates them, not by what they share.

**Baseline, measured on the existing splits** (`--cores`, 2026-12-13): the largest child keeps on average 74% of its parent in split, 60% in split2 and 66% in split2r (over half in 16/19, 13/19 and 21/27 splits), and its label includes the parent's pivot in 12/19, **14/19** and **19/27** splits. In about three splits out of four, the parent's own pivot page comes back as the largest child's label.

**Method** (`split_tree.py --parent-context`, config `build.parent_context`), only in child splits:
- Every header (assign, represent, candidates, member test, membership) opens with `All pages below belong to this category: {parent label}`: shared context, so fast mode reuses it.
- The questions ask about what is left: assign "Apart from the topic all these pages share, which reference page is this page most similar to?"; represent "All these pages share the category's topic. Which page best represents what the pages in this group have in common beyond that topic?"; membership "Apart from the topic all these pages share, which subcategory does this page belong to?"; likewise the merge test.
- Variant `--bar-parent`: the parent's 5 label pages may not become a child's pivot or label pages (unless a child holds nothing else), so the parent's overview page cannot come back as a child label. Run as a second tree to see which change does the work.
- Routing unchanged (same root scores, child questions with the usual header), so only the build differs from split2.

**Comparison:** both against split2 (same root, max_leaf 218, the same 19 categories, r = members / 25, floor r / 2; only the prompts differ) and against k-means with as many leaves. First the split itself: how much of its parent the largest child keeps, and how often that child keeps the parent's pivot (printed by the split job; for existing trees, `--cores`). Then recall at equal pages read, mainly 1–2%. Caveat: with the shared topic set aside, the model may split along a facet questions do not follow (era, region, kind of page); only routing shows that.

Commands (from `jev_rag/`):

```bash
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
$DRAG_DIR/.venv/bin/python scripts/split_tree.py --run pilot10k --cores split split2 split2r   # baseline, light

for v in "split2pc --parent-context" "split2pcb --parent-context --bar-parent"; do
  set -- $v; n=$1; shift
  s=$(sbatch --parsable slurm/split-flash.sub --run pilot10k --name $n --pages-per-pivot 25 --floor-ratio 0.5 "$@")
  k=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run pilot10k --name $n --match-leaves)
  sbatch --dependency=afterok:$s slurm/route-flash.sub --run pilot10k --tree jev_$n
  sbatch --dependency=afterok:$k slurm/route-flash.sub --run pilot10k --tree embedding_${n}_matched
  sbatch --dependency=afterok:$s slurm/route-e5.sub    --run pilot10k --tree jev_$n
  sbatch --dependency=afterok:$k slurm/route-e5.sub    --run pilot10k --tree embedding_${n}_matched
done
```

Code: `child_settings(parent_label=...)`, `split_jev(parent_context, bar_parent)`, `core_stats` in `src/jev_rag/split.py`; `Builder.barred` in `src/jev_rag/build.py`; tests `test_parent_aware_child_settings`, `test_split_with_parent_context_and_barred_label_pages`.

### Results (`pilot10k`, 2,000 dev questions, 2026-12-13; jobs 913703–913735)

**The splits (~10 min each):** the same 19 categories as split2.

| Split | children per split | largest child keeps (mean / median) | over half | core keeps parent's pivot | leaves | leaf sizes min/median/max |
|---|---|---|---|---|---|---|
| split2 | 8.5 | 60% / 61% | 13 | 14 | 269 | 2/33/367 |
| split2pc (parent-aware) | 5.2 | 77% / 86% | 17 | 16 | 205 | 2/43/741 |
| split2pcb (+ parent label pages barred) | 5.3 | 76% / 78% | 17 | **0** | 207 | 2/46/594 |

Several splits ended with a single child (House of the Rising Sun in split2pc; Colorado River, List of Arrow characters, Film studio in split2pcb), and Can't Get You Out of My Head (758 pages) kept a 741-page child in split2pc. The k-means trees were matched to 206 and 207 leaves.

Recall at equal pages read (1 / 2 / 5 / 10%):

| Router | jev_split2 | jev_split2pc | jev_split2pcb | k-means, 206 leaves |
|---|---|---|---|---|
| flash-choice | **40.1 / 55.4 / 74.7 / 84.5** | 32.9 / 53.1 / 70.5 / 82.5 | 34.0 / 53.2 / 69.8 / 81.5 | 38.2 / 53.7 / 71.7 / 80.8 |
| e5-centroid | **46.3 / 62.0 / 79.8 / 90.0** | 37.2 / 56.2 / 78.0 / 88.3 | 38.4 / 58.2 / 76.4 / 88.8 | 49.1 / 62.5 / 79.8 / 88.8 |

- **vs split2, Flash:** split2pc worse at every budget (1% 61/204, 2% 77/122, 5% 64/146, 10% 58/99; all p ≤ 0.002); split2pcb likewise. e5-centroid also worse, so the groups themselves are worse, not only their labels.
- **vs its matched k-means, Flash:** split2pc worse at 1% (356/462, p < 0.001) and tied at 2–10% (p ≥ 0.13): the 5–10% lead split2 had is gone.
- **split2pcb vs split2pc:** no difference under Flash (p ≥ 0.10).

**Reading.** The hypothesis was that the parent's topic returns as the core because the prompts drift back to it. Barring the parent's label pages shows the returning label is a symptom: with the parent's pivot excluded (0/19), one child still keeps ~76% of the parent. Adding the parent's label and "apart from the shared topic" made Flash group the pages less, not more: fewer children, and more single-child splits (pages piled into one child and the rest fell under the 5-page cleanup). Likely Flash, a 4B model trained on plain choice questions, does not act on the "apart from" instruction, and the long shared header makes every option look like the parent. **Where the core forms is still open:** at assign (pages pick a pivot) or at the final membership (pages re-pick among labels). The saved build calls (`calls_split2.jsonl`) hold both answers per page, so this can be measured on CPU without a new run.

## Bigger pilot: 30k pages (TODO J5g; agreed 2026-12-14, ran 2026-12-14, results at the end of this section)

**Why:** effects under ~3 points are within plausible build noise on `pilot10k`, and the noise is worst where splitting acts: 1% of the pages is 100 pages (1–2 leaves), and split effects come from 19 categories. The 10k pilot is also 80% gold pages (8,000 of 10,000; `splits/stats.json`), far denser in answers than the corpus.

**Design:** a superset, `splits/pilot30k_pages.txt` = the 10k pilot pages + 20,000 random other pages (seed 0; `scripts/extend_pilot.py`). Splits and `pilot_pages.txt` untouched; the same 2,000 dev questions, all gold pages included, so `pilot30k` compares directly with `pilot10k` and the change is corpus size (and a realistic share of non-gold pages, ~27% gold). Same settings: root r = 200, then split2's child settings, now recursive from the start (`--max-depth 6`, the split2r rule; max_leaf = 2 × the root's mean size, ~3× pilot10k's 218 since categories are ~3× larger). Each tree against its k-means tree matched in leaves.

**What it should show:** more categories split (more averaging over splits) and coarser budgets in leaves (1% = 300 pages), so the 1–2% comparisons should be steadier; whether jev vs matched k-means holds at a realistic gold share. Cost: the root build ~3× pilot10k's (assign and membership grow with pages), splits ~3×, routing unchanged (it scales with questions).

Commands (from `jev_rag/`; light first step on the login node):

```bash
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
$DRAG_DIR/.venv/bin/python scripts/extend_pilot.py --pages 30000      # writes splits/pilot30k_pages.txt
R=pilot30k
b=$(sbatch --parsable slurm/build-flash.sub --run $R --pages splits/pilot30k_pages.txt)
k=$(sbatch --parsable --dependency=afterok:$b slurm/baseline.sub --run $R)
rj=$(sbatch --parsable --dependency=afterok:$b slurm/route-flash.sub --run $R --tree jev)
rk=$(sbatch --parsable --dependency=afterok:$k slurm/route-flash.sub --run $R --tree embedding)
sbatch --dependency=afterok:$b slurm/route-e5.sub --run $R --tree jev
sbatch --dependency=afterok:$k slurm/route-e5.sub --run $R --tree embedding
s=$(sbatch --parsable --dependency=afterok:$b slurm/split-flash.sub --run $R --name split2r --pages-per-pivot 25 --floor-ratio 0.5 --max-depth 6)
ks=$(sbatch --parsable --dependency=afterok:$s:$k slurm/split-kmeans.sub --run $R --name split2r --match-leaves)
sbatch --dependency=afterok:$s:$rj slurm/route-flash.sub --run $R --tree jev_split2r
sbatch --dependency=afterok:$ks:$rk slurm/route-flash.sub --run $R --tree embedding_split2r_matched
sbatch --dependency=afterok:$s slurm/route-e5.sub --run $R --tree jev_split2r
sbatch --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2r_matched
```

Then `bash scripts/collect.sh pilot30k split2r` and push (`results/pilot30k/`).

### k-means++ root on 30k, split (agreed 2026-12-14, not run)

**Why:** k-means++ lost on `pilot10k` at equal pages read because of its big categories, but at equal k (no page penalty) it routed better (Flash, jev: 52.8 / 76.5 / 85.0 / 92.2 at k = 1 / 3 / 5 / 10 vs v1's 49.0 / 72.7 / 80.8 / 90.2, with 111 categories vs 126 and more pages kept). Once large categories are split a level down, the root's cost is decisions rather than pages, so the k-means++ root may win end to end. Caveats: fewer options alone make the root choice easier, and the splits inherit the big categories (the peel-off core).

**Design:** `pilot30k-pp` = the same 30k pages, root with `build.seeding.method=plusplus`, otherwise as `pilot30k` (both with the default final cleanup), then the same recursive split with **the same max_leaf as pilot30k's split** (`--max-leaf-from pilot30k:split2r`), its own matched k-means, and routing. Children use random pivots (k-means++ inside splits would need its start and round sizes scaled to r = 10–40, and may worsen cores). Compared: jev_split2r on each run at equal pages read (same questions; paired test computed across the two runs' result files), and each against its matched k-means.

Commands (from `jev_rag/`, after `extend_pilot.py`; `S30` = the job id of pilot30k's split-flash job, from `squeue -u $USER`):

```bash
R=pilot30k-pp; S30=<pilot30k split job id>
b=$(sbatch --parsable slurm/build-flash.sub --run $R --pages splits/pilot30k_pages.txt --set build.seeding.method=plusplus)
k=$(sbatch --parsable --dependency=afterok:$b slurm/baseline.sub --run $R)
rj=$(sbatch --parsable --dependency=afterok:$b slurm/route-flash.sub --run $R --tree jev)
rk=$(sbatch --parsable --dependency=afterok:$k slurm/route-flash.sub --run $R --tree embedding)
sbatch --dependency=afterok:$b slurm/route-e5.sub --run $R --tree jev
sbatch --dependency=afterok:$k slurm/route-e5.sub --run $R --tree embedding
s=$(sbatch --parsable --dependency=afterok:$b:$S30 slurm/split-flash.sub --run $R --name split2r --max-leaf-from pilot30k:split2r --pages-per-pivot 25 --floor-ratio 0.5 --max-depth 6)
ks=$(sbatch --parsable --dependency=afterok:$s:$k slurm/split-kmeans.sub --run $R --name split2r --match-leaves)
sbatch --dependency=afterok:$s:$rj slurm/route-flash.sub --run $R --tree jev_split2r
sbatch --dependency=afterok:$ks:$rk slurm/route-flash.sub --run $R --tree embedding_split2r_matched
sbatch --dependency=afterok:$s slurm/route-e5.sub --run $R --tree jev_split2r
sbatch --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2r_matched
```

Then `bash scripts/collect.sh pilot30k-pp split2r` and push.

### Results on 30k (2026-12-14; `results/pilot30k/`, `results/pilot30k-pp/`)

All 24 jobs completed (root builds 5.9 h and 4.6 h, splits 1.8 h and 2.3 h, one A6000 each).

**The trees.** Roots: jev 115 categories (pilot30k) and 145 (pilot30k-pp, k-means++ seeding: more categories here, unlike pilot10k's 111); each k-means root has as many. max_leaf = **702** (2.3% of the pages, the same share as pilot10k's 218; pilot30k-pp reuses it). Splits:

| | splits | children per split | largest child keeps (mean / median) | over half | keeps parent's pivot | leaves |
|---|---|---|---|---|---|---|
| pilot30k split2r | 16 | 28.8 | 36% / 26% | 4 | 6 | 560 |
| pilot30k-pp split2r | 17 | 28.4 | 40% / 44% | 5 | 6 | 610 (depth 3, sizes 5/34/702, mean 81.6) |
| pilot10k split2r (for reference) | 27 | | 66% | | 19 | 309 |

r = members / 25 now gives 30–70 pivots per split instead of 5–15, and the peel-off core shrank (66% → 36–40%), but some remain (Actor 1,408 → largest child 1,313, 93%). Leaves still reach max_leaf: a 702-page leaf counts 351 pages when it holds the gold page, more than the whole 1% budget (300 pages).

**Recall at equal pages read, Flash multiple choice** (1 / 2 / 5 / 10%; McNemar jev_split2r vs matched k-means, first tree only / second only):

| run | jev root | k-means root | jev_split2r | k-means, matched leaves | jev_split2r vs matched |
|---|---|---|---|---|---|
| pilot30k | 21.4 / 37.2 / 68.1 / 83.5 | 34.5 / 52.3 / 69.4 / 82.1 | 39.6 / 55.0 / 71.5 / 80.3 | **48.4 / 60.5 / 74.9 / 83.1** | k-means better at every budget (327/502, 335/443, 289/358 p = 0.007, 221/276 p = 0.015) |
| pilot30k-pp | 24.4 / 43.7 / 65.8 / 84.9 | 38.4 / 51.0 / 70.1 / 79.6 | **45.6 / 59.5 / 72.7 / 80.0** | 46.9 / 59.2 / 71.8 / 79.3 | **tie** at every budget (p = 0.39, 0.85, 0.47, 0.57) |
| pilot10k (split2r) | 25.3 / 47.9 / 70.5 / 85.0 | | 42.4 / 56.2 / 74.9 / 84.2 | | tie at 1–2%, jev better at 5–10% |

e5-centroid: matched k-means better than jev_split2r at 1–2% in both runs (58.2 vs 47.6 and 60.8 vs 52.0), tie at 5–10%. Same pattern as pilot10k.

**At equal k, the jev leaves route far better.** Flash recall@k, jev_split2r vs matched k-means: 39.1 vs 27.0 at k = 1, 74.6 vs 66.0 at k = 10 (pilot30k; pilot30k-pp 41.6 vs 27.0, 75.9 vs 62.8; all p < 0.001). But the top jev leaves are larger: k = 1 reads 1.0% of the pages vs 0.3%. The size penalty that splitting was meant to remove is back, one level down.

**Splitting costs at 10% under Flash.** jev root vs jev_split2r at 10% of pages: 83.5 vs 80.3 (pilot30k, root better 188/124) and 84.9 vs 80.0 (pilot30k-pp, 178/81). With ~29 children per split, routing among children loses questions that the root already sent to the right category (Flash recall@10: root 91.6, split 74.6). The k-means tree does not lose this way (82.1 → 83.1).

**k-means++ root vs random (jev_split2r, Flash):** +6.0 / +4.5 / +1.2 / −0.3 at 1 / 2 / 5 / 10%. These are different trees, so no McNemar test. The unpaired standard error of a difference is ~1.6 points (conservative: the questions are the same), so +6.0 and +4.5 are beyond question sampling, while 5–10% is a tie. Caveat: one build each, so seeding cannot be separated from build noise. The two matched k-means trees differ by 1.5 points at 1% (48.4 vs 46.9), with different leaf counts. **Note (2026-12-15):** on this comparison alone, `pilot30k-pp` became the root for every later 30k experiment (k-means shapes, split2rc, split2t/t2, J5h, J5m). It was chosen by its dev results, and the gap has not been checked against a second build: k-means++ vs random stays unverified until a second random-root build (or seed) is run, and later 30k results inherit the choice.

**Reading.** At a realistic gold share, the jev hierarchy is at best **on par** with the k-means hierarchy of equal leaf count (k-means++ root) and otherwise behind (random root), under the router that favours it. pilot10k's 5–10% advantage did not carry over. Two problems remain, both fixable in the split rather than the root: (1) leaves up to max_leaf = 702 pages, too big for a 1% budget; (2) child routing among ~29 children loses questions at 10%. Next, if any: continue from split2r with a lower max_leaf (`--from split2r --max-leaf 300`, about 1% of the pages), with its own matched k-means; and a coarser fan-out (`--pages-per-pivot 50`) to ease child routing. **Note (2026-12-15):** read at 5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15 (with the fan-out and max_leaf there).

## k-means baselines of other shapes (agreed 2026-12-14, ran 2026-12-14 on `pilot30k-pp`)

**Why:** the matched k-means tree took its root size from the jev root (145). The baseline should be the best k-means hierarchy for the budget, not one shaped after the jev tree. Budget: the same leaves (610) and total memberships as jev_split2r. Standard shapes, no jev input except the leaf count (literature, from memory: fixed-branching hierarchical k-means, Nistér & Stewénius 2006; shallow-wide label trees beat deep ones when routing errs, Bonsai 2020; flat IVF):

- `embedding_flat_split2r`: flat, 610 clusters (`baseline_tree.py --match jev_split2r`; e5 only, over Flash's 255 options);
- `embedding_split2r_matched_root25`: a 25-category k-means root (`baseline_tree.py --k 25`), split to 610 leaves (`split_tree.py --kmeans --match-leaves --kmeans-root root25`; ~24 children each);
- `embedding_split2r_matched_root100`: the same from a 100-category root (608 leaves, ~6 children each);
- for reference, the existing `embedding_split2r_matched` (145 roots, ~4 children).

Flash on a split k-means tree reuses its own root's scores (`embedding_root25`, `embedding_root100`, routed first). All CPU builds took under 1 min; Flash routing 4–17 min, e5 10–19 min.

**Recall at equal pages read** (1 / 2 / 5 / 10%; McNemar jev_split2r vs each, first tree only / second only):

| tree | Flash | jev_split2r vs it (Flash) | e5-centroid |
|---|---|---|---|
| jev_split2r | 45.6 / 59.5 / 72.7 / 80.0 | | 52.0 / 67.0 / 82.2 / 91.5 |
| k-means flat, 610 | (not routable) | | **64.8 / 75.6 / 86.9 / 92.8** |
| k-means 25 × ~24 | 44.7 / 57.6 / 72.3 / 82.2 | tie (p = 0.52, 0.18, 0.78, 0.064) | 58.7 / 70.2 / 84.0 / 91.2 |
| k-means 100 × ~6 | **49.4 / 63.6 / 77.5 / 84.9** | k-means better everywhere (374/449 p = 0.010, 337/419 p = 0.003, 254/350, 189/287 p < 0.001) | 58.1 / 69.8 / 84.4 / 91.8 |
| k-means 145 × ~4 (matched) | 46.9 / 59.2 / 71.8 / 79.3 | tie | 60.8 / 71.9 / 85.0 / 91.1 |

Flash at the root alone (recall@1): k-means 25 categories 50.1, 100: 42.4, 145: 36.9; the jev root (145) 55.4. At equal category count the jev root routes far better (55.4 vs 36.9), but this does not carry through the split.

**Reading.**
- **Under Flash, the best k-means shape (100 × ~6) beats the jev tree by 4–5 points at every budget.** "On par" (finding 10) held only against the k-means tree shaped after the jev root. Caveat: picking the best of three shapes on the same dev questions favours k-means a little, and the jev tree's shape was not tuned at all (its ~29 children per split came from our settings). **Note (2026-12-15):** read at 5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15.
- **Under e5, flat k-means beats every hierarchy**, as expected: an embedding router needs no tree, and every level only adds errors. The hierarchy question matters only for a router with an option limit (Flash).
- Shape matters for Flash, and mid-width wins: 25 roots make an easy root (recall@1 50.1) but ~24 children per split lose questions at the child level; 145 roots make a hard root. Same lesson for the jev tree: its splits have ~29 children.

**Next, if any:** give the jev tree a k-means-like shape before comparing again. Every root category split to the target leaf size with few children (seed about 2 × size / L pivots, merge floor size / L, so merging still decides the boundaries), a "match leaves" mode for `split_jev`, against the best k-means shape (100 × ~6) as the baseline. If the jev tree still trails at equal shape, its groups are worse for Flash; if it catches up, the gap was shape.

## Where the core forms, and contrastive labels (agreed 2026-12-14, not run)

**Diagnostic** (`scripts/split_diagnose.py`, CPU, reads `calls_<name>.jsonl` and the tree): per split, the largest group's share of the category's pages after assign, after merge (replayed from the logged picks, checked against the stored merge counts), after cleanup, at the final membership (top choice) and in the tree; and how much of the final core was already the largest assign / merged group. Tells which step makes the core: assign (a broad random pivot attracts most pages), merge, or the final membership (pages pick the broad label).

**Contrastive labels** (`build.contrastive`, off by default; `--set build.contrastive.enabled=true` on a split job). The parent-aware prompts asked Flash to set the shared topic aside ("apart from the topic…") and failed; this changes which pages become labels instead. Per cluster, its 10 most typical members (represent's probabilities) are scored by **typical × distinct**, where distinct = P(None) when the candidate picks among the *other* clusters' labels or "None" (its own label is left out: it is made of its exemplars, so a candidate would match itself). A broad page that fits other groups too (the magnet) scores low; a page clearly of this group only scores high. The top 5 become the label. Run twice per split: after assign (merging compares the new labels) and before the final membership (pages choose among them, so it acts on the final grouping whichever step formed the core). Cost: ~10 questions per cluster per pass, a few % of a split.

**Run:** `split2rc` on `pilot30k-pp` = split2r's settings (same max_leaf 702, r = members / 25, floor r / 2, depth 6) + contrastive labels; compared paired with jev_split2r (same root), and with the best k-means shape (100-category root) split to as many leaves. Watch first: the largest child's share (split2r: 40% mean, Actor 93%) and children per split.

```bash
R=pilot30k-pp
s=$(sbatch --parsable slurm/split-flash.sub --run $R --name split2rc --max-leaf 702 --pages-per-pivot 25 --floor-ratio 0.5 --max-depth 6 --set build.contrastive.enabled=true)
ks=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run $R --name split2rc --match-leaves --kmeans-root root100)
f=$(sbatch --parsable --dependency=afterok:$s slurm/route-flash.sub --run $R --tree jev_split2rc)
e=$(sbatch --parsable --dependency=afterok:$s slurm/route-e5.sub --run $R --tree jev_split2rc)
fk=$(sbatch --parsable --dependency=afterok:$ks slurm/route-flash.sub --run $R --tree embedding_split2rc_matched_root100)
ek=$(sbatch --parsable --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2rc_matched_root100)
sbatch --dependency=afterany:$f:$e:$fk:$ek slurm/collect.sub $R split2r split2rc -- --since 2026-12-14
```

## LLM-proposed subcategories: option B for splits (agreed 2026-12-14, not run)

**Why:** the proposal's option B ("small LLM categories", never built). In a split, Flash can only choose, so it cannot name the directions a category's pages differ in; told to set the shared topic aside it merged more (parent-aware prompts). A generative model asked for the subtopics of "Actor" names distinct ones by itself (by medium, era, country). The pages are still placed by Flash, and labels stay exemplar pages (LLM descriptions as labels hurt Flash: PILOT_V2.md v2d-0).

**Design** (`src/jev_rag/propose.py`; per level, two jobs, since Flash and Qwen live in different environments):

1. **Propose** (`scripts/propose_topics.py`, `slurm/propose.sub`; Qwen3-8B, greedy, thinking off; minutes): for every leaf over max_leaf, the LLM reads the category's label and 300 random members' titles and proposes up to b = size / 100 subcategories (3..30), each "Name: one sentence on which pages belong", distinct, similar in size, none covering the whole category, no "Other" (`build.proposer.prompt`). Written to `proposals_<name>.json` with the raw outputs.
2. **Split** (`split_tree.py --proposals <name>`; Flash): each page picks among the proposed subcategories or "None" (`assign_topic`); then as split2r: exemplar labels (represent), merge (members test, floor = topics / 2), cleanup, final membership over every page ("None" pages included). Logged per split: topics, None share, pages per topic.
3. **Next level:** children still over max_leaf are listed as "no proposal"; propose again from the new tree (`--from`) and split with `--from`.

**Run:** `pilot30k-pp`, max_leaf 702 (as split2r), two levels (`split2t`, then `split2t2` from it), against jev_split2r (paired, same root; `route.py` now pairs every split method with jev_split2r), and the best k-means shape (100-category root) split to as many leaves. Note b = size / 100 gives ~7–17 subcategories per split vs split2r's ~29 children: shape changes too.

```bash
R=pilot30k-pp
p1=$(sbatch --parsable slurm/propose.sub --run $R --name split2t --max-leaf-from pilot30k:split2r)
s1=$(sbatch --parsable --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2t --proposals split2t --floor-ratio 0.5)
p2=$(sbatch --parsable --dependency=afterok:$s1 slurm/propose.sub --run $R --name split2t2 --from split2t)
s2=$(sbatch --parsable --dependency=afterok:$p2 slurm/split-flash.sub --run $R --name split2t2 --from split2t --proposals split2t2 --floor-ratio 0.5)
ks=$(sbatch --parsable --dependency=afterok:$s2 slurm/split-kmeans.sub --run $R --name split2t2 --match-leaves --kmeans-root root100)
f=$(sbatch --parsable --dependency=afterok:$s2 slurm/route-flash.sub --run $R --tree jev_split2t2)
e=$(sbatch --parsable --dependency=afterok:$s2 slurm/route-e5.sub --run $R --tree jev_split2t2)
fk=$(sbatch --parsable --dependency=afterok:$ks slurm/route-flash.sub --run $R --tree embedding_split2t2_matched_root100)
ek=$(sbatch --parsable --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2t2_matched_root100)
dg=$(sbatch --parsable --dependency=afterok:$s2 slurm/diagnose.sub $R:split2t $R:split2t2)
sbatch --dependency=afterany:$f:$e:$fk:$ek:$dg slurm/collect.sub $R split2r split2rc split2t split2t2 -- --since 2026-12-14
```

### Results (2026-12-14; `results/pilot30k*/diagnose_*.txt`, `results/pilot30k-pp/routing.txt`)

**Where the core forms** (split_diagnose; mean over the replayable splits, one per run could not be replayed: a merge share stored rounded at τ):

| split | largest group after assign | after merge | after cleanup | final membership (top choice) | in the tree (with overlap) | final core already the largest assign / merged group |
|---|---|---|---|---|---|---|
| pilot10k split2 (18) | 26% | 43% | 43% | 53% | 60% | 28% / 57% |
| pilot30k split2r (15) | 11% | 19% | 19% | 31% | 37% | 18% / 36% |
| pilot30k-pp split2r (16) | 10% | 22% | 22% | 33% | 42% | 13% / 24% |
| pilot30k-pp split2rc (17) | 11% | 21% | 21% | 36% | 42% | 13% / 29% |

- **The core forms at the final membership, not at assign.** After assign the largest group holds ~10% of the category on 30k (no magnet among random pivots); merging doubles it (~20%); the final membership, where every page picks again among the finished labels, takes it to 31–36%, and the overlap rule (second memberships within a factor 2 of the top) to 37–42%. Most of the final core's pages were *not* in the largest assign group (13–18%), so the core is a new pile-up at the last step: pages re-choosing among labels converge on one.
- Examples: Actor (1,408 pages): 18% after merge → 84% at the final membership → 93% in the tree; Fiction (1,797): 9% → 58% → 68%.

**Contrastive labels (split2rc) did not help.** Flash moved most pivots to more distinctive pages, but the final pile-up is the same (36% vs 33% top choice, 42% vs 42% in the tree), and recall is unchanged: Flash at equal pages read 44.7 / 58.1 / 72.5 / 79.6 vs split2r's 45.6 / 59.5 / 72.7 / 80.0 (p = 0.16, 0.06, 0.76, 0.59). Against k-means with the 100-category root and as many leaves (657 vs 659): k-means 50.0 / 63.1 / 76.6 / 84.9, better at every budget (p ≤ 0.001). So which page labels a group is not what draws the pages: the act of re-choosing among all labels is. **Note (2026-12-15):** the recall comparisons here are read at 5 exemplars on both trees: k-means is under-described (e15 on pilot10k: +2–5 points for k-means, ~0 for jev), so the k-means rows are likely understated; superseded by J5m, read at 15; the build-side finding (the core is unchanged) does not depend on routing labels.

**LLM-proposed subcategories (split2t) did not run as intended:** a parser bug. Qwen copied the prompt's template line literally ("Name: Songs from specific films or musicals", description on the next line), every name parsed as "Name", each category kept one subcategory, and categories with fewer than 2 are not split, so split2t and split2t2 equal the root (145 leaves; their routing rows are the root's). Fixed: the parser accepts labelled fields over two lines (tests with the observed formats), `propose_topics.py --reparse` re-parses the saved raw outputs without the LLM, split_tree refuses proposals with no usable category, the prompt gives a concrete example line, and `proposals.txt` shows the raw output when parsing finds fewer than 2.

**Next, from the diagnostic:** the fix belongs in the final membership. Options, cheapest first: (a) keep the merged groups as the children (top choice = the group a page was assigned to; the membership pass only adds overlap), (b) a capacity-limited final membership: pages take their highest-probability child that still has room (e.g. at most 2 × the mean child size), using the probabilities already computed, so no new calls, (c) drop the overlap rule inside splits. (a) and (b) can be simulated on CPU from the logged calls (the membership rows hold every page's full distribution), rebuilt as trees and routed with e5 on CPU, before any GPU run.

## Final membership fixes, simulated (agreed 2026-12-14, ran 2026-12-14; results in RESULTS.md)

**Why:** the core forms at the final membership (above). Contrastive labels and parent-aware prompts change the labels; neither removed the core. It comes from the step's shape: every page re-chooses freely among labels of unequal breadth (merged groups are broader than unmerged ones), and uncertain pages fall to the most central label (hubness, as in nearest-neighbour search). Capacity limits: not doing (decided 2026-12-14).

**Variants** (`scripts/resplit_sim.py`; CPU, no model calls: the logged membership rows hold every page's distribution over its node's children). Each one changes only which children a page joins at every split node, top-down; children, labels and the root are the source tree's:
- **merged** (fix a): a page's main child is its group after merge, and the membership pass only adds overlap (dropoff rule as built: up to m − 1 more children within a factor 2 of the page's best). Pages whose group was dropped at cleanup take their top choice. The merge replay now retries with a share at τ decided the other way (stored rounded to 3 decimals), which recovers the split diagnose could not replay.
- **hub** (fix 3, hub correction): score_j = p_j / mean_j, mean_j = child j's mean probability over the node's pages (`--alpha` the exponent on mean_j, default 1); main child and overlap from the normalized scores. A label every page likes a little is discounted.
- **single** (no overlap; the proposal's single-membership ablation, never run before): every page joins only its top child at every split. Does the overlap rule help at equal pages read?
- **sample** (not deterministic): the main child is drawn from the page's distribution, seeds 0, 1, 2; overlap as built. Checks whether the core comes from argmax amplifying mild preferences or from confident choices, and how much one draw varies.
- Checks: a replay of the logged rule must reproduce the source tree exactly (the job stops otherwise). Pages a node never logged (a parent's change brought them in) join the child with the nearest e5 centroid (count printed).

**Comparison:** each rebuilt tree vs split2r, e5-centroid and e5-label at equal pages read (same leaves and labels, so only the memberships differ), plus the largest-child share. ~~Flash routing only for a variant that wins on e5.~~ (Dropped 2026-12-15: Flash is the router under test and e5 is reference only, so e5 cannot gate it; the variants are scored with Flash in "Final membership fixes with Flash", TODO J5o.) Caveat: e5-label's labels are unchanged, so it moves only through which leaf holds the gold page.

```bash
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
sbatch slurm/resim.sub pilot30k-pp split2r
```

**Result** (RESULTS.md, "Final membership fixes"): the replay reproduced split2r exactly; no variant changes e5 recall at equal pages read (single, merged and hub tie; sampling ~1 point worse). single cuts the largest child from 40% to 32% with no gain. **Not a verdict (2026-12-15):** e5 only, and the fixes target a Flash failure (questions routed to the broad core child) that e5-centroid routing does not share; open until the Flash scoring (J5o).

## Qwen labels, no re-choice: option B simulated (agreed 2026-12-15; dropped 2026-12-24, never run)

**Dropped (2026-12-24):** J5k tests the same idea as a real build, with Qwen labels instead of pivot-page anchored proposals, and `topics_exemplars` picked labels by e5, which was never part of the method. Kept for the record; do not submit.

**Why:** in split2t, Qwen's subcategories only seed the first grouping. The groups then get exemplar-page labels and every page re-chooses among them at the final membership, where the core forms again (split2t2: 23% after cleanup, 65% at the final membership). The exemplar labels also hurt the next level: Qwen is shown the child's pivot page as "the category" and anchors on it ([114, 9], a general music leaf labelled "List of cover versions of Led Zeppelin songs", got 17 Led Zeppelin cover subcategories; Flash said None for 99% of its pages and the split kept one child). Keeping Qwen's text as the labels and the first step as the placement removes both the re-choice and the anchoring.

**Variant** (`scripts/topic_sim.py`; CPU, no model calls: the logged assign_topic rows hold every page's distribution over the proposed subcategories and None). At every level-1 split category of split2t:
- **children:** one per proposed subcategory, labelled by its text ("Name: which pages belong").
- **placement:** the first step is final. None is dropped and the rest renormalized, so a page that chose None goes to its best subcategory; overlap by the usual dropoff rule over the same distribution (`topics`), or none (`topics_single`).
- **cleanup:** subcategories that are the top choice of fewer than 5 pages are dropped and their pages placed again among the rest.
- **topics_exemplars** (two label channels; agreed 2026-12-15): the same partition as `topics`, but each child is labelled by exemplar pages, picked as the k-means baseline picks them (the 5 pages, among those whose top choice it is, closest to their e5 centroid; same label format). e5 is a CPU stand-in here: the simulation makes no Flash calls, while a jev label is picked by Flash's represent step (the full build below does that). Qwen's text only makes the partition and Flash routes on page labels, as on the k-means trees that route well. In a real build, Qwen would keep its own text label per cluster for proposing the next level (never a pivot page; at the root, v2d-0's Qwen descriptions of the jev categories), and Flash would only ever see the exemplar labels. Level 1 cannot test that half.
- The root is the jev root (pivot-page labels); for `topics` / `topics_single` Flash sees the "described in one sentence" header for the children (`child_label_kind`), for `topics_exemplars` the usual page header; the root's scores are reused as for every split.

**Comparison:** `jev_split2t_topics` vs `jev_split2t_topics_exemplars` (same partition: which labels route better), and both vs `jev_split2t` (the same level-1 split as built: exemplar labels, re-choice; never routed before), Flash and e5 at equal pages read, plus the largest-child share; and vs a k-means tree with the 100-category root and as many leaves. Level 1 only: level 2 would need new proposals from the new labels.

**Caveats:** (1) LM descriptions as labels hurt Flash before (v2d-0, PILOT_V2.md), but there Qwen described groups Flash had formed around pages; here the text defines the category and the pages were placed against that same text. (2) The proposals are as made: facet lists (Popular music: "Songs with notable awards", …) and repetitions ("Animated Feature Films of the 1910s … 2020s") are kept. A better prompt (partition, no exemplar page as the category's name) is the next step if this works. (3) Pages are placed by one shared-context call per page over all subcategories plus None, as built.

```bash
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
ts=$(sbatch --parsable slurm/topicsim.sub $R split2t)
f0=$(sbatch --parsable slurm/route-flash.sub --run $R --tree jev_split2t)
e0=$(sbatch --parsable slurm/route-e5.sub --run $R --tree jev_split2t)
f1=$(sbatch --parsable --dependency=afterok:$ts slurm/route-flash.sub --run $R --tree jev_split2t_topics)
f2=$(sbatch --parsable --dependency=afterok:$ts slurm/route-flash.sub --run $R --tree jev_split2t_topics_single)
f3=$(sbatch --parsable --dependency=afterok:$ts slurm/route-flash.sub --run $R --tree jev_split2t_topics_exemplars)
f4=$(sbatch --parsable --dependency=afterok:$ts slurm/route-flash.sub --run $R --tree jev_split2t_topics_other)
ks=$(sbatch --parsable --dependency=afterok:$ts slurm/split-kmeans.sub --run $R --name split2t_topics --match-leaves --kmeans-root root100)
fk=$(sbatch --parsable --dependency=afterok:$ks slurm/route-flash.sub --run $R --tree embedding_split2t_topics_matched_root100)
ek=$(sbatch --parsable --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2t_topics_matched_root100)
sbatch --dependency=afterany:$ts:$f0:$e0:$f1:$f2:$f3:$f4:$fk:$ek slurm/collect.sub $R split2t -- --since 2026-12-15
```

## Qwen labels, two channels: the full build (TODO J5k; agreed 2026-12-15; ready 2026-12-24)

**Submit with the block in "J5k and J5l in one submission, with the Qwen change isolated" below** (2026-12-24: adds the 15-exemplar relabel, both k-means shapes and `--seed 1` for level-2 proposals). The per-experiment blocks here are the 2026-12-15 versions, kept for reference.

**Why:** the simulation above can only test level 1, and with proposals Qwen made from pivot pages. The full version gives every category two labels, each read by one model:
- **Qwen label** (read only by Qwen, to propose the next level): a text description. For a root category, one sentence Qwen writes from its 300 most typical titles (decision_rag's describe prompt, as v2d-0); for every child, the subcategory text that made it. Qwen never sees an exemplar page, so it cannot anchor on one (split2t's "List of cover versions of Led Zeppelin songs").
- **Routing label** (read only by Flash): exemplar pages picked by Flash's represent step over the child's own pages ("Which page best represents what the pages in this group have in common?", top 5), as every jev label. No embeddings in the build. Flash never routes on Qwen's text (text labels hurt Flash in v2d-0).

**One split** (`split_tree.py --proposals NAME --topics-final`; `Builder.split_topics_final`):
1. Qwen reads the category's Qwen label and 300 random member titles, and proposes up to b = size / 100 subcategories with the partition prompt (`build.proposer.prompt_partition`: every page in exactly one; one dimension; no facets every page has; no series differing only by a year, decade or name).
2. Flash places each page among the subcategories or "None" (one call per page, as split2t). This placement is final: None is dropped and the rest renormalized (a page that said None goes to its best subcategory), then the usual overlap rule (up to 2 more within a factor 2). Subcategories that are fewer than 5 pages' top choice are dropped and their pages placed among the rest. No represent, merge or re-choice: the step where the core forms is gone.
3. Each child gets its Qwen label (the subcategory text) and its routing label: one represent call per child over its own pages (top choices, sampled to 255), top 5 as exemplars. This is the only Flash step after placement, and it changes no membership.
4. **Guard** (`build.topic_guard`): if Flash said None for over 50% of the pages, fewer than 2 subcategories are kept, or one holds over 80% of the pages as top choice, the split is rejected: the category stays a leaf (`not_split`, "proposal failed: ..."), and the next level's propose round proposes for it again (a new title sample). split2t's Led Zeppelin leaf (None 99%) would have been rejected instead of kept as one child.

**Also fixed:** the parser read " | "-separated items with a dash in the name as one name ([114, 13] in split2t2, left unsplit); a colon now separates the name first.

**Run:** `pilot30k-pp`, max_leaf 702 as split2r and split2t, two levels: `split2q` (the root's 14 large categories), then `split2q2` (children still over 702, plus any rejected split). Compare at equal pages read, Flash and e5:
- `jev_split2q` vs `jev_split2t` (level 1: what the Qwen label, the partition prompt and a final first placement add);
- `jev_split2q2` vs `jev_split2t2`, `jev_split2r`, and k-means at as many leaves (145 and 100 roots), **read at 15 exemplars on both trees**;
- the largest-child share (does the core stay gone at level 2?), and per split the None share, kept subcategories and rejections (`proposals.txt`, the split log).

```bash
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
p1=$(sbatch --parsable slurm/propose.sub --run $R --name split2q --max-leaf-from pilot30k:split2r --qwen-labels)
s1=$(sbatch --parsable --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2q --proposals split2q --topics-final)
p2=$(sbatch --parsable --dependency=afterok:$s1 slurm/propose.sub --run $R --name split2q2 --from split2q --qwen-labels)
s2=$(sbatch --parsable --dependency=afterok:$p2 slurm/split-flash.sub --run $R --name split2q2 --from split2q --proposals split2q2 --topics-final)
f1=$(sbatch --parsable --dependency=afterok:$s1 slurm/route-flash.sub --run $R --tree jev_split2q)
e1=$(sbatch --parsable --dependency=afterok:$s1 slurm/route-e5.sub --run $R --tree jev_split2q)
f2=$(sbatch --parsable --dependency=afterok:$s2 slurm/route-flash.sub --run $R --tree jev_split2q2)
e2=$(sbatch --parsable --dependency=afterok:$s2 slurm/route-e5.sub --run $R --tree jev_split2q2)
ks=$(sbatch --parsable --dependency=afterok:$s2 slurm/split-kmeans.sub --run $R --name split2q2 --match-leaves --kmeans-root root100)
fk=$(sbatch --parsable --dependency=afterok:$ks slurm/route-flash.sub --run $R --tree embedding_split2q2_matched_root100)
ek=$(sbatch --parsable --dependency=afterok:$ks slurm/route-e5.sub --run $R --tree embedding_split2q2_matched_root100)
sbatch --dependency=afterany:$f1:$e1:$f2:$e2:$fk:$ek slurm/collect.sub $R split2q split2q2 -- --since 2026-12-15
```

## Other: keep the pages that fit no subcategory together (TODO J5l; agreed 2026-12-15; ready 2026-12-24)

**Submit with the block in "J5k and J5l in one submission, with the Qwen change isolated" below.**

**Why:** in option B, a page that answers "None" is sent to its best subcategory anyway, even when it fits none of them. That adds noise to children it doesn't belong to. Two ideas behind the ablation: (1) build the hierarchy the way it will be routed. A question about a page that fits no subcategory is easier to route to "the rest" than to a subcategory the page was forced into. (2) The leftovers may be easier to split among themselves at the next level than mixed in with everything that clusters easily.

**What changes** (`split_tree.py --topics-final --topics-other`; `split_topics_final(other=True)`): "None" is not dropped but becomes one more child, **Other**.
- Placement: the distribution keeps its None slot, so a page whose top choice is None goes to Other. The usual overlap rule runs over all slots, so a borderline page can be in a subcategory and in Other. Cleanup as before (Other too, if under 5 pages).
- Labels: Other's routing label is exemplar pages from Flash's represent step over its own pages, like any child. Its Qwen label is "<parent's Qwen label>, that fit none of these subcategories: A; B; C", so at the next level Qwen proposes for the leftovers alone.
- Guard: the None > 50% test is dropped (a large Other is allowed). Other counts toward the largest-child test (> 80%), so Led Zeppelin's 99% None is still rejected.

**Run:** `split2qo` uses the same level-1 proposals as `split2q` (`--proposals split2q`). Only None handling differs, so level 1 is a clean ablation. `split2qo2` gets its own proposals from split2qo's labels, including the Other children over 702 pages. Compare at equal pages read, Flash and e5:
- `jev_split2qo` vs `jev_split2q`, and `jev_split2qo2` vs `jev_split2q2` and k-means matched (145 and 100 roots), at 15 exemplars;
- per split: Other's share, whether Other children split at level 2 (rejections, None share there), and what share of misses route into or away from an Other child.

**Caveat:** Other's exemplars are a mixed bag by design, so its label is harder for Flash to read than a coherent child's. Flash still sees it beside its siblings, and a question that matches none of them may go there for that reason.

Submit after (or with) the J5k block above; it uses `$p1` from there, so paste it in the same shell:

```bash
s1o=$(sbatch --parsable --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2qo --proposals split2q --topics-final --topics-other)
p2o=$(sbatch --parsable --dependency=afterok:$s1o slurm/propose.sub --run $R --name split2qo2 --from split2qo --qwen-labels)
s2o=$(sbatch --parsable --dependency=afterok:$p2o slurm/split-flash.sub --run $R --name split2qo2 --from split2qo --proposals split2qo2 --topics-final --topics-other)
f1o=$(sbatch --parsable --dependency=afterok:$s1o slurm/route-flash.sub --run $R --tree jev_split2qo)
e1o=$(sbatch --parsable --dependency=afterok:$s1o slurm/route-e5.sub --run $R --tree jev_split2qo)
f2o=$(sbatch --parsable --dependency=afterok:$s2o slurm/route-flash.sub --run $R --tree jev_split2qo2)
e2o=$(sbatch --parsable --dependency=afterok:$s2o slurm/route-e5.sub --run $R --tree jev_split2qo2)
kso=$(sbatch --parsable --dependency=afterok:$s2o slurm/split-kmeans.sub --run $R --name split2qo2 --match-leaves --kmeans-root root100)
fko=$(sbatch --parsable --dependency=afterok:$kso slurm/route-flash.sub --run $R --tree embedding_split2qo2_matched_root100)
eko=$(sbatch --parsable --dependency=afterok:$kso slurm/route-e5.sub --run $R --tree embedding_split2qo2_matched_root100)
sbatch --dependency=afterany:$f1o:$e1o:$f2o:$e2o:$fko:$eko slurm/collect.sub $R split2qo split2qo2 -- --since 2026-12-15
```

## J5k and J5l in one submission, with the Qwen change isolated (2026-12-24)

Replaces the 2026-12-15 combined block (J5j dropped). Changes from the per-experiment blocks above: level-2 proposals use `--seed 1` (a split rejected at level 1 is proposed for again with a new title sample, not the same one); both k-means shapes (145 and 100 roots) matched to each level-2 tree; the 15-exemplar relabel and its Flash routes (the relabelled roots `jev_e15`, `embedding_e15`, `embedding_root100_e15` are already routed, from J5m); e5 routes dropped (reference only, never decide). max_leaf stays 702 (`--max-leaf-from pilot30k:split2r`), as split2r and split2t: two levels, two proposal rounds. A 160-page version (J5m's leaf size) needs more levels and proposal rounds; build it only if the core stays gone here.

**Isolating the Qwen change (level 1, 2 × 2).** J5k changes two things at once: the proposals (Qwen label + partition prompt, instead of the pivot page + the old prompt) and what follows placement (final, instead of represent → merge → re-choice). Two extra level-1 splits separate them, on the same root categories over 702 pages:

| | represent → merge → re-choice (split2t's pipeline) | first placement final (J5k's) |
|---|---|---|
| old proposals (pivot page, old prompt) | `split2t` (exists) | `split2tf` (new) |
| new proposals (Qwen label, partition prompt) | `split2tq` (new) | `split2q` (J5k level 1; `split2qo` with Other) |

Rows isolate the proposals (split2tq vs split2t; split2q vs split2tf), columns isolate the final placement. split2tq repeats split2t's settings exactly (`--floor-ratio 0.5`, max_leaf 702 from the proposals); only the proposals differ. Read first on the build: largest child's share (`cores.txt`), children per split, None share and rejections (split log). Then Flash at 5 exemplars, each level-1 tree by its gap to its own matched k-means (145 root; leaf counts differ). Level 1 only.

**Check the proposals early:** `proposals_split2q.json` is written a few minutes after the start, long before any split ends. Compare it with split2t's (command below); if the new lists still read like facet lists or decade series, cancel the chain and fix the prompt first.

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
sb() {
  local id
  id=$(sbatch --parsable "$@") && id=${id%%;*} && [ -n "$id" ] || { echo "ERROR sbatch failed: $*" >&2; return 1; }
  echo "  $id  $*" >&2
  echo "$id"
}
( set -e

# level 1: Qwen proposes for the root's categories over 702 pages (shared by J5k, J5l and the isolation)
p1=$(sb slurm/propose.sub --run $R --name split2q --max-leaf-from pilot30k:split2r --qwen-labels)

# level-1 splits: J5k (split2q), J5l (split2qo), and the two isolation cells (split2tq, split2tf)
s1=$(sb --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2q --proposals split2q --topics-final)
s1o=$(sb --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2qo --proposals split2q --topics-final --topics-other)
st=$(sb --dependency=afterok:$p1 slurm/split-flash.sub --run $R --name split2tq --proposals split2q --floor-ratio 0.5)   # split2t's merge floor
sf=$(sb slurm/split-flash.sub --run $R --name split2tf --proposals split2t --topics-final)

# level-1 reads: each tree with its own matched k-means (145 root), Flash at 5 exemplars
deps=""
for pair in split2t: split2tq:$st split2tf:$sf split2q:$s1 split2qo:$s1o; do
  n=${pair%%:*}; s=${pair#*:}
  dep=${s:+--dependency=afterok:$s}
  k=$(sb $dep slurm/split-kmeans.sub --run $R --name $n --match-leaves)
  f=$(sb $dep slurm/route-flash.sub --run $R --tree jev_$n)
  g=$(sb --dependency=afterok:$k slurm/route-flash.sub --run $R --tree embedding_${n}_matched)
  deps="$deps:$k:$f:$g"
done

# level 2 (J5k, J5l): new proposals from each level-1 tree's Qwen labels (seed 1), then the split
p2=$(sb --dependency=afterok:$s1 slurm/propose.sub --run $R --name split2q2 --from split2q --qwen-labels --seed 1)
p2o=$(sb --dependency=afterok:$s1o slurm/propose.sub --run $R --name split2qo2 --from split2qo --qwen-labels --seed 1)
s2=$(sb --dependency=afterok:$p2 slurm/split-flash.sub --run $R --name split2q2 --from split2q --proposals split2q2 --topics-final)
s2o=$(sb --dependency=afterok:$p2o slurm/split-flash.sub --run $R --name split2qo2 --from split2qo --proposals split2qo2 --topics-final --topics-other)

# each level-2 tree: both k-means shapes, Flash at 5 exemplars, then relabel to 15 and route again
for pair in split2q2:$s2 split2qo2:$s2o; do
  n=${pair%%:*}; s=${pair#*:}
  k1=$(sb --dependency=afterok:$s slurm/split-kmeans.sub --run $R --name $n --match-leaves)
  k2=$(sb --dependency=afterok:$s slurm/split-kmeans.sub --run $R --name $n --match-leaves --kmeans-root root100)
  f=$(sb --dependency=afterok:$s slurm/route-flash.sub --run $R --tree jev_$n)
  g1=$(sb --dependency=afterok:$k1 slurm/route-flash.sub --run $R --tree embedding_${n}_matched)
  g2=$(sb --dependency=afterok:$k2 slurm/route-flash.sub --run $R --tree embedding_${n}_matched_root100)
  r=$(sb --dependency=afterok:$s:$k1:$k2 slurm/relabel.sub --run $R --e 15 --trees jev_$n embedding_${n}_matched embedding_${n}_matched_root100)
  x=$(sb --dependency=afterok:$r slurm/route-flash.sub --run $R --tree jev_${n}_e15 --root jev_e15)
  y=$(sb --dependency=afterok:$r slurm/route-flash.sub --run $R --tree embedding_${n}_matched_e15 --root embedding_e15)
  z=$(sb --dependency=afterok:$r slurm/route-flash.sub --run $R --tree embedding_${n}_matched_root100_e15 --root embedding_root100_e15)
  deps="$deps:$f:$g1:$g2:$x:$y:$z"
done
sb --dependency=afterany$deps slurm/collect.sub $R split2t split2tq split2tf split2q split2q2 split2qo split2qo2 -- --since 2026-12-15 >/dev/null

echo "== all submitted =="
)
squeue -u $USER
```

Proposals side by side, old (split2t) vs new (split2q), once the first job has finished (login node is fine, JSON only):

```bash
python3 - <<'EOF'
import json, os
d = os.environ["JEV_DIR"] + "/runs/pilot30k-pp/"
old = {tuple(r["path"]): r for r in json.load(open(d + "proposals_split2t.json"))["categories"]}
for r in json.load(open(d + "proposals_split2q.json"))["categories"]:
    o = old.get(tuple(r["path"]), {})
    print(f"\n{r['path']} {r['size']} pages, b {r['b']} | Qwen label: {(r.get('qwen_label') or '')[:160]}")
    print("  NEW:", "; ".join(t.split(":")[0] for t in r["topics"]))
    print("  OLD:", "; ".join(t.split(":")[0] for t in o.get("topics", [])))
EOF
```

If they look wrong: `scancel` every pending `jev-` job (`squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^jev-/ {print $1}' | xargs -r scancel`), edit `build.proposer.prompt_partition`, and resubmit. split2tf does not depend on the new proposals and can be left running.

**Read:** the 2 × 2 first (does the partition prompt fix the lists, and does the final placement keep the core small, each on its own?), then J5k and J5l at level 2: split2q2 and split2qo2 vs their matched k-means (145 and 100 roots) at 15 exemplars, 2% and 5%, and split2qo2 vs split2q2 by each one's gap to its own matched k-means. Build noise is a few points even in gaps (J5n), so only a clear difference counts.

## Membership by routed questions (TODO J5i; agreed 2026-12-25, ready 2026-12-25)

**Why now.** The J5k 2 × 2 showed that membership has to be decided the way routing decides: placing pages against Qwen's text and routing on page labels cost 6–9 points, more than the smaller core gained. J5i goes all the way: a page joins the leaves that Flash routes *questions about that page* to, through the same tree, with the same labels, root, `child_top` and `route_choice` question as the dev questions. Membership can also cross root branches, which the split's final membership cannot (56–80% of misses are at the root).

**Design.** Keep a finished tree's nodes and labels; redo only which leaves hold which pages.

1. Qwen3-8B writes 3 questions per page from its title and first 3 paragraphs, cut to 250 words (`build.questioner`, `scripts/write_questions.py`). These are LLM-written, not NQ: there's no build/dev leakage, and NQ's build split covers few of the 30k pages. The prompt is few-shot for style only: 8 fixed NQ build-split questions (`build.questioner.examples`), all about pages outside the dev split, mixing who, where, how many, which and fill-in-the-blank. The examples are there so the page questions read like the lowercase, telegraphic dev questions Flash is evaluated on, not formal full sentences. A generated copy of an example is dropped, and the count is printed.
2. Flash routes all ~90k questions through the tree exactly as `route.py` routes dev (`scripts/route_page_questions.py`; the settings are read from the tree's dev routing file, and a changed `route_choice` question is refused). It keeps each question's top 30 leaves with path probabilities. The job is sharded by page, 8 jobs per tree.
3. Rules (`src/jev_rag/questions.py`, `assign`). Pages without questions keep their leaves.
   - `top1`: the leaf each question ranks first, unioned over the page's questions (1–3 leaves).
   - `top1+own`: those leaves plus the page's current ones.
   - `matched`: the page's best leaf by summed probability, then the strongest other (page, leaf) pairs until the tree's total memberships match the source's. Same mem/page as the source.
   - `@1` variants (`top1@1`, `matched@1`): the first question only, to see whether 3 questions matter.
4. **Scoring is exact, with no approximation:** every leaf keeps its label, empty ones too. A leaf's Flash score never depends on its members, so each variant's dev scores are its tree's dev scores, in the same order (`scripts/question_membership.py`, CPU).

**Trees.** `jev_splitf6_e15` (J5m, 1,522 leaves; 61.5/73.9 at 2/5%), and as the control the best k-means shape with the same leaves, `embedding_splitf6_matched_root100_e15` (73.0/81.0), re-placed by the same rules. Question placement is a membership method any tree can use, so the comparison that counts is jev vs k-means *both re-placed*. `embedding_splitf6_matched_e15` (145 root) is a baseline with its own routing.

**Cost.** One Qwen job (~30k prompts; about an hour). Then 2 trees × 8 shards of ~11k questions through the full tree. Dev routing does 2,000 questions in ~10 min, which suggests ~1 GPU-hour per shard, less if larger batches share contexts better. The report prints the real GPU-hours.

**Check the questions early.** The Qwen job writes `results/pilot30k-pp/page_questions_sample.txt` (30 pages) when it ends, before any routing starts. If the questions are vague, all about the title, or badly parsed, cancel the pending `jev-route-pq` jobs and fix `build.questioner.prompt`.

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
sb() {
  local id
  id=$(sbatch --parsable "$@") && id=${id%%;*} && [ -n "$id" ] || { echo "ERROR sbatch failed: $*" >&2; return 1; }
  echo "  $id  $*" >&2
  echo "$id"
}
( set -e
for t in jev_splitf6_e15 embedding_splitf6_matched_root100_e15 embedding_splitf6_matched_e15 jev_e15 embedding_root100_e15; do
  f=$JEV_DIR/runs/$R/routing/${t}__flash-choice.json
  [ -e "$f" ] || { echo "ERROR missing $f" >&2; exit 1; }
done

# step 1: Qwen writes 3 questions per page
q=$(sb slurm/questions.sub --run $R)

# step 2: Flash routes them through each tree, 8 shards per tree
deps=""
for t in jev_splitf6_e15 embedding_splitf6_matched_root100_e15; do
  for i in 0 1 2 3 4 5 6 7; do
    j=$(sb --dependency=afterok:$q slurm/route-pq.sub --run $R --tree $t --shard $i/8)
    deps="$deps:$j"
  done
done

# step 3: the memberships, scored by reusing each tree's dev routing (CPU)
sb --dependency=afterok$deps slurm/qmember.sub --run $R --trees jev_splitf6_e15 embedding_splitf6_matched_root100_e15 --baseline embedding_splitf6_matched_e15 >/dev/null

echo "== all submitted =="
)
squeue -u $USER
```

After the Qwen job: `cat results/pilot30k-pp/page_questions_sample.txt`. To cancel the routing: `squeue -u $USER -h -o "%i %j" | awk '$2 ~ /^jev-(route-pq|qmember)/ {print $1}' | xargs -r scancel`. A failed shard can be resubmitted on its own (`sbatch slurm/route-pq.sub --run $R --tree T --shard I/8`), then `qmember.sub` by hand. The result is `results/pilot30k-pp/qmember_jev_splitf6_e15.txt`.

**Read.** Each variant vs its own tree, then jev vs k-means under the same rule, at 2% and 5%. Also look at the shape columns:
- **core:** the mean share of a split node's pages held by its largest child. This answers TODO's open question, "does question routing also fall to the broad label?"
- **keep:** the pages that keep one of their old leaves.
- **new branch:** the pages placed under a root category they weren't in.

The result counts if jev re-placed clearly closes the gap to k-means re-placed, which is now −11.5/−7.1. If both gain about the same, question placement is a general membership fix, not a reason for jev trees. If it helps jev, the next step is a real build whose final membership uses routed questions, so the labels are picked from the new members too.

## Fixed fan-out and an absolute leaf size (TODO J5m; agreed 2026-12-15, ran 2026-12-15 to 12-23; results in RESULTS.md, "Fixed fan-out, membership fixes, seeding")

**Why:** two split settings drifted from the proposal's design (fixed fan-out b, absolute leaf size L, more levels for a bigger corpus) without anyone choosing their values:
- **Fan-out grew with category size.** Child splits use r = members / 25 and merge floor r / 2, and inside a split merging runs down to the floor (the members test finds most pivot pairs within one topic inseparable at τ = 0.75), so children ≈ size / 50: ~8.5 per split on pilot10k, **28.4** on pilot30k(-pp) (11–42). Flash loses questions choosing among ~29 children (jev root → split2r at 10%: 84.9 → 80.0; k-means 25 × ~24 also loses at 10%), while ~6–8 children cost little (pilot10k split2: 85.0 → 84.5; split2t2 85.3; best k-means shape 100 × ~6). So every 30k comparison of split2r (vs matched k-means, vs the best k-means shape, split2rc, split2t2 vs split2r, the 10k → 30k change) mixes grouping with an untuned, wide shape.
- **max_leaf was relative.** 2 × the root's mean category size, meant to pick which categories are oversized (~1.5% of the corpus), came out at ~2.3% of the corpus on both pilots (218, 702: the mean counts overlapping memberships); pilot30k-pp copied pilot30k's 702 (its own root would give ~567). With recursion it became the leaf cap, and a gold leaf at the cap counts more pages than the whole 1% budget.

**Change** (`split_tree.py --children N`, `child_settings(children=N)`; CPU-tested in `tests/test_split.py`):
- every split, at any depth: **r = 2N pivots, merge floor N**, whatever the category's size. Merging still chooses which groups survive; the floor sets how many (cleanup can leave fewer). Large categories get more levels instead of more children.
- **L = 160 pages** (absolute, `--max-leaf 160`, about 2 × split2r's mean leaf of 82): recurse until no leaf is over 160, so the leaf count lands near split2r's 610 and against split2r the main change is fan-out. Every leaf fits in the 1% budget (300 pages). Most root categories (median 134, mean ~283) are now split, not only the 17 largest.
- Root unchanged (pilot30k-pp's k-means++ root, 145 categories), routing unchanged (root scores reused, children asked for each question's top 10 per depth).

**Run:** two fan-outs, **N = 6** (`splitf6`) and **N = 10** (`splitf10`), both reported; neither is picked as "the" setting on dev. Each against:
- k-means with as many leaves from the 145 root (`embedding_<name>_matched`) and from the 100 root (`..._matched_root100`, the best shape at 610 leaves);
- jev_split2r (paired automatically by `route.py`) and unsplit jev.

Watch first: children per split (should be ≈ N, fewer only after cleanup), leaves and depth, leaf sizes, the largest child's share, and child-level accuracy by depth. Then Flash at equal pages read. Reading: if splitf6/splitf10 close the gap to k-means 100 × ~6, the 30k deficit was shape; if not, the jev groups are worse for Flash at equal shape. Caveats: one build each (no seed noise measured), fast mode, and the k-means++ root (`pilot30k-pp`, picked on dev from one build per seeding; unverified against the random root).

Cost: more splits than split2r (most root categories, 2–3 levels) but small questions (12 or 20 pivots); a guess of 2–4 h per run on one A6000.

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
deps=""
for N in 6 10; do
  n=splitf$N
  s=$(sbatch --parsable slurm/split-flash.sub --run $R --name $n --children $N --max-leaf 160 --max-depth 6)
  k1=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run $R --name $n --match-leaves)
  k2=$(sbatch --parsable --dependency=afterok:$s slurm/split-kmeans.sub --run $R --name $n --match-leaves --kmeans-root root100)
  f=$(sbatch --parsable --dependency=afterok:$s slurm/route-flash.sub --run $R --tree jev_$n)
  e=$(sbatch --parsable --dependency=afterok:$s slurm/route-e5.sub --run $R --tree jev_$n)
  f1=$(sbatch --parsable --dependency=afterok:$k1 slurm/route-flash.sub --run $R --tree embedding_${n}_matched)
  e1=$(sbatch --parsable --dependency=afterok:$k1 slurm/route-e5.sub --run $R --tree embedding_${n}_matched)
  f2=$(sbatch --parsable --dependency=afterok:$k2 slurm/route-flash.sub --run $R --tree embedding_${n}_matched_root100)
  e2=$(sbatch --parsable --dependency=afterok:$k2 slurm/route-e5.sub --run $R --tree embedding_${n}_matched_root100)
  deps="$deps:$s:$f:$e:$f1:$e1:$f2:$e2"
done
sbatch --dependency=afterany$deps slurm/collect.sub $R splitf6 splitf10 -- --since 2026-12-15
```

If a split job fails, its dependents stay pending (`afterok`): `scancel` them before resubmitting. To redo a split, delete `tree_splitf<N>.json` first (the script refuses to overwrite).

**Baseline labels: 15 exemplars on both trees (agreed 2026-12-15).** On pilot10k ("More titles"), 15 exemplars helped Flash on k-means trees by 2–5 points and on jev trees by ~0, and with 15 on both the jev tree's lead shrank. Every 30k comparison since used 5, so the k-means baseline was weaker than it could be. From J5m on, **the comparison is read at 15 exemplars on both trees** (5-exemplar rows still reported). Not a re-check of the 10k finding (no reason to expect labels to behave differently with size), but the baseline setting for every reported comparison. CPU relabel (`relabel.sub`, same categories and memberships, labels extended by stored score: jev by Flash's membership probability, k-means by cosine to the centroid), then Flash routing: the three relabelled roots first, then each split tree with `--root` set to its relabelled root (a relabelled root100 split keeps `embedding_root100` in its stats, so `--root` is required). `route.py` pairs jev_<s>_e15 with both relabelled k-means trees. e5 routing does not read labels, so it is not rerun.

Submit after the J5m jobs above have finished (the split trees and their k-means trees must exist):

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp
r=$(sbatch --parsable slurm/relabel.sub --run $R --e 15 --trees jev embedding embedding_root100 \
      jev_splitf6 embedding_splitf6_matched embedding_splitf6_matched_root100 \
      jev_splitf10 embedding_splitf10_matched embedding_splitf10_matched_root100)
a=$(sbatch --parsable --dependency=afterok:$r slurm/route-flash.sub --run $R --tree jev_e15)
b=$(sbatch --parsable --dependency=afterok:$r slurm/route-flash.sub --run $R --tree embedding_e15)
c=$(sbatch --parsable --dependency=afterok:$r slurm/route-flash.sub --run $R --tree embedding_root100_e15)
deps=":$a:$b:$c"
for N in 6 10; do
  n=splitf$N
  x=$(sbatch --parsable --dependency=afterok:$a slurm/route-flash.sub --run $R --tree jev_${n}_e15 --root jev_e15)
  y=$(sbatch --parsable --dependency=afterok:$b slurm/route-flash.sub --run $R --tree embedding_${n}_matched_e15 --root embedding_e15)
  z=$(sbatch --parsable --dependency=afterok:$c slurm/route-flash.sub --run $R --tree embedding_${n}_matched_root100_e15 --root embedding_root100_e15)
  deps="$deps:$x:$y:$z"
done
sbatch --dependency=afterany$deps slurm/collect.sub $R splitf6 splitf10 -- --since 2026-12-15
```

Check the relabel log first: each tree's root context in tokens (a warning prints near Flash's 30,720; 145 categories at ~100 tokens each is ~15k).

## Seeding check: k-means++ vs random root, with seed noise (TODO J5n; agreed 2026-12-15, ran 2026-12-15 to 12-23; results in RESULTS.md, "Fixed fan-out, membership fixes, seeding")

**Why:** `pilot30k-pp` (k-means++ root) became the root for all later 30k work after it beat pilot30k's random root at 1–2% (+6.0 / +4.5, jev_split2r), with one build per seeding, compared on dev. Build-to-build noise was never measured, so the gap cannot be told from noise.

**Design:** 2 seeding methods × 2 build seeds, every tree split with the same J5m setting (fixed fan-out N = 6, L = 160), so the check is about the root choice going forward, not split2r:

| | build seed 0 | build seed 1 |
|---|---|---|
| random | `pilot30k` (root exists; split here) | `pilot30k-s1` (new root) |
| k-means++ | `pilot30k-pp` (root exists; split by J5m) | `pilot30k-pp-s1` (new root) |

- `--set build.seed=1` changes every random choice of the build (pivots, k-means++ draws, represent and merge-test samples); the split job reads `config.yaml`, not the run's settings, so seed-1 runs pass it to the split too. Same pages (`splits/pilot30k_pages.txt`), same 2,000 dev questions, other settings as the seed-0 builds (`final_cleanup_passes` 3 in all four).
- Each run gets its own k-means root with as many categories (`baseline.sub`, k-means seed 0) and k-means split to as many leaves as its jev split.
- Flash routing only (the question is about Flash routing; e5 does not depend on the root choice in the same way).

**Reading** (`scripts/compare_runs.py`, CPU): recall at equal pages read for the four jev_splitf6 trees, each group's mean and **spread between its two seeds**, the k-means++ − random gap, and paired McNemar for every pair (same questions). Also each run's gap to its own matched k-means (`--baseline`), since a better root should also widen the gap, not only raise recall. Rule: a seeding gap no larger than the seed spread is not evidence either way; then keep k-means++ (already the base) but stop calling it better, or add seed 2 per method (two more root builds) if the decision matters. The same comparison on the unsplit roots (`jev`, baseline `embedding`) comes for free.

Cost: two root builds (~5–6 h each, one A6000, in parallel), three splits (~2–4 h each), CPU k-means, ~10 Flash routes (~10 min each).

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
N=6; n=splitf$N
split_and_route() {   # $1 run, $2 job routing its jev root, $3 job routing its k-means root (empty: done), rest: split --set
  local R=$1 dj=$2 dk=$3; shift 3
  local s k f fk
  s=$(sbatch --parsable ${dj:+--dependency=afterok:$dj} slurm/split-flash.sub --run $R --name $n --children $N --max-leaf 160 --max-depth 6 "$@")
  k=$(sbatch --parsable --dependency=afterok:$s${dk:+:$dk} slurm/split-kmeans.sub --run $R --name $n --match-leaves)
  f=$(sbatch --parsable --dependency=afterok:$s slurm/route-flash.sub --run $R --tree jev_$n)
  fk=$(sbatch --parsable --dependency=afterok:$k slurm/route-flash.sub --run $R --tree embedding_${n}_matched)
  echo ":$s:$k:$f:$fk"
}
deps=""

# random root, seed 0 (pilot30k): root and its routing exist; split only
deps="$deps$(split_and_route pilot30k '' '')"

# new roots, seed 1: random and k-means++
for spec in "pilot30k-s1:" "pilot30k-pp-s1:--set build.seeding.method=plusplus"; do
  R=${spec%%:*}; extra=${spec#*:}
  b=$(sbatch --parsable slurm/build-flash.sub --run $R --pages splits/pilot30k_pages.txt --set build.seed=1 $extra)
  kb=$(sbatch --parsable --dependency=afterok:$b slurm/baseline.sub --run $R)
  rj=$(sbatch --parsable --dependency=afterok:$b slurm/route-flash.sub --run $R --tree jev)
  rk=$(sbatch --parsable --dependency=afterok:$kb slurm/route-flash.sub --run $R --tree embedding)
  sr=$(split_and_route $R "$rj" "$rk" --set build.seed=1)  # after both roots are routed (their scores are reused).
  # Quoted: unquoted, an empty job id vanished and shift 3 ate "--set" (pilot30k-pp-s1's split 25122 failed that way)
  deps="$deps:$b:$kb:$rj:$rk$sr"
done
# (k-means++, seed 0 = pilot30k-pp: its splitf6 comes from the J5m block)

sbatch --dependency=afterany$deps slurm/collect.sub pilot30k $n -- pilot30k-s1 $n -- pilot30k-pp-s1 $n -- --since 2026-12-15
squeue -u $USER
```

When everything (including J5m's pilot30k-pp splitf6) has finished:

```bash
PY=$DRAG_DIR/.venv/bin/python
$PY scripts/compare_runs.py --baseline embedding_splitf6_matched --out seeding_splitf6 \
  --trees pilot30k:jev_splitf6 pilot30k-s1:jev_splitf6 pilot30k-pp:jev_splitf6 pilot30k-pp-s1:jev_splitf6 \
  --groups random=0,1 pp=2,3
$PY scripts/compare_runs.py --baseline embedding --out seeding_root \
  --trees pilot30k:jev pilot30k-s1:jev pilot30k-pp:jev pilot30k-pp-s1:jev --groups random=0,1 pp=2,3
```

Results: `results/compare/seeding_splitf6.txt`, `results/compare/seeding_root.txt`.

## Final membership fixes with Flash (TODO J5o; agreed 2026-12-15, ran 2026-12-23; results in RESULTS.md, "Fixed fan-out, membership fixes, seeding")

**Why:** J5h judged the membership variants (single, merged, hub, sample) with e5 only and called them not worth building, with Flash pending behind a rule that a variant must first win on e5. Flash is the router under test, and the fixes target a Flash failure (uncertain pages and questions falling to the broadest child), so e5 ties say little. J5h also ran on split2r, whose shape J5m replaces.

**No GPU needed** (`scripts/rescore_variants.py`, CPU, seconds): the variants keep the source tree's nodes, labels and root and change only which leaves hold which pages. Flash's score for a leaf depends on the question and the labels on its path, never on the leaf's members, so the source tree's Flash routing already holds every variant's scores. Per variant: the gold leaves from the variant's members, then the gold position at equal pages read with the source's scores (route.py's `gold_positions`). Checked in `tests/test_split.py` against routing a variant directly (same positions).
- Leaves are matched to the source's by label within each parent; `resplit_sim` drops children left empty, and an empty leaf changes no position. The one approximation: real routing would renormalize Flash's distribution over the remaining options at that node (count printed per variant).
- Pages a node never logged (moved there by a change above it) are placed by e5 centroid in `resplit_sim` (a simulation stand-in; count printed). single only removes pages, so it never needs it; with J5m's deeper trees, merged / hub / sample may need it more than on split2r: read the count before the recall.
- 15 exemplars: the J5m rule reads comparisons at 15 exemplars, and `jev_<s>_e15` has the same leaves and members as `jev_<s>`, so its Flash routing is reused the same way (variant memberships with the e15 labels), against the e15 k-means trees.

**Trees:** the J5m splits, `splitf6` and `splitf10` on pilot30k-pp (their calls are logged in `calls_splitf<N>.jsonl`). Each variant vs its source tree and vs k-means matched from the 145 and 100 roots, Flash at 1 / 2 / 5 / 10% pages read, McNemar on the same questions; at 5 exemplars and at 15. e5 routing of the variants still runs, as reference.

**Reading:** a variant that beats its source under Flash is the first membership change worth building into the split (merged and hub are one-line changes to the final membership); if all tie under Flash too, the membership step is not where the gap to k-means 100 × ~6 comes from. sample's spread over seeds 0–2 bounds what counts as a difference.

Submit after J5m's split block **and** its 15-exemplar block have finished (`jev_splitf<N>`, `jev_splitf<N>_e15` and their k-means trees routed with Flash; a missing routing is skipped with a message and can be rescored later):

```bash
cd ~/repos/jev_retrieval/jev_rag
source ../decision_rag/env.sh; export JEV_DIR=$HOME/scratch/jev_rag
R=pilot30k-pp; deps=""
for N in 6 10; do
  j=$(sbatch --parsable slurm/resim.sub $R splitf$N)
  deps="$deps:$j"
done
sbatch --dependency=afterany$deps slurm/collect.sub $R splitf6 splitf10 -- --since 2026-12-15
```

Results: `results/pilot30k-pp/resim_splitf<N>.txt` (replay check, shapes, fallback counts), `rescore_splitf<N>.txt` (Flash, 5 exemplars) and `rescore_splitf<N>_e15.txt` (Flash, 15). If the replay check fails the job stops before writing variants (see `resim_splitf<N>.txt`). To rescore again without rebuilding (e.g. after a late routing):

```bash
$DRAG_DIR/.venv/bin/python scripts/rescore_variants.py --run pilot30k-pp --source splitf6 --scores jev_splitf6_e15 \
  --baseline embedding_splitf6_matched_e15 embedding_splitf6_matched_root100_e15
```

The same works today for J5h's split2r variants (Flash routing of `jev_split2r` exists), as an early read on the old shape: `scripts/rescore_variants.py --run pilot30k-pp --source split2r --baseline embedding_split2r_matched embedding_split2r_matched_root100`.
