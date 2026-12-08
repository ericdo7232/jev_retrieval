# Pilot tree, version 3: split the large categories one level down

Version 2 ([PILOT_V2.md](PILOT_V2.md)) showed that no change to how labels are picked or updated evens out the jev tree's category sizes, and that the jev tree's lead at equal k (49 vs 40 at k = 1 on `pilot10k`) disappears at an equal number of pages read because its top categories are large. Version 3 keeps the root as it is and splits the large categories a level down, so a question that reaches a large category reads only one of its children.

Status (2026-12-07): **split and split2 ran; split2 is the best jev tree. Against k-means with as many leaves (Flash) it ties at 1–2% of pages read and wins at 5–10%** ("Checks on split2", results). Code: `src/jev_rag/split.py`, `scripts/split_tree.py`, two-level routing in `scripts/route.py`; Slurm `slurm/split-flash.sub` (GPU), `slurm/split-kmeans.sub` (CPU); tests `tests/test_split.py`.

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

## More titles: richer labels for Flash (agreed 2026-12-08, built, not run)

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
