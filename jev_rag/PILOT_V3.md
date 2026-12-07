# Pilot tree, version 3: split the large categories one level down

Version 2 ([PILOT_V2.md](PILOT_V2.md)) showed that no change to how labels are picked or updated evens out the jev tree's category sizes, and that the jev tree's lead at equal k (49 vs 40 at k = 1 on `pilot10k`) disappears at an equal number of pages read because its top categories are large. Version 3 keeps the root as it is and splits the large categories a level down, so a question that reaches a large category reads only one of its children.

Status (2026-12-06): **built, not run.** Code: `src/jev_rag/split.py`, `scripts/split_tree.py`, two-level routing in `scripts/route.py`; Slurm `slurm/split-flash.sub` (GPU), `slurm/split-kmeans.sub` (CPU); tests `tests/test_split.py`.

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

Leaves: jev 126 → **182** (large categories split); k-means 126 → **132** (only 6 categories were over max_leaf). Flash multiple choice:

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

### split2: more pivots, less merging at the child level (agreed 2026-12-06, not run)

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

Caveats: the k-means baseline has 132 leaves against jev's 182; equal pages read accounts for size, but a flat k-means tree with k = 182 is the stronger check (to run). jev_split vs unsplit jev is not paired-tested in the table. Dev questions only (the same 2,000 used throughout version 2).
