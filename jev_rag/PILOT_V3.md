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

## Results

Not run yet.
