# Pilot tree, version 2: centroid quality and cluster sizes

Version 2 of the 10k-page pilot tree (option A, one level) is a set of ablations with one goal: categories whose labels describe what they hold, and whose sizes are even enough that the jev tree's routing advantage survives at an equal number of pages read. Version 1 is the build described in [IMPLEMENTATION.md](IMPLEMENTATION.md), run as `pilot10k`.

| Ablation | What changes | Code | Status (2026-12-06) |
|---|---|---|---|
| **v2a** | Refinement loop (membership → represent, 3 rounds) with the "general topic" prompt | `build.refine` | **Ran** (`pilot10k-v2`): no gain, does not settle, sizes grow |
| **v2b** | v2a's loop with the "typical member" (common) prompt | none (a setting) | Run it |
| **v2c** | Mini-batch growth: pages join in batches, labels re-picked after each batch (common prompt), tiny clusters reseeded | `build.grow` | Built; run it |
| **v2d-0** | v1's trees unchanged, relabelled with DecisionRAG's Qwen3-8B descriptions (both trees): is the LM label helpful at all, with the structure exactly fixed? | `scripts/describe_tree.py` | Built; run it |
| **v2d** | v2b's loop with the represent step replaced by an LM description (DecisionRAG's Qwen3-8B prompt); the embedding tree described the same way: a strict structure-only comparison | not built | Planned, after v2d-0 |

## Why: what version 1 showed

Version 1 (`pilot10k`): 200 random pivots, merging with the members test (τ = 0.75, floor 50), cleanup, one membership pass. It ended with **126 categories**: merging stopped well above the floor, so most pairs passed the separability test.

Routing the 2,000 dev questions with Flash multiple choice (the main router), at an equal share of pages read, jev tree vs the k-means tree with the same number of categories:

| Pages read | 1% | 2% | 5% | 10% |
|---|---|---|---|---|
| jev tree | 25.3 | 47.9 | 70.5 | **85.0** |
| k-means tree | **38.9** | 49.1 | 69.2 | 80.6 |
| paired test | worse | tie (p = 0.44) | tie (p = 0.34) | better (p < 0.001) |

At the same k, Flash finds the gold category far more often in the jev tree (49.0 vs 39.6 at k = 1), but the jev tree's top categories hold up to twice as many pages, so at an equal number of pages read the advantage mostly disappears. Two causes:

1. **Uneven category sizes.** k-means refines its clusters (25 iterations × 5 restarts); version 1 makes one assignment pass to random pivots.
2. **Labels anchored to the random starting pivots.** Each cluster is "the pages most similar to random pivot X", its exemplars are chosen from those members, and the labels are never updated after the final membership pass. e5 on the jev tree's labels routes far worse than on k-means's (25 vs 38 at k = 1), although e5 on centroids is equal (49 vs 49).

## Why k-means gets even clusters and we do not

k-means does not balance on purpose; two properties do it:
- **Nearest, not "fits".** A page joins the *nearest* centroid, so a centroid only wins the pages closer to it than to any other: the space is split into neighbourhoods. Our membership question ("which category does this page belong to?") has no notion of nearest: a broad label ("Music", "United States") is a correct answer for many pages.
- **The update pushes back.** A centroid moves to the mean of its members; if a cluster grabs a spread-out set of pages, its mean moves to its dense core and it loses its outliers to neighbours (and the objective, total distance to centroids, makes sprawling clusters costly). With the "general topic" prompt our loop does the opposite: a category that gained broad members picks a broader pivot, which attracts more pages (positive feedback).

The **typical-member prompt** (`represent_prompt: common`, "Which page best represents what the pages in this group have in common?") picks the medoid, the decision-model analogue of a centroid, and should give the self-correction k-means has. This is a trade-off against the reason the general prompt was chosen (a pivot that names the category and does not depend on its current members): general names categories well but attracts pages without limit; typical depends on composition but keeps categories compact.

## v2a: refinement loop, general prompt (ran)

After the bootstrap (seed → assign → represent → merge → cleanup), repeat membership → represent until fewer than 2% of pages change their top category, or 3 rounds; a category's members for the next represent step are the pages whose **top** choice it is; categories no page picks first are dropped; a final membership pass applies the overlap rule. Every round's tree is saved (`tree_round{n}.json`, round 0 = no refinement).

**Result (`pilot10k-v2`, 137 categories), Flash multiple choice at equal pages read:**

| Tree | 1% | 2% | 5% | 10% | pages kept@10 |
|---|---|---|---|---|---|
| round 0 (no refinement) | 20.9 | 40.8 | **68.8** | **82.9** | 15.6% |
| round 1 | 20.9 | **45.4** | 67.2 | 81.6 | 15.9% |
| round 2 | **27.0** | 40.4 | 61.0 | 76.0 | 17.1% |
| round 3 (final) | 22.9 | 42.7 | 64.8 | 79.5 | 18.2% |
| k-means tree | **36.4** | **50.2** | 68.3 | 79.8 | 9.7% |

(Last column: the mean share of pages in the 10 categories ranked first per question, "pages kept@10".)

- **No round improves on round 0** at 5–10%, and the scores jump between rounds; the loop never reached the 2% stopping rule (the final tree is round 3).
- **The categories questions reach grow every round** (pages kept@10: 15.6% → 18.2%): the positive feedback above. Recall at equal k rises (50.6 → 52.0 at k = 1) only because the categories reached are bigger.
- **The general prompt shows no gain either:** round 0 is not better than version 1 (and e5 on the labels is worse, 21.8 vs 25.2 at k = 1), though the comparison is loose (126 vs 137 categories, different baselines, and version 1's prompt is unconfirmed).

So refinement is off by default again (`refine.rounds: 0`); v2b reruns it with the common prompt.

## v2b: refinement loop, common prompt (a setting)

v2a's loop with `represent_prompt: common`, so the label update moves toward the dense core. Tests the prompt alone. Watch whether pages moved shrinks round after round (it settles) and whether the 10 largest categories' share falls.

## v2c: mini-batch growth (k-means-like updates while clusters form)

Instead of attaching all 10,000 pages to random pivots in one pass and fixing labels afterwards:

```
seed      r random pivots, each a one-page cluster
grow      the other pages in random order, in batches of grow.batch (1,000):
            each page in the batch picks among the current labels (the membership question) and joins its top choice
            reseed: a cluster still below grow.reseed_min pages after the second batch is replaced by the worst-fitting
                    page (lowest top probability) of the largest cluster, as k-means moves an empty centroid; the tiny
                    cluster's own pages choose again in the next batch (no reseeding after the last batch)
            each cluster re-picks its pivot and exemplars from everything it holds so far (represent_prompt: common)
merge     as before (mutual picks + members test), then cleanup
final     every page picks once more among the final labels (overlap rule), so pages placed early are not stuck with
          labels that have since moved (optionally followed by refinement rounds)
```

- **Labels move while clusters form:** after the first 1,000 pages each cluster already has a label based on what it holds, and the remaining pages choose among better labels.
- **The update direction comes from the common prompt;** the batching only makes the updates happen early and often. With the general prompt, batches would drift toward broad categories sooner.
- **Reseeding** targets the size problem directly: dead pivots are moved into the largest category, splitting off its worst-fitting part.
- **Cost:** one membership question per page during growth plus one final pass (~2 passes over 10k pages, as v2a's first refinement round); represent after each batch is cheap while clusters are small (contexts grow to at most 255 members).

## v2d-0: relabel v1's trees with LM descriptions (built, 2026-12-06)

The cheapest test of whether LM labels help at all, with the structure **exactly** fixed: take `pilot10k`'s jev tree and k-means tree as they are (same categories, same memberships) and replace every category's label with a Qwen3-8B description, generated as in v2d below (DecisionRAG's prompt and limits; all members' titles, at most 300, most typical first by the score each tree stores: Flash's membership probability or cosine to the centroid). Routing reads only labels and memberships, so no rebuild is needed; routing over descriptions uses the header "Categories of pages, each described in one sentence:".

- **jev with descriptions vs jev with pages (v1):** does the LM label help Flash?
- **jev vs k-means, both with descriptions:** the structure-only comparison (the table pairs `jev_qwen` with `embedding_qwen`).

If descriptions help, build v2d (descriptions inside the build: they then also drive merge candidates and membership). Cost: one GPU job, ~263 descriptions (minutes), and two routing runs (~10 min each).

## v2d: LM descriptions as labels (planned, 2026-12-06)

**Goal: compare the two trees on structure alone.** In every other variant the two trees are labelled by their own member pages, so labels and structure are mixed. v2d labels **both** trees with the same generator and prompt, DecisionRAG's cluster descriptions, so a remaining difference comes from how pages were grouped. Only the represent step changes: instead of Flash picking a typical page, an LM writes a one-sentence description of the cluster; everything else is v2b.

```
seed → assign        pages pick among random pivots (page text), as now
describe             Qwen3-8B writes one sentence per cluster from its members' titles
merge                3a: groups shown by their descriptions; 3b: the members test (pages only, unchanged);
                     merged clusters are described again
cleanup
loop                 membership (pages pick among the descriptions) → describe (from each category's new members),
                     until < 2% of pages move or 3 rounds; then a final membership pass (overlap rule)
embedding tree       the same k-means clusters as now, described by the same Qwen with the same prompt
routing              Flash multiple choice over the descriptions, both trees
```

**Description (as DecisionRAG, `decision_rag/describe.py`, reused):** Qwen3-8B, greedy, thinking off, the paper's prompt (App. B.5: one sentence of at most 30 words naming the main kinds of subjects, including the less typical ones, so a reader can tell whether a page belongs), at most 80 new tokens, longer outputs shortened by the model and then cut.

**Titles given to the LM: all of the cluster's members, at most 300.** The number of titles follows cluster size, as in DecisionRAG (its clusters hold 15–350 pages, so its cap of 300 only trims the largest). Ours hold ~70–300 pages: nearly every cluster sends all its titles (~10 tokens each, ≤ ~3k tokens).

**Order of the titles ("most typical first" in the prompt): each tree's own notion of typical.**
- jev tree: by Flash's membership probability (how confidently the page picked this category). Right after assign this is similarity to the random starting pivot; in the loop it is how well the page fits the category's previous description.
- embedding tree: by e5 similarity to the centroid, exactly as DecisionRAG.

The order does not change which pages are in a cluster (membership does that); it changes what the description emphasizes. **Risk: feedback through the order.** In the loop, the pages that fit the old description come first, so the LM tends to write a similar one, and the description decides the next round's membership: descriptions may get sticky (anchoring, milder than with pivots). The log shows it: pages moved per round, and how much each description changes between rounds (e.g. word overlap with the previous one). **Fallback** if they stick: all members in random order, with "most typical first" removed from the prompt, for both trees.

**Context headers.** Prompts that show categories ("each shown by its most representative pages") get description versions ("each described in one sentence"): candidates (3a), membership and routing.

**Running two models in one job.** Flash (4B, ~9 GB) and Qwen3-8B (~16 GB bf16) fit on one A6000. vLLM reserves most of the GPU by default and the build runs in the pplx environment, so Qwen runs through transformers inside the build job (decision_rag's fallback path). ~137 descriptions per round, ~3k-token prompts: a few minutes per round.

**Reading the result:**
- jev tree beats the embedding tree, both described by Qwen: the grouping is better, independent of labels.
- v2d vs v2b (same loop, Flash's typical-page labels): how much the label type matters on its own.

**Caveats for the write-up.** In v2d the tree is no longer built entirely by the decision model (an LM writes its labels): an ablation to isolate structure, not option A. The 2026-12-03 meeting noted that LLM-written cluster names did not work well; v2d tests that under controlled conditions.

**To build:** a `represent: describe` option in the builder (titles ordered by membership probability, capped at 300; Qwen through decision_rag's description code), description versions of the headers, descriptions for the embedding baseline (`scripts/baseline_tree.py --describe`), and CPU tests with a stub LM.

## Order and evaluation

1. **v2b** (one rebuild, no code): the prompt alone.
2. **v2c** (one rebuild): batching and reseeding on top of the common prompt.
3. **v2d** (to build, then one rebuild): LM descriptions on both trees, the structure-only comparison.

Version 2 stays at **one level**: it tries to make the root itself better balanced and better labelled. Imbalance that remains is version 3's job (splitting oversized categories a level down).

Each tree is evaluated as before: the k-means baseline rebuilt for it (same pages, same number of categories, matched memberships per page), Flash multiple choice (main) and e5 (reference), read at **equal pages read** (2–10%; 1% mostly measures category size). Also per build: sizes, the 10 largest categories' share, pages moved per round or batch, reseeds.

**Version 2 succeeds if** some variant beats the k-means tree at 2–5% of pages read (paired test significant) and keeps its lead at 10%.

## Commands (from `jev_rag/`)

```bash
source ../decision_rag/env.sh; PY=$DRAG_DIR/.venv/bin/python

# v2b: refinement with the common prompt
sbatch slurm/build-flash.sub --run pilot10k-v2b --pages splits/pilot_pages.txt \
  --set build.represent_prompt=common --set build.refine.rounds=3

# v2c: mini-batch growth with the common prompt
sbatch slurm/build-flash.sub --run pilot10k-v2c --pages splits/pilot_pages.txt \
  --set build.represent_prompt=common --set build.grow.batch=1000
```

v2d-0 (on v1's trees; the k-means tree `embedding_tree.json` already exists):
```bash
d=$(sbatch --parsable slurm/describe.sub --run pilot10k)
sbatch --dependency=afterok:$d slurm/route-flash.sub --run pilot10k --tree jev_qwen
sbatch --dependency=afterok:$d slurm/route-flash.sub --run pilot10k --tree embedding_qwen
sbatch --dependency=afterok:$d slurm/route-e5.sub    --run pilot10k --tree jev_qwen
sbatch --dependency=afterok:$d slurm/route-e5.sub    --run pilot10k --tree embedding_qwen
```

After each build: `sbatch slurm/baseline.sub --run <run>`, then `slurm/route-flash.sub` and `slurm/route-e5.sub` on `--tree jev` and `--tree embedding` (the embedding ones after the baseline: `--dependency=afterok:<jobid>`), then `scripts/route.py --run <run> --table`.

## Reading the results: two kinds of cost

At the same number of categories, Flash multiple choice finds the gold category far more often in the jev tree (v1: 49.0 vs 39.6 at k = 1, 80.8 vs 71.4 at k = 5; v2a: 52.0 vs 38.5 and 83.7 vs 69.1; all p < 0.001), but its categories are larger. Both comparisons are reported:
- **recall at equal k** (cost = routing decisions): the relevant one when the next step is another level of the tree (version 3);
- **recall at equal pages read** (cost = pages read after routing): the relevant one when the next step is reading pages; the exit check.

## Version 3 (planned): split oversized categories a level down

Balance without placing any page against the model's choice. (Capping category sizes by moving pages into their second choice was considered and rejected on 2026-12-06: it puts pages exactly where Flash will not route their questions, building misroutes into the index. Balance may only remove clusters that are too small, whose pages then choose again among the remaining categories, or split large ones.) a category larger than a threshold (e.g. 2× the average size) is split by the same procedure into sub-categories, and questions route through both levels (score of a sub-category = P(category) × P(sub-category | category), so the equal-pages metric works over the leaves as now). Needs: settings per level (r and the merge floor scaled to the node's size; the root's r = 200 would give a 300-page category nearly one pivot per page), two-level routing (child questions only for each question's top ~10 categories), and a matched k-means tree split by the same rule. Cost on the pilot: roughly half a root build plus ~10 min of routing per tree.

## Not in version 2

More or more varied exemplars, distinctive exemplars, and a merge check after refinement: later, depending on what version 2 shows. Generated descriptions: v2d only, as a structure-only comparison. Splitting: version 3.
