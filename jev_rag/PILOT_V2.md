# Pilot tree, version 2: refinement loop

Plan for the second version of the 10k-page pilot tree (option A, one level). Version 1 is the build described in [IMPLEMENTATION.md](IMPLEMENTATION.md) and run as `pilot10k`. Status (2026-12-05): **built and CPU-tested** (`Builder.refine` in `src/jev_rag/build.py`, settings `build.refine` in `config.yaml`, on by default; tests in `tests/test_build.py`); run as `pilot10k-v2`.

## Why: what version 1 showed

Version 1 (`pilot10k`): 200 random pivots, merging with the members test (τ = 0.75, floor 50), cleanup, one membership pass. It ended with **126 categories**: merging stopped well above the floor, so most pairs passed the separability test.

Routing the 2,000 dev questions with Flash multiple choice (the main router), at an equal share of pages read, jev tree vs the k-means tree with the same number of categories:

| Pages read | 1% | 2% | 5% | 10% |
|---|---|---|---|---|
| jev tree | 25.3 | 47.9 | 70.5 | **85.0** |
| k-means tree | **38.9** | 49.1 | 69.2 | 80.6 |
| paired test | worse | tie (p = 0.44) | tie (p = 0.34) | better (p < 0.001) |

The jev tree misroutes less (it wins once many pages are read) but loses at small budgets. It does not pass the exit check. Two causes stand out:

1. **Uneven category sizes.** At the same k, the jev tree's top categories hold up to twice as many pages as the k-means tree's, so reaching the gold page costs more pages. k-means refines its clusters (25 iterations × 5 restarts); version 1 makes **one** assignment pass to random pivots.
2. **Labels anchored to the random starting pivots.** Each cluster is "the pages most similar to random pivot X", and its exemplars are chosen from those members, so good representatives skew toward pages near the starting pivot (the represent step often picks the starting pivot again). The final membership pass redistributes pages once, by these labels, but the labels are never updated afterwards: pages that move in never shape their category's label. e5 on the jev tree's labels routes far worse than on k-means's (25 vs 38 at k = 1), although e5 on centroids is equal (49 vs 49): the groups are findable, their labels describe them poorly.

## What changes

### 1. Refinement loop (decided)

After the bootstrap (seed → assign → represent → merge → cleanup), repeat:

```
membership  every page picks among the current categories, shown by their labels (as in version 1's final pass)
represent   every category picks its pivot and exemplars again, from its *new* members
```

until it settles, then a final membership pass with the final labels. The decision-model version of k-medoids: labels move toward what each category actually holds, pages move toward the labels that describe them, and the random starting pivot's influence fades.

- **The roles of the stages.** The bootstrap's assign step mainly gives rough groups to pick better representatives from. It also fixes **which topics exist**: the merge step decides how many categories survive and which, and refinement can change what is in a category but cannot create a topic that never had a pivot. So r stays large (200 pivots for ~126 categories).
- **What a page uses to choose:** its own text (title and first sentence), as in version 1's membership (mode 1). No questions are used to build the tree.
- **Memberships inside the loop:** a category's members for the next represent step are the pages whose **top** choice it is (overlap memberships are added only in the final pass), so a page shapes one label.
- **Stopping rule:** stop when fewer than `refine.stop_moved` (2%) of pages change their top category in a round, or after `refine.rounds` (3) rounds. Unlike k-means, nothing guarantees that each round improves an objective (a page may flip between two similar categories), so the cap is needed.
- **Empty categories:** a category that no page picks first is dropped (logged).
- **Logged per round:** pages that moved, category sizes (min, median, max, and the share of pages in the 10 largest), categories dropped, how many pivots changed.
- **Each round's tree is saved** (`tree_round{n}.json`, round 0 = version 1's tree), so the routing evaluation can be run on every round of one build at ~10 min per tree, showing what each round adds, without separate builds.

**Risk: rich get richer.** A broad label attracts more pages, and its next representative can be broader still. If the largest categories grow round after round, cap or split them (candidate additions below).

**Cost on the pilot:** one membership pass over 10k pages per round, ~10–15 min (represent: ~126 questions, negligible). 3 rounds add ~30–45 min to a ~1–2 h build.

### 2. "General topic" represent prompt (decided, 2026-12-04)

`Which page is about the most general topic that covers the other pages in this group?` instead of `Which page best represents what the pages in this group have in common?` (`build.represent_prompt: general`, already the default). The pivot should name the category rather than be a typical member, so it stays valid as pages move between rounds. Check whether `pilot10k` already used it: its `run.json` has `represent_prompt: general` if so; otherwise version 2 is also the first test of this prompt.

### Candidate additions (not decided; add if the logs or results call for them)

- **More or more varied exemplars.** 5 pages for a category of 80–200 pages is thin. `build.e: 10`, or exemplars chosen greedily to cover the members' subtopics rather than all from the centre.
- **Distinctive exemplars.** Choose the exemplars that the category's own pages pick and its neighbours' pages do not (neighbours: the categories its pages give their second-highest probability to). Coverage minus confusion per candidate; the pivot stays first. ~5,000 short questions on the pilot.
- **Merge check after the loop.** New labels can make two categories hard to tell apart; rerun the members test on candidate pairs.
- **Cap or split oversized categories** if refinement makes sizes more uneven.

Generated descriptions (an LLM writing category names) are out of scope for version 2.

## Evaluation

The same as version 1, so the two compare directly:
- the k-means baseline rebuilt for the version 2 tree (same pages, same number of categories, matched memberships per page);
- routing with **Flash multiple choice** (main) and e5 (reference) on both trees, 2,000 dev questions;
- read at **equal pages read** (2–10%; 1% mostly measures category size).

**Version 2 succeeds if** the jev tree beats the k-means tree at 2–5% of pages read (paired test significant) and keeps its lead at 10%. Also report, per round: routing on that round's tree (does refinement help, and when does it stop helping?), sizes, pages moved.

## Settings (planned)

```yaml
build:
  refine:
    rounds: 3          # at most this many membership → represent rounds after the bootstrap (0 = version 1)
    stop_moved: 0.02   # stop early when fewer than this share of pages change their top category
```

Everything else as version 1 (r = 200, members test τ = 0.75, floor 50, cleanup 5, dropoff overlap in the final pass, `represent_prompt: general`).

## Build order

1. Refinement loop in `build.py` (`Builder.refine`, settings above, per-round log and trees); CPU tests with the fake decider (pages that start under a wrong pivot move to their topic's category; the loop stops on the moved-pages rule; empty categories are dropped).
2. Rebuild the pilot: `sbatch slurm/build-flash.sub --run pilot10k-v2 --pages splits/pilot_pages.txt`.
3. k-means baseline for it, then routing (Flash multiple choice and e5, both trees), plus Flash multiple choice on each round's tree.
4. Inspect sizes and labels (`scripts/inspect_tree.py`); decide on the candidate additions.
