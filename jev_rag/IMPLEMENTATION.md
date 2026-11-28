# Jev-built hierarchy (JevRAG): implementation plan

Milestone 2 of the [proposal](../Navigator-Built%20Hierarchies%20Retrieval%20Indexes%20Constructed%20Entirely%20by%20a%20Decision.md): build a retrieval hierarchy whose structure is decided by the decision model, on a 10k-page pilot, and test whether questions route through it better than through an embedding tree. **This is a plan for review; nothing here is built yet.**

pplx-decider-v1.2 stands in for Jev (and for GLiDE 27B, which the proposal names for the pilot), through the same decision-model interface as `decision_rag/` (`decision_rag/src/decision_rag/deciders/`). Swapping in Jev later is a config change.

## First pass: scope

| In the first pass | Later (flags exist, default off) |
|---|---|
| Option A: pivots and merging | Option B: small-LLM categories |
| Membership mode 1: one multiple-choice question per page | Mode 2: route questions about each page |
| Overlap rule 1: per-page dropoff (δ = log 2, m = 3) | Rule 2: global budget α; ratio variant |
| One round | 2–3 rounds of re-picking pivots, keeping the best objective |
| Root split only (one level, ~50 children) | Recursion until leaves have ≤ L pages |
| Random pivot seeding | k-means++-style seeding from "none of these" probabilities |
| Routing evaluation at the root, against an embedding tree with the same shape | Full navigation to paragraphs; tuning (Part 2) |

**Exit check for the first pass:** at the root, the gold page's category is kept (within the top k of ~50) more often in our tree than in the embedding tree, with the same decision model doing the routing. If not, we can tell whether the structure or the labels are to blame (see Evaluation).

## Data and splits

- **Corpus:** DAPR NQ (108,626 pages), same files as `decision_rag/`.
- **Questions (proposal, "Data splits and transfer protocol"):** NQ **training** questions whose gold page is in the 108k-page corpus, randomly divided into:
  - `tune`: used by Part 2 to compute the routing loss and choose edits;
  - `dev`: used to choose hyperparameters and design options, and to evaluate the first pass.
  
  DAPR's Hugging Face release has NQ test and dev only; the NQ training split in DAPR's format is on UKP's server (`public.ukp.informatik.tu-darmstadt.de/kwang/dapr/data/NaturalQuestions/`). We use that training split. DAPR's own NQ dev split is kept as a spare pool (also disjoint from test) in case the training split cannot be matched to the corpus.
- **Test is never touched in this milestone:** DecisionRAG's 500 test questions (`decision_rag/splits/nq_test500.txt`) are run once, after the configuration is frozen.
- **Checks first:** training split size and format; questions whose gold paragraphs are all in the corpus (and on one page); no overlap with the test questions (by ID and by question text).
- **Split** (fixed seed, committed to `jev_rag/splits/`): the eligible training questions are shuffled and divided into `tune` and `dev`. Sizes are capped to what the pilot can use (planned: dev 2,000, tune 5,000; the rest unused for now), since routing costs a decision-model call per question per node. The first pass reads only `dev`.
- **Pilot pages (10,000):** the gold pages of the dev and tune questions used in the pilot, plus random other pages up to 10,000 (fixed seed). A random 10k alone would hold almost no gold pages. Both trees are built on exactly this set, so the comparison is fair; the set is richer in question-relevant pages than the full corpus, which is noted when reporting. Including tune's gold pages now means the same pilot tree can be tuned later without rebuilding.
- **Page text** in every decision-model context: title plus first sentence (from `decision_rag`'s pages table).

## Flags

Every choice is a flag in `jev_rag/config.yaml`, so parts can be swapped without code changes. Defaults are the first pass.

```yaml
pilot:
  pages: 10000
  seed: 0
  questions: {source: nq_train, dev: 2000, tune: 5000}   # NQ training questions with gold in the corpus

decider:                  # same interface and backends as decision_rag (pplx | jev | fake)
  backend: pplx
  pplx: {mode: fast, fp8: false}

build:
  proposer: pivots        # pivots (option A) | llm (option B, later)
  seeding: random         # random | none_prob (k-means++ analogue, later)
  r: 200                  # random pivots per node
  b: 50                   # target children per node
  L: 50                   # maximum pages in a leaf
  e: 5                    # exemplars per label
  represent_sample: 255   # members shown when picking a cluster's representative
  merge:
    rule: mutual          # mutual best pairs merge
    max_rounds: 20
  cleanup_min_size: 5     # clusters smaller than this fold into their nearest cluster
  membership: choice      # choice (mode 1) | questions (mode 2, later) | single (ablation: top only)
  overlap:
    rule: dropoff         # none | dropoff (option 1) | budget (option 2, later) | ratio (later)
    delta: 0.693          # log 2: join category j while log p1 - log pj <= delta
    m: 3                  # maximum memberships per page
    alpha: 0.2            # budget rules only
  flat_flag: 0.1          # top probability below this: page "fits nowhere", flagged (no extra memberships)
  rounds: 1               # re-pick pivots and repeat; best objective J = sum(-log p) kept
  depth: 1                # 1 = root split only; null = recurse until leaves <= L
  label_format: titles    # titles | titles_first_sentence: how exemplars are shown

evaluate:
  k: [1, 3, 5, 10]        # children kept at the root; gold-category recall reported for each
  trees: [jev, embedding] # embedding: e5 k-means on the same pages, k = number of jev children
```

Probabilities from every call are stored, so δ, m, α, the flat threshold and k can be tuned offline without rebuilding (proposal, Hyperparameters).

## Draft prompts (for review)

Each step is one or more requests to the decision model: a shared context (listed once, computed once with forked scoring) and one question per item. Pages appear as `Title. First sentence.` Option labels are what the model chooses between; their content is in the context.

**1. Assign (each page picks its most similar pivot).** One context per node; one question per page.
```
Context:
Reference pages:
Pivot 1: Hey Jude. "Hey Jude" is a song by the English rock band the Beatles.
Pivot 2: Canberra. Canberra is the capital city of Australia.
...
Pivot 200: ...

Question (one per page):
Page: Let It Be (song). "Let It Be" is a song by the English rock band the Beatles.
Which reference page is this page most similar to in topic?
Options: Pivot 1 … Pivot 200
```

**2. Represent (each cluster picks its representative pages).** One context and one question per cluster; the top choice becomes the pivot, the top e become the label.
```
Context:
Pages in one group:
Page 1: …
…
Page n: …          (all members, sampled to 255 if larger)

Question:
Which page best represents what the pages in this group have in common?
Options: Page 1 … Page n
```

**3. Merge (each cluster picks its most similar other cluster, or none).** One context per merge round listing every cluster by its exemplars; one question per cluster. Mutual pairs merge and are re-represented (step 2); repeat until about b clusters remain.
```
Context:
Groups of pages, each shown by its most representative pages:
Group 1: Hey Jude; Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane
Group 2: Canberra; Sydney; Melbourne; Australian Capital Territory; Perth
...

Question (one per group i):
Which other group covers the most similar topic to Group i? Choose "None" if no group is similar.
Options: Group 1 … Group n (except Group i), None
```

**4. Membership (each page picks its category; mode 1).** One context per node listing the final categories by exemplars; one question per page. The probability distribution over categories feeds the overlap rule.
```
Context:
Categories of pages, each shown by its most representative pages:
Category 1: Hey Jude; Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane
...
Category 50: ...

Question (one per page):
Page: Let It Be (song). "Let It Be" is a song by the English rock band the Beatles.
Which category does this page belong to?
Options: Category 1 … Category 50
```

**5. Routing (evaluation; yes/no per child, as in DecisionRAG's cluster stage).** One context per question listing the node's children by exemplars; one yes/no question per child, worded like the paper's cluster question.
```
Context:
User question: who wrote the song let it be

Category 1: Hey Jude; Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane
...

Question (one per category n):
Is the page with the information needed to answer the user's question likely in Category n?
```
The embedding tree is routed with the same prompt; its categories are shown by their e most central pages (closest to the centroid), so both trees use the same label format and only the structure differs. A second run labels the embedding tree with its Qwen descriptions, which separates the effect of structure from the effect of labels.

## Evaluation (first pass)

On the `dev` questions (whose gold pages are all in the pilot set):
- **Gold-category recall at k** (k = 1, 3, 5, 10): the gold page is in at least one of the k highest-scoring root children. Reported for the Jev tree and the embedding tree, routed by the same decision model with the same prompt.
- **e5 routing recall** for both trees (as in `decision_rag/check.py`: rank children by e5 similarity between the question and the label), for reference: a cheap check that does not depend on the decision model.
- **Tree statistics:** children per node, pages per child (min/median/max), memberships per page, pages flagged as fitting nowhere, objective J.
- **Cost:** decision-model calls, tokens and GPU-hours per step.
- **Reading the labels:** a sample of categories printed with their exemplars and random members, for a coherence read (proposal milestone 2).

## Cost estimate (first pass, 10k pages, 2 × A6000 bf16 at ~1,200 tokens/s; to confirm)

| Step | Questions | Tokens (approx.) | Time |
|---|---|---|---|
| Assign: 10k pages × 200 pivots | 10,000 | ~11M (each question lists 200 options) | ~2.5 h |
| Represent: 200 clusters (+ re-represent after merges) | ~400 | ~0.5M | minutes |
| Merge: ~5–10 rounds × up to 200 groups | ~1,500 | ~2M | ~30 min |
| Membership: 10k pages × 50 categories | 10,000 | ~3.5M | ~50 min |
| Routing evaluation: 2,000 dev questions × 2 trees × 50 children | ~4,000 contexts | ~12M | ~3 h |
| **Total** | | **~29M** | **~7 h** |

Assign dominates because pplx lists every option inside each question. Fewer pivots (r) is the main lever.

## What gets built, in order

Each step is tested on CPU (with the `fake` decider or a tiny random model) before any GPU time.

1. **Data and splits** (`jev_rag/src/jev_rag/data.py`, `scripts/prepare_pilot.py`; CPU job). Download the NQ training split in DAPR format from UKP's server, run the checks (gold in corpus, one page, no test overlap), write `splits/nq_tune.txt`, `splits/nq_dev.txt` and `splits/pilot_pages.txt`. Reuses `decision_rag`'s pages table and first sentences.
2. **Shared-context multiple choice in the scorer** (`decision_models/pplx/scorer.py`). Today `choice()` runs one request per question. Steps 1, 3 and 4 above ask thousands of multiple-choice questions against one shared list, so they need forked multiple choice: the list computed once, each question a branch (as forked yes/no already does). Tested against one-request-per-question on the tiny model, like the existing scorer tests.
3. **Decision-model interface: multiple choice with a shared context** (`decision_rag/.../deciders/`). A `ChoiceRequest` variant holding one context and many questions, so the pplx backend can fork and the Jev backend can batch. The fake backend gets the same method.
4. **Tree builder** (`jev_rag/src/jev_rag/build.py`): seed → assign → represent → merge → clean up → membership → overlap, every flag above wired in (later options raise "not implemented yet"). Writes `tree.json` (nodes, labels, members with probabilities) and `calls.parquet` (every question with its full probability distribution). Tested end to end with the fake decider on a synthetic corpus.
5. **Embedding tree on the pilot pages** (`jev_rag/src/jev_rag/baseline.py`): e5 k-means (reusing `decision_rag`'s embeddings) with k equal to the Jev tree's number of children, labelled by the e most central pages; optionally by Qwen descriptions.
6. **Routing evaluation** (`jev_rag/src/jev_rag/evaluate.py`): step 5 prompts for both trees, gold-category recall at k, tree statistics, label samples. Tested with the fake decider.
7. **Slurm scripts and the first run** (`jev_rag/slurm/`): prepare (CPU) → build (2 × A6000) → baseline (CPU/GPU) → evaluate (2 × A6000). Then review results and labels before adding rounds, recursion or the other options.

## Open questions

- Prompts above: wording, and whether pages should show the first sentence everywhere or titles only in labels (`label_format`).
- Merge stopping: the proposal says "until about b clusters remain"; if mutual pairs stop forming before that, the plan is to stop at `max_rounds` and report the count.
- Clean-up "nearest neighbour": the plan is the cluster the small cluster picked in its last merge question.
