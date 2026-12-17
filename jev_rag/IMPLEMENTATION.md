# Jev-built hierarchy (JevRAG): implementation plan

Milestone 2 of the [proposal](../Navigator-Built%20Hierarchies%20Retrieval%20Indexes%20Constructed%20Entirely%20by%20a%20Decision.md): build a retrieval hierarchy whose structure is decided by the decision model, on a 10k-page pilot, and test whether questions route through it better than through an embedding tree. **Status (2026-12-03):** built and CPU-tested: shared-context multiple choice (scorer and decider interface, build steps 2–3) and the tree builder for one level (step 4: `src/jev_rag/build.py`, `scripts/build_tree.py`, `slurm/build-flash.sub`, tests in `tests/test_build.py`). Not run on a GPU yet. Also built and CPU-tested: the split preparation (step 1: `src/jev_rag/data.py`, `scripts/prepare_splits.py`, `slurm/prepare.sub`, tests in `tests/test_data.py`), not yet run on the real data; and the embedding baseline (step 5: `src/jev_rag/baseline.py`, `scripts/baseline_tree.py`, `slurm/baseline.sub`, tests in `tests/test_baseline.py`). Routing evaluation at the root: built and CPU-tested (`src/jev_rag/route.py`, `scripts/route.py`, `tests/test_route.py`; see "Routing evaluation as built"). Status 2026-12-04: the smoke (1k) and pilot (10k) builds have run on Flash. **Next: pilot version 2 (refinement loop), planned in [PILOT_V2.md](PILOT_V2.md)**, after version 1 tied the k-means tree at moderate budgets. Status 2026-12-06: version 2 ran with no variant beating k-means at 2–5% pages read; **version 3 (split large categories a level down, two-level routing) built in [PILOT_V3.md](PILOT_V3.md)**, not run.

**Decision model (updated 2026-12-03):** pplx-decider-flash-v1.3 (4B) with our **fast** scoring stands in for Jev (and for GLiDE 27B, which the proposal names for the pilot), through the same decision-model interface as `decision_rag/` (`decision_rag/src/decision_rag/deciders/`). This is a proof of concept, so the agreed plan is:
1. develop and evaluate on Flash fast (one A6000 per job, ~4,500 tokens/s measured on DecisionRAG);
2. check that the result holds under a layout Flash was trained on (the state seeing the questions: `isolated`, or `isolated-fast` if runs A/B confirm it) on a subset, since on DecisionRAG fast vs isolated moved recall by ~10 points;
3. repeat the routing evaluation on a subset with pplx-decider-v1.2 (27B), to test whether the advantage holds as the decision model gets stronger;
4. Jev when access comes through (a config change).

Both trees are always routed with the same model and mode, so mode effects never pass for structure effects.

## First pass: scope

| In the first pass | Later (flags exist, default off) |
|---|---|
| Option A: pivots and merging | Option B: small-LLM categories |
| Membership mode 1: one multiple-choice question per page | Mode 2: route questions about each page (dataset questions as a stand-in for LLM-written ones; see "Membership mode 2 with dataset questions") |
| Overlap rule 1: per-page dropoff (δ = log 2, m = 3) | Rule 2: global budget α; ratio variant |
| One round | 2–3 rounds of re-picking pivots, keeping the best objective |
| Root split only (one level, ~50 children) | Recursion until leaves have ≤ L pages |
| Random pivot seeding | k-means++-style seeding from "none of these" probabilities |
| Routing evaluation at the root, against an embedding tree with the same shape | Full navigation to paragraphs; tuning (Part 2) |

**Exit check for the first pass:** at the root, the gold page's category is kept more often in our tree than in the embedding tree at the same share of pages read, with the same decision model doing the routing (multiple choice since 2026-12-05). If not, we can tell whether the structure or the labels are to blame (see Evaluation).

## Data and splits

- **Corpus:** DAPR NQ (108,626 pages), same files as `decision_rag/`.
- **Questions (proposal, "Data splits and transfer protocol"):** NQ **training** questions whose gold page is in the 108k-page corpus, randomly divided into:
  - `build`: questions that place pages in membership mode 2 (dataset questions standing in for LLM-written ones); never used to evaluate;
  - `tune_fit`: used by Part 2 to compute the routing loss and choose edits;
  - `tune_confirm`: held-out queries on which Part 2 confirms an edit before keeping it (the proposal's "holds on held-out queries"), so neither the questions that chose the edit nor dev are reused;
  - `dev`: used to choose hyperparameters and design options, and to evaluate the first pass.
  
  DAPR's Hugging Face release has NQ test and dev only; the NQ training split in DAPR's format is on UKP's server (`public.ukp.informatik.tu-darmstadt.de/kwang/dapr/data/NaturalQuestions/`: `train.jsonl` 93,275 questions, 2.0 GB; `dev.jsonl` and `test.jsonl` 3,610 each). We use that training split. **Format (checked 2026-12-03):** each question carries its own copy of its page, whose ID is the question's ID, not a corpus page ID (corpus pages are named after one question about them). So questions are matched to the corpus by page **title**, and gold paragraphs by paragraph number on that page, checked by text (text search on the page as a fallback). DAPR's dev questions come from NQ train and its test questions (the 500 test sample's source) from NQ dev; any training question whose text appears in either is excluded. DAPR's own NQ dev split is kept as a spare pool (also disjoint from test) in case the training split cannot be matched to the corpus.
- **Test is never touched in this milestone:** DecisionRAG's 500 test questions (`decision_rag/splits/nq_test500.txt`) are run once, after the configuration is frozen.
- **Checks first:** training split size and format; questions whose gold paragraphs are all in the corpus (and on one page); no overlap with the test questions (by ID and by question text).
- **Split** (fixed seed, committed to `jev_rag/splits/`): the eligible training questions are shuffled and divided into `tune` and `dev`. Sizes are capped to what the pilot can use (planned: dev 2,000, tune_fit 4,000, tune_confirm 1,000, build 5,000; the rest unused for now), since routing costs a decision-model call per question per node. All splits are cut now, with one fixed seed, so they never need recutting. The first pass reads only `dev`.
- **Pilot pages (10,000):** the gold pages of the dev, tune and build questions used in the pilot, plus random other pages up to 10,000 (fixed seed). If those gold pages alone exceed 10,000, the question splits are shrunk first (dev kept whole). A random 10k alone would hold almost no gold pages. Both trees are built on exactly this set, so the comparison is fair; the set is richer in question-relevant pages than the full corpus, which is noted when reporting. Including tune's gold pages now means the same pilot tree can be tuned later without rebuilding.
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
  pplx: {checkpoint: null, mode: fast, fp8: false}   # checkpoint: $PPLX_FLASH_CKPT (Flash v1.3) by the Slurm scripts; v1.2 for the 27B check

build:
  proposer: pivots        # pivots (option A) | llm (option B, later)
  seeding: random         # random | none_prob (k-means++ analogue, later)
  r: 200                  # random pivots per node
  b: 50                   # target children per node
  L: 50                   # maximum pages in a leaf
  e: 5                    # exemplars per label
  represent_sample: 255   # members shown when picking a cluster's representative
  merge:                  # see "Merge rule"
    candidates: mutual    # mutual top picks propose pairs
    test: members         # since 2026-12-03 (was separability): sampled pages pick among other members (none: proposal's rule, ablation)
    n_sep: 10             # sampled pages per cluster in the test (open)
    tau: 0.75             # OPEN, placeholder, as in config.yaml (was 0.7 here): merge only if the mean probability on own-cluster members is below tau; never fitted (J6)
    min_clusters: 50      # stop when this many clusters remain (a floor; b above is the proposal's target)
    max_rounds: 20        # also stop when a round merges nothing
  cleanup_min_size: 5     # clusters smaller than this are dropped as categories; their pages are placed one by one by membership
  final_cleanup_passes: 3 # added 2026-12-06: the same floor checked again on the final sizes (after membership); dropped categories' pages choose again
  membership: choice      # choice (mode 1) | questions (mode 2, later) | single (ablation: top only)
  overlap:
    rule: dropoff         # none | dropoff (option 1) | budget (option 2, later) | ratio (later)
    delta: 0.693          # log 2: join category j while log p1 - log pj <= delta
    m: 3                  # maximum memberships per page
    alpha: 0.2            # budget rules only
  flat_flag: 0.1          # top probability below this: page "fits nowhere", flagged (no extra memberships)
  rounds: 1               # re-pick pivots and repeat; best objective J = sum(-log p) kept
  depth: 1                # 1 = root split only; null = recurse until leaves <= L
  label_format: pivot_sentence  # titles | pivot_sentence | all_sentences: how a category's exemplars are shown (see "How option A shows pivots and categories")

evaluate:
  k: [1, 3, 5, 10]        # children kept at the root; gold-category recall reported for each
  trees: [jev, embedding] # embedding: e5 k-means on the same pages, k = number of jev children
```

Probabilities from every call are stored, so δ, m, α, the flat threshold and k can be tuned offline without rebuilding (proposal, Hyperparameters).

## Membership mode 2 with dataset questions (planned, after the first pass)

The proposal's mode 2 places a page by routing questions about it: a small LLM writes n_q questions the page answers, each is routed among the node's categories like a query (yes/no per category, as in step 5), and the page joins the categories its questions reach. On NQ (and ConditionalQA), **the dataset's own questions about a page stand in for the LLM-written ones**: real queries, no generation step, so the idea can be tested before a question generator is built.
- **Which step:** membership (step 4 below) only; categories still come from pivots and merging.
- **Leakage:** questions that place pages come from their own **build** split, disjoint from dev, tune and test, so no question that placed a page is used to evaluate the tree. Caveat for the write-up: questions about the same page tend to look alike, so dev questions about pages placed by build questions may route somewhat optimistically.
- **Coverage:** only some pilot pages have build questions (the gold pages of build questions; most other pages have none). Pages without one fall back to mode 1 (`membership.fallback: choice`) or, later, LLM-written questions.
- **Turning routes into memberships:** a page joins the categories its questions rank in the top k (per question), up to m; the probabilities are stored, so the rule can be revisited offline.
- **Flags (planned):** `membership: choice | questions`, `questions_source: dataset | llm | dataset_then_llm`, `n_q` (maximum questions per page), `fallback: choice`.

## Merge rule (decided 2026-12-03)

The proposal merges clusters that pick each other as most similar, repeating "until about b clusters remain". That is too weak a test on its own:
- **Closeness is relative.** Every cluster has a nearest neighbour; two distinct, useful categories (Australian and New Zealand cities) can still pick each other, more so late in merging when few clusters are left.
- **A fixed target count forces merges.** Merging until b remain keeps merging whether or not the remaining pairs are alike.
- **The judgment is thin.** A pick is made from ~5 exemplars per cluster, many pairs merge in each round, and later rounds build on early mistakes. A "None" option rarely gets chosen when the question asks for the most similar.

**Rule:**
1. **Candidates:** mutual top picks (question 3a), as in the proposal. Cheap, and each cluster is in at most one pair per round.
2. **Decision: a separability test (question 3b), enforced for every merge.** Sample n_sep pages from each cluster; each picks between the two groups shown by their exemplars. If at least τ of them pick their own group, the decision model can tell the clusters apart: no merge. Otherwise merge. This is the proposal's own merge logic from Part 2 ("Merge if Jev also cannot separate A's and B's documents"), applied during construction, and it ties the structure to what routing needs: two categories stay separate exactly when the model can tell their documents apart.
3. **Stopping:** stop when a round merges nothing (every candidate passed the test, or no mutual pairs), or when the number of clusters reaches the minimum `min_clusters`, whichever comes first; `max_rounds` caps the loop. A floor, not a target: the final count can stay above it and is reported. Later steps work up to 255 categories (Flash's option limit).
4. **Bookkeeping:** a pair that passed the test is not retested until one of its clusters changes. Every 3a and 3b answer is stored, so τ can be revisited offline.

**The test's form (changed while building, 2026-12-03): pages pick among other members, not between labels.** The first version showed the two groups by their exemplars and asked each sampled page which group it belongs to. That is circular: a page is in A because, in the assign step, it already picked A's pivot over B's pivot (B's pivot was one of its options), and the exemplars include those pivots, so the test mostly repeats the assign answer. On the synthetic corpus, half of the pairs that were one topic split in two still scored 1.0 (all pages "separate"), like pairs of different topics. The default test (`merge.test: members`) instead shows each sampled page of A `member_options` = 4 random other members of A and 4 of B (shuffled) and asks `Which of these pages is most similar in topic to this page?`. Clusters were never formed member against member, so this does not repeat the assign question, and it has a clear null: if A and B are one topic split in two, the probability on A's members is ~0.5; if they are different topics, ~1. The statistic is that probability, averaged over the sampled pages of both clusters. The label version stays as `merge.test: separability` (with `statistic: soft | hard`) for comparison. On the synthetic corpus the fake decider (word overlap) sees real word differences between halves of a topic, so it cannot tell which test works for the model; the first GPU run stores every answer, so all three can be compared there.

**Open: the threshold τ.** Placeholder 0.75 (between the ~0.5 of a split topic and the ~1 of different topics) so code runs; to be chosen after reading the first run's stored tests (the distribution of the statistic across candidate pairs, and a sample of merged and kept pairs). n_sep = 10 per cluster and 4 + 4 member options are also open.

## Width limit: at most 255 children per node (decided 2026-12-05)

Flash answers multiple-choice questions with at most 255 options, and the tree is built and routed with multiple choice, so **no node may have more children than the model's option limit** (`build.max_options`, 255 for Flash; a model-specific setting, not part of the method). A larger corpus gets **more levels, never wider nodes**: divide and conquer through the hierarchy itself.

- **Why this holds by construction:** a node's children come only from its r pivots; merging and cleanup only reduce them. Pages a node cannot hold go a level down: with `depth > 1`, every category larger than `max_leaf` is split again by the same procedure.
- **Enforced before any model call** (`build.check_limits`): every multiple-choice question of the build must fit: r + 1 (the merge candidates list every cluster plus "None", so r ≤ 254), `represent_sample` (members shown when picking a pivot), and 2 × `merge.member_options` (the members test). A build with settings over the limit stops with a message to lower r and add depth. Routing with multiple choice also refuses a node over the limit.
- **Practical width is lower.** Accuracy likely drops well before 255 long labels (position bias, labels mixed up), so nodes should stay around 50–150 children; the pilot's root has 126.
- **Not built (only if a single decision ever needs more options than the limit):** a tournament (options in groups of ≤ 255, the top few of each group go to a final round). Errors compound across rounds and probabilities are only comparable within the final round, so the tree's own levels are preferred. A tournament with small groups (e.g. 32) might also route better than one question over all 126 categories; a cheap test on the pilot if wanted.

## How option A shows pivots and categories (spec, for review)

The proposal fixes what a category's description is in option A: its exemplars, with no generated text ("No embeddings and no generated text"; whether exemplar labels can serve as navigable descriptions is research question 2, and the labels ablation compares them with option B's names on the same tree). It does not fix how exemplars are written into a context. This section does; each choice is a flag.

**A page** (anywhere it appears alone): `Title. First sentence.` (proposal: "each document appears as its title plus first sentence"). First sentences come from `decision_rag`'s pages table; one longer than 60 words is cut, with "…".

**A pivot** (assign step): one page, so `Pivot n: Title. First sentence.` The option label is `Pivot n`; its content is only in the context.

**A category** (merge, membership, routing): its e = 5 exemplars, ordered by the represent step's probability (the pivot first). Three formats (`label_format`):

| Format | Example | Tokens per category | 50 categories |
|---|---|---|---|
| `titles` | `Category 3: Hey Jude; Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane` | ~25 | ~1.3k |
| **`pivot_sentence`** (default) | `Category 3: Hey Jude. "Hey Jude" is a song by the English rock band the Beatles. Also: Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane` | ~55 | ~2.8k |
| `all_sentences` | all 5 exemplars as `Title. First sentence.`, separated by " | " | ~200 | ~10k |

Default `pivot_sentence`: the pivot's first sentence says what kind of thing the category holds (titles alone were Flash's weak point on DecisionRAG's page stage, where a quarter of gold pages fell outside the top 30), and the other titles show its range, while 50 categories stay at ~3k tokens. Nothing else is shown (no size, no member count): those are not exemplars and could bias choices toward large categories.

**Exemplar selection:** the represent question over the members, sampled to 255; the top e by probability. **Default changed back to `represent_prompt: common` on 2026-12-06:** the general prompt (v2a) gave larger categories and worse routing, and the common prompt reproduces v1, the best tree so far ([PILOT_V2.md](PILOT_V2.md)). The 2026-12-04 reasoning for `general`, kept for the record: `Which page is about the most general topic that covers the other pages in this group?` The earlier `common` prompt (`Which page best represents what the pages in this group have in common?`) picks the page most typical of the current members, which shifts with cluster composition: on the smoke build it chose narrow examples (Achtung Baby, Paper Planes) that made weak category names. A general-topic pivot names the category rather than describing its current members, so it should stay valid when post-initialization tuning moves pages, and it reads like the distinctive cluster names the 2026-12-03 meeting asked for. Risk: too broad a pivot (e.g. United States for a cluster of US TV shows) can overlap neighbouring categories; the other e − 1 exemplars still show the range. `common` stays available as an ablation. Clusters with fewer than e members show all of them. After a merge, the merged cluster is re-represented, so its exemplars come from both halves only if the model's ranking says so.

**Routing question** (proposal: "wording suited to exemplar labels"): `Is the page with the information needed to answer the user's question likely in Category n? Each category is shown by its most representative pages.` The second sentence goes once in the context header rather than in every question.

**The embedding baseline uses the same format**, with its e pages closest to the centroid as exemplars (the most central page as the "pivot"), so the two trees differ in structure only. Generated descriptions (DecisionRAG's Qwen sentences, or option B) belong to the labels ablation, not to option A.

## Draft prompts (for review)

Group and category lines below are written in the short `titles` format for readability; the default is `pivot_sentence` (previous section). Each step is one or more requests to the decision model: a shared context (listed once, computed once with fast scoring) and one question per item. Flash's limits apply: at most 255 options per multiple-choice question (200 pivots and 50 categories fit), and contexts are kept well under its 30,720-token training length (the largest, 200 pivots with first sentences, is ~8k tokens). Pages appear as `Title. First sentence.` Option labels are what the model chooses between; their content is in the context.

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

Question (represent_prompt: general; the default is now common, see "Exemplar selection"):
Which page is about the most general topic that covers the other pages in this group?
Options: Page 1 … Page n
```

**3. Merge: mutual picks propose, a separability test decides (rule decided 2026-12-03, see "Merge rule").**

3a. Candidates. One context per round listing every cluster by its exemplars; one question per cluster. Every question has the same options (all groups plus None, as `choices()` requires); a cluster's pick of itself is dropped and the rest renormalized. Mutual top picks are candidate pairs.
```
Context:
Groups of pages, each shown by its most representative pages:
Group 1: Hey Jude; Let It Be (song); Yesterday (Beatles song); Something (Beatles song); Penny Lane
Group 2: Canberra; Sydney; Melbourne; Australian Capital Territory; Perth
...

Question (one per group i):
Which other group covers the most similar topic to Group i? Choose "None" if no group is similar.
Options: Group 1 … Group n, None
```

3b. Separability test, per candidate pair (A, B). **Default since 2026-12-03 (`merge.test: members`, see "Merge rule"):** each sampled page of A or B picks the most similar page among 4 random other members of A and 4 of B (`Pages: Page 1: … Page 8: …`, question `Which of these pages is most similar in topic to this page? Page: …`). The label version below is kept as `merge.test: separability`. One context showing the two groups by their exemplars (in random order, fixed seed); one question per sampled page (n_sep from A and n_sep from B).
```
Context:
Two groups of pages, each shown by its most representative pages:
Group X: Canberra. Canberra is the capital city of Australia. Also: Sydney; Melbourne; Perth; Australian Capital Territory
Group Y: Wellington. Wellington is the capital city of New Zealand. Also: Auckland; Christchurch; Dunedin; Hamilton, New Zealand

Question (one per sampled page):
Which group does this page belong to? Page: Brisbane. Brisbane is the capital of the Australian state of Queensland.
Options: Group X, Group Y
```
The pair merges only if the decision model cannot separate their pages: the share of sampled pages that pick their own group is below the threshold τ. Merged clusters are re-represented (step 2).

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

**5. Routing (evaluation).** *Superseded 2026-12-05: the main router is now multiple choice over the children (see "Routing evaluation as built"); the yes/no version below is kept as a check.* One context per question listing the node's children by exemplars; one yes/no question per child, worded like the paper's cluster question.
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

### Routing evaluation as built (`src/jev_rag/route.py`, `scripts/route.py`)

Works on any build (`--run`), any of its trees (`--tree jev | embedding | embedding_hard`) and any question split (`--split`, default dev; `--questions N` for a subset). Questions whose gold page is in no category of the tree are left out (all dev pages are in the pilot set, so none on the pilot). **Root level only**: deeper levels and retrieval down to pages and paragraphs are not built.

**Routers** (each gives every question a score per root category; categories are ranked by score):

| Router | How | Role | Cost on the pilot |
|---|---|---|---|
| `flash-choice` | One shared context listing the categories (the build's membership format); one multiple-choice question per user question: `Which category most likely holds the page with the information needed to answer this question? Question: …` Score = probability | **The main result** (decided 2026-12-05, below) | ~10 min per tree on 1 × A6000 |
| `flash-binary` | Step 5 as first planned: one context per question (the question, then every category by its label under the heading "Categories of pages, each shown by its most representative pages:"); one yes/no question per category: `Is the page with the information needed to answer the user's question likely in Category n?` Score = P(yes) | Check: a router that does not share the build's format | ~75 min per tree |
| `e5-label` | Cosine between the question (`query: ` prefix) and each label (`passage: ` prefix), e5-base-v2 | Reference, no decision model: are the labels findable? | CPU, minutes |
| `e5-centroid` | Cosine between the question and the normalized mean of the members' page embeddings | Reference: is the grouping itself findable, whatever the labels say? | CPU, minutes |

**Metrics** (per tree × router):
- **Gold rank:** the rank of the best-ranked category holding the gold page (with overlap a page can be in several; ties count in its favour). Median reported.
- **Recall@k** (k = 1, 3, 5, 10): share of questions whose gold rank ≤ k.
- **Pages kept@k:** the mean share of the tree's pages in the union of the top k categories. Recall alone rewards trees with a few huge categories (keep the biggest one and recall is high), so recall is read together with how much of the corpus the top k keeps. The two trees have the same number of categories and memberships per page, but not the same size balance.
- **Recall at an equal share of pages read** (1, 2, 5, 10% of the tree's pages; added 2026-12-05 after the pilot, where the jev tree's top categories held up to twice the k-means tree's pages at the same k): pages are read category by category in score order; the gold page's expected position counts every page of the categories above its best gold category plus half its own category's new pages. Recall at budget b = share of questions with position ≤ b; paired McNemar at each budget. **This is the fair comparison when category sizes differ; the exit check is read on it.**
- **Gold categories per question:** how many categories hold the gold page (more overlap makes recall easier; matched between trees by the baseline's membership budget).
- **Paired test, jev vs embedding tree** (same questions, same router): per k, the questions only the jev tree gets right / only the embedding tree gets right, and the exact two-sided McNemar p-value. With 2,000 questions the standard error on recall is about ±1 point.
- **Cost** (Flash routers): tokens, model seconds and wall seconds.

**Main router: multiple choice (decided 2026-12-05).** The tree is built with multiple-choice decisions (assign, membership), so it is routed with the same operation: the proposal's premise is a tree built by the model that navigates it. On the pilot, multiple choice also routed better than yes/no on *both* trees at equal pages read (k-means tree: 49.1 vs 41.8 at 2%, 80.6 vs 78.8 at 10%), and costs ~7 times less. Every node fits in one question (≤ 255 children for Flash). Yes/no is kept for: (a) a check on a subset, since multiple choice shares its format with the build's membership step and may favour the jev tree; (b) nodes with more than 255 children; (c) an adaptive rule that needs an absolute score (keep every child with P(yes) above a threshold). **The claim this supports**, worded for the write-up: a tree built by the model's multiple-choice decisions routes better under those same decisions than an embedding tree does, with both trees routed identically; not that it is a better tree for any router.

**Reading the result.** The exit check passes if `flash-choice` recall on the jev tree beats the embedding tree at equal pages read (2–10%; paired test significant). The 1% budget is about one average category, so it mostly measures category size. If the jev tree wins under `e5-centroid` too, the grouping itself is better; if it wins only under Flash, the gain comes from categories Flash can tell apart (the intended effect). If it loses under Flash but the e5 rows are close, look at the labels.

**Outputs:** `$JEV_DIR/runs/<run>/routing/<tree>__<router>.json`: settings, summary, cost, and per question the gold categories, gold rank and every category's score (for offline analysis, e.g. rerunning metrics at other k). `scripts/route.py --run <run> --table` prints the table of every result of the run and the paired tests. Slurm: `slurm/route-flash.sub` (GPU), `slurm/route-e5.sub` (CPU).

**Not built yet:** routing through deeper levels (route level by level, keep the top k per level, report whether the gold page survives to a leaf and the calls spent); retrieval to pages and paragraphs (via decision_rag's navigator) for Hit@10 and nDCG against DecisionRAG; the labels ablation (the embedding tree with Qwen descriptions); the stability check of the build's choices.
- **Tree statistics:** children per node, pages per child (min/median/max), memberships per page, pages flagged as fitting nowhere, objective J.
- **Cost:** decision-model calls, tokens and GPU-hours per step.
- **Stability of the build's choices** (the model doesn't sample, so the same input gives the same answer; the question is whether the answer survives changes that shouldn't matter; on DecisionRAG, fast vs forked alone moved the gold page's rank more than 10-fold on 70 of 500 questions). On a sample of 500 pages, the assign question with:
  - the same input run twice (GPU nondeterminism only; should be ~100%);
  - the 200 pivots listed in 3 random orders (position bias, mixing up labels among 200 options);
  - fast vs forked vs the trained layout.
  
  Report top-1 agreement overall and by the margin between the top two probabilities, and whether the pages that change are the ones the overlap rule already gives several memberships. Later: two builds with different pivot seeds, compared by how often page pairs share a category (adjusted Rand index), for the stability of the whole tree.
- **Robustness checks (on a subset of dev, e.g. 300 questions, both trees):** routing under the trained layout (`isolated` or `isolated-fast`) instead of fast, and with pplx-decider-v1.2 (27B). The first pass passes if the Jev tree's advantage keeps its sign in both.
- **Reading the labels:** a sample of categories printed with their exemplars and random members, for a coherence read (proposal milestone 2).

## Cost estimate (first pass, 10k pages, Flash fast on 1 × A6000; to confirm)

Throughput: ~4,500 tokens/s, measured for Flash fast on DecisionRAG's 500 questions (median 477k tokens in 100 s per question). Multiple choice with a shared context (step 2 of the build) has not run on a GPU yet, so its speed is assumed to be similar.

| Step | Questions | Tokens (approx.) | Time (1 GPU) |
|---|---|---|---|
| Assign: 10k pages × 200 pivots | 10,000 | ~9–11M (each question lists 200 option labels, ~850 tokens) | ~40 min |
| Represent: 200 clusters (+ re-represent after merges) | ~400 | ~0.5M | ~2 min |
| Merge candidates: ~5–10 rounds × up to 200 groups | ~1,500 | ~2M | ~8 min |
| Separability tests: up to ~100 pairs per round × 20 pages, two options each | ~10,000 | ~2M | ~8 min |
| Membership: 10k pages × 50 categories | 10,000 | ~3M | ~12 min |
| Routing evaluation: 2,000 dev questions × 2 trees × 50 children | ~4,000 contexts | ~16M (~3.5k context + 50 yes/no branches each) | ~1 h (~15 min on 4 GPUs) |
| **Total** | | **~34M** | **~2 GPU-hours** |
| Stability check: 500 pages × ~5 variants of the assign question | 2,500 | ~2M | ~10 min |
| Later: second build with another pivot seed | 10,000+ | ~15M | ~1 h |

Robustness checks (300 questions, both trees): isolated ~7× fast's cost (~1 h), 27B v1.2 on 2 × A6000 several times slower than Flash (~1–2 h). Assign dominates the build because every question lists all its option labels; fewer pivots (r) is the main lever. The earlier estimate (27B v1.2, ~1,200 tokens/s on 2 × A6000) was ~29M tokens and ~7 h.

## What gets built, in order

Each step is tested on CPU (with the `fake` decider or a tiny random model) before any GPU time.

1. **Data and splits** (`jev_rag/src/jev_rag/data.py`, `scripts/prepare_pilot.py`; CPU job). Download the NQ training split in DAPR format from UKP's server, run the checks (gold in corpus, one page, no test overlap), write `splits/nq_tune.txt`, `splits/nq_dev.txt` and `splits/pilot_pages.txt`. Reuses `decision_rag`'s pages table and first sentences.
2. **Done (2026-12-03): shared-context multiple choice in the scorer** (`Scorer.choices()` in `decision_models/pplx/scorer.py`, fast and forked; tested in `test_fp8.py`). Before it, `choice()` ran one request per question. Steps 1, 3 and 4 above ask thousands of multiple-choice questions against one shared list, so they need multiple choice with a shared context: the list computed once, each question a branch, in fast and forked modes (as yes/no already does). Flash's own package would also do this in its isolated mode (one sequence per context), which the robustness check can use. Tested against one-request-per-question on the tiny model, like the existing scorer tests.
3. **Done (2026-12-03): decision-model interface, multiple choice with a shared context** (`decision_rag/.../deciders/`): `SharedChoiceRequest` (header, options, questions), `render_options()`, and `choices()` on the pplx backend (fast/forked through the scorer; isolated modes through the package), the fake backend (keyword overlap) and a stub note for Jev. Tested in `decision_rag/tests/test_deciders.py`.
4. **Tree builder** (`jev_rag/src/jev_rag/build.py`): seed → assign → represent → merge → clean up → membership → overlap, every flag above wired in (later options raise "not implemented yet"). Writes `tree.json` (nodes, labels, members with probabilities) and `calls.parquet` (every question with its full probability distribution). Tested end to end with the fake decider on a synthetic corpus.
5. **Done (2026-12-03): embedding tree on the pilot pages** (`jev_rag/src/jev_rag/baseline.py`): spherical e5 k-means on `decision_rag`'s `page_embeddings.npy` (e5-base-v2 on "Title. First sentence.") over exactly the jev tree's pages, with k equal to its number of categories, labelled by the e most central pages through the same `label_text()`. **Memberships are matched by default:** every page joins its nearest centroid, and extra memberships go to the (page, next-nearest centroid) pairs with the smallest cosine gap until the average memberships per page equals the jev tree's (at most m per page), so the jev tree's overlap is not an unearned recall advantage; `--hard` gives plain k-means, reported alongside. Written next to the jev tree as `embedding_tree.json` in the same format. Qwen descriptions (the labels ablation) later.
6. **Routing evaluation** (`jev_rag/src/jev_rag/evaluate.py`): step 5 prompts for both trees, gold-category recall at k, tree statistics, label samples; and the stability check (`scripts/stability.py`: shuffled option orders and scoring modes on a page sample, agreement by margin). Tested with the fake decider.
7. **Slurm scripts and the first run** (`jev_rag/slurm/`, Flash on `lil-interns` like `decision_rag/slurm/navigate-flash.sub`): prepare (CPU) → build (1 × A6000) → baseline (CPU/GPU) → evaluate (1 × A6000 per shard, sharded by question). Then the robustness checks (trained layout, 27B), then review results and labels before adding rounds, recursion or the other options.

## Open questions

- Prompts above: wording, and the category format (`label_format`, default `pivot_sentence`; see "How option A shows pivots and categories").
- Merge (decided 2026-12-03, see "Merge rule"): mutual picks are only candidates; every merge must fail a separability test; stop when a round merges nothing or `min_clusters` remain. **Still open:** the threshold τ (placeholder 0.7) and n_sep (10 pages per cluster), to be set from the first run's stored tests.
- Clean-up (decided 2026-12-03): the proposal folds very small clusters into their nearest neighbor. Since the membership step re-asks every page against the final categories anyway, a small cluster is simply dropped from the category list and each of its pages is placed individually by membership. This decides the same thing (which categories exist) with no extra questions, and judges each page on its own instead of moving the cluster whole.
