# Reproducing DecisionRAG on Natural Questions

Implementation plan for rebuilding DecisionRAG ([Wan, Jünger, Du et al., 2026](https://arxiv.org/abs/2610.35868)) on Natural Questions. This is milestone 1 of the [Navigator-Built Hierarchies proposal](../Navigator-Built%20Hierarchies%20Retrieval%20Indexes%20Constructed%20Entirely%20by%20a%20Decision.md). The rebuilt hierarchy and navigator are the baseline the proposal's Jev-built trees are compared against.

## Scope

- **Dataset:** Natural Questions, DAPR version. This is the only benchmark where DecisionRAG builds its own hierarchy. ConditionalQA and MTRAG come later.
- **Decision model:** pplx-decider-v1.2 (27B), self-hosted (FP8 on RTX 6000 Ada GPUs, or bf16 on two A6000s) with forked or fast scoring (see `../decision_models/README.md`), as a stand-in until the Jev API (1.13) can be used. GLiDE 27B, Kev-27B and JEV-27B were considered first and dropped. The navigator talks to it through a model-independent interface, so the Jev API can replace it.
- **Cluster descriptions:** Qwen3-8B, self-hosted on our GPU.
- **Authors' code and artifacts:** not used. Everything is rebuilt from the paper, and every unstated detail is decided below and recorded in config.

Because the decision model differs from the paper's, results are not expected to match the published numbers exactly (see [Success criteria](#success-criteria)).

## What the paper specifies

### Corpus and test set

- DAPR NQ corpus: 108,626 Wikipedia pages and 2,682,017 paragraphs.
- Test set: a fixed random sample of 500 of the 3,610 DAPR test questions, which come from NQ dev. Gold evidence is 1–3 paragraphs on one page.
- Some analyses use only the first 100 of the 500.

### Hierarchy (cluster → page → paragraph)

- Each page is represented by its title and first sentence, embedded with **e5-base-v2**.
- **k-means into 1,000 clusters**, holding 15–350 pages each (median 106).
- Each cluster gets a one-sentence description of at most 30 words from **Qwen3-8B**, written from up to 300 of the cluster's page titles, most typical first. The prompt (App. B.5), verbatim: "Write one sentence (at most 30 words) describing what the pages in this group are about. Name the main kinds of subjects it covers, including the less typical ones, so that a reader can tell whether a given Wikipedia page would belong to this group."

**What the paper does not evaluate** (checked against the full text, arXiv v1): it never measures the hierarchy directly. There is no intrinsic cluster metric, no comparison of k-means with another way of building the tree, no variation of k or the k-means seed, no per-stage routing recall (how often the gold page's cluster is pruned), no error analysis of where gold is lost on NQ, and no evaluation, example or ablation of the descriptions. The evidence about the hierarchy is end-to-end retrieval, the cluster-budget sweep (below), and one whole-pipeline number (§6.5): the dense top 100 contains the gold evidence more often than the navigated candidates (98.4% against 94.0%). Its limitations section (§7) says "uninformative descriptions can therefore hurt retrieval quality". This is the gap the proposal targets; we log the gold cluster's, page's and paragraph's rank at every stage so that per-level routing recall comes out of every run.

### Navigation

| Stage | Candidates | Scoring | Kept |
|---|---|---|---|
| 1. Clusters | 1,000 cluster descriptions | Binary P(yes), 8 parallel requests | Top 150 (15%); **we keep 10%** (see Deviations) |
| 2. Pages | About 17,500 page titles under the kept clusters | Binary P(yes), requests of at most 20k tokens | Top 30 |
| 3. Paragraphs | About 230: all paragraphs of the top 3 pages, the first 10 of pages ranked 4–10, the first 3 of pages ranked 11–30 | Binary P(yes) in one shared context, multiplied by the page's P(yes) | Ranked list |
| 4. Rerank | Top 5 paragraphs | Multiple choice over the 5; choice probabilities reorder them, the rest keep binary order | Final ranking |

- **Binary judgment:** P(Yes | shared context, candidate i), normalized over Yes and No only. Scores need not sum to 1.
- **Multiple choice:** probabilities over the options, summing to 1 (Jev's limit is 255 options).
- **Prompt context:** the query, then the candidates, numbered and in document order, grouped under their parents. Each stage builds a new context, and earlier probabilities are not shown to the model.
- **Pruning is final:** a dropped branch is never revisited for that query.
- **Question wording (App. B.1, B.5):**
  - Clusters, labelled "Topic nn": quoted as "the page with the information needed to answer the user's question [is] likely in Topic nn"; we ask "Is the page with the information needed to answer the user's question likely in Topic nn?"
  - Pages: "Is the information needed to answer the user's question on Page nn?"
  - Paragraphs: "Does Paragraph nn contain information needed to answer the user's question?"

### Published targets (Jev 1.13, 500 test questions)

| Metric | DecisionRAG | Dense + Qwen3-Reranker-8B |
|---|---|---|
| Hit@1 | 65.4 | 48.0 |
| R@10 | 86.7 | 89.0 |
| nDCG@10 | 76.0 | 69.0 |
| Median latency | 1.73 s | 5.8 s |

Cluster budget ablation (§6.6, Fig. 7, first 100 questions): keeping 15% of clusters gives R@10 86.2 (2.3¢, 1.7 s per query), against 84.5 for flat scoring of all 108,626 page titles (12.1¢, 4.5 s). Recall "rises steeply up to about 10% of the clusters and then stays level"; below 5% the gold page's cluster is often discarded, and at 1% R@10 is 63.7. Other budgets appear only in the plot.

## Gaps and decisions

These details are not given in the paper. Each is set in `config.yaml` so it can be changed and rerun.

### Data and evaluation

| Gap | Decision | Why |
|---|---|---|
| Which 500 of the 3,610 test questions | Uniform random sample (`random.Random(0).sample` of the sorted IDs), saved in sampled order to `splits/nq_test500.txt` and committed; "the first 100" means its first 100 lines | The paper's sample is not released; a fixed, committed list makes our runs repeatable |
| How R@10 is computed with several gold paragraphs | Fraction of gold paragraphs in the top 10, averaged over questions (DAPR/BEIR convention). Hit@10 (any gold in the top 10) is also reported | The standard convention; reporting both covers the other reading |
| Hit@1 and nDCG@10 | Hit@1: the top paragraph is gold. nDCG@10: binary relevance, computed with `pytrec_eval` | Standard definitions |

### Hierarchy

| Gap | Decision | Why |
|---|---|---|
| How the "first sentence" is extracted | Citation markers like `[1]` removed, then the first sentence (`pysbd`) of the page's first paragraph. If it has fewer than 4 words (captions, fragments), the next of the first 3 paragraphs is tried; capped at 100 words | A robust default for Wikipedia text; about 7% of first paragraphs are under 8 words |
| Input format for e5 | `passage: {title}. {first sentence}`, embeddings L2-normalized | e5 requires the `passage: ` prefix; normalizing makes k-means behave like cosine clustering |
| k-means settings | faiss k-means, k = 1,000, spherical, 25 iterations, 5 restarts, no subsampling | Fast and deterministic. We build seeds 0, 1 and 2 to measure how much the random clustering moves results |
| e5 pooling | Mean pooling over tokens (e5's own), fp16 on GPU, max 512 tokens | e5's documented usage |
| What "most typical" titles means | Titles sorted by cosine similarity to the cluster centroid, highest first; at most 300 | The natural reading of "most typical" for k-means |
| How titles are put into the description prompt, and generation settings | The paper's prompt verbatim, then "Page titles (most typical first):" and one title per line; greedy decoding, thinking off. Outputs over 30 words are shortened by the model with a second prompt (below), and only cut if still too long | The paper gives the prompt (App. B.5) but not the title layout or decoding; greedy decoding makes the descriptions repeatable. Over-long outputs were 5–7% of clusters in a first run, and cutting them left sentences unfinished |

Our first run used our own wording, written before we found the paper's prompt. It echoed "typical … less typical" and sometimes described only the first titles (e.g. "Lennon–McCartney songs" for a cluster that also holds George Harrison songs). A rewrite fixed that, but we use the paper's prompt for the reproduction; the rewrite is a candidate improvement for the proposal's trees:

> Below are the titles of Wikipedia pages in one group, most typical first. Write one sentence of at most 25 words naming the kinds of subjects in the group. Cover the whole list, including kinds that only appear further down, not just the first titles. Name kinds of subjects rather than individual titles, and do not use the words "typical" or "less typical". Output only the sentence.

Shortening prompt (only for outputs over 30 words):

> Shorten this description of a group of Wikipedia pages to one complete sentence of at most 25 words, keeping the kinds of subjects it names. Output only the sentence.
>
> {description}

### Navigation

| Gap | Decision | Why |
|---|---|---|
| Full prompts (only per-stage questions are given) | The paper's questions verbatim; the context is "User question: …" then the numbered candidates under their parent headings (`deciders/base.py: render`), which each decision-model backend puts into its own format | Keeps the published wording where it exists; the layout is shared by every backend |
| Candidate numbering | From 1 within each request (Topic 1…125, Page 1…n, Paragraph 1…n) | The paper says only "numbered" |
| Exact cluster-stage question | "Is the page with the information needed to answer the user's question likely in Topic nn?", clusters labelled "Topic nn" | App. B.5 quotes the clause and the label but not a full question sentence |
| How the 1,000 clusters are split into 8 requests | 125 clusters per request, in cluster-ID order | Even split; the paper gives no order |
| How pages are shown | Title only, under a "Topic: {description}" heading per cluster; kept clusters in cluster-ID order and pages in corpus order (document order, not stage-1 rank order); packed into requests of at most 20k context tokens without splitting a cluster | App. B.1: candidates "are listed in document order and grouped under their parent"; B.5: titles in requests of at most 20k tokens. Showing the cluster description as a heading is our reading of "grouped under their parent" |
| How paragraphs are shown | Full paragraph text under its page title; pages in corpus order and paragraphs in document order | App. B.1: document order, grouped under parent pages |
| Very long paragraphs | Cut at 380 words (about 512 tokens) | Keeps the shared context bounded; counted in words so it does not depend on the decision model's tokenizer; affects few paragraphs |
| Final rerank format | The 5 paragraphs as options in reading order, formatted as in stage 3 (under their page titles); question "Which paragraph contains the information needed to answer the user's question?" | App. B.6: the context "lists only these candidates, in reading order and formatted as in binary scoring"; the question wording is not given |
| Ties | Broken by document order | Deterministic |
| Pages with multiple clusters | Not applicable: k-means gives each page exactly one cluster | |

## Deviations from the paper

pplx-decider is a stand-in until the Jev API can be used; final numbers will come from Jev. For the pplx runs we trade a little fidelity for speed (about 1.3M tokens per question through a 27B model otherwise), and measure what each shortcut costs.

| Deviation | Why | How its cost is measured |
|---|---|---|
| Decision model: pplx-decider-v1.2 instead of Jev 1.13, with forked scoring (the state is encoded without seeing the question) | No Jev access; forked scoring avoids the 3–5 point loss of pplx's joint mode | Rerun with the Jev backend later |
| Keep 10% of clusters instead of 15% | Stage 2 is about two thirds of the work; 10% cuts it by a third. The paper's sweep shows recall levels off above about 10% | Stage 1 scores all 1,000 clusters, so every run reports gold-cluster recall at 1/5/10/15% |
| pplx `fast` mode: the shared question text is computed once, and tokens after the answer marker are dropped | About 1.8x fewer tokens per question | Smoke test `fast` step: agreement with forked on 1,200 needle questions |
| FP8 on RTX 6000 Ada | FP8 tensor cores; the model fits one GPU | Smoke test `reference` step against bf16 |

## Implementation

### Layout

```
decision_rag/
  IMPLEMENTATION.md, README.md, config.yaml
  src/decision_rag/
    data.py              DAPR NQ: pages, paragraphs, first sentences, test sample, loaders
    hierarchy.py         e5 embeddings, k-means, typical titles
    describe.py          Qwen3-8B cluster descriptions, tree.json
    check.py             quick e5 routing check of the trees (no decision model)
    deciders/            decision-model interface (base.py) and backends: pplx, jev (stub), fake (tests)
    navigate.py          the four stages
    metrics.py           Hit@1, R@10, Hit@10, nDCG@10, routing recall, cluster-budget recall, cost
  scripts/               prepare_data.py, build_hierarchy.py, navigate.py, evaluate.py
  slurm/                 prepare.sub, hierarchy.sub, navigate.sub
  splits/nq_test500.txt  the committed test sample
$DRAG_DIR/               data/nq, trees/nq_seed{0,1,2}, runs/<name>
```

### Decision-model interface

- `binary(requests)`: P(yes) per candidate; `choice(requests)`: probabilities over options. A request holds the query, the labelled candidates with their parent headings, and the question template; each backend renders it in its own model's format.
- A stage sends all its requests in one call; each backend parallelizes its own way. Every call returns its usage (requests, questions, tokens, seconds, cost).
- Swapping the model is `decider.backend` in `config.yaml`. The Jev backend is a stub until we have API access.

### Steps

1. Data — done.
2. Hierarchy: embeddings, k-means (seeds 0, 1, 2), descriptions, e5 check — done; descriptions rerun with the paper's prompt.
3. Navigator and metrics — written and tested on CPU with the keyword decider.
4. Runs, on the seed-0 tree:
   - 20-question pilot on one Ada GPU;
   - the first 100 questions, sharded;
   - all 500; seeds 1 and 2 if the budget allows.
5. Baseline, in parallel: dense retrieval over the 2.68M paragraphs reranked by Qwen3-Reranker-8B (the paper's comparison).
6. Optional: 20 questions with forked scoring and 15% of clusters, to measure what the speed deviations cost end to end.

## Success criteria

The numbers will not match the paper exactly: a different decision model (pplx instead of Jev 1.13), a different test sample, a different tree, the speed deviations above and different prompt layout. The reproduction counts as successful if the paper's main patterns hold:

1. Hit@1 is within a few points of 65.4, and above the dense-plus-reranker baseline run on our own sample.
2. The gold cluster is kept for most questions at 10% (gold-cluster recall levels off by about 10%).
3. The gap across tree seeds is reported if seeds 1 and 2 are run, so it is clear how much of any difference comes from the tree alone.

A gap from the paper's numbers that remains after this is attributed to the decision model, and stays open until the Jev API can be used.

## Outputs per run

`$DRAG_DIR/runs/<name>/`:

- `run.json`: tree seed, navigator settings, decision-model settings, git commit.
- `results-<shard>.jsonl`: per question, the gold cluster, page and paragraph ranks at every stage and whether each survived, stage sizes, usage per stage, the final top 100 paragraphs with scores, and the kept pages.
- `metrics.json` (from `scripts/evaluate.py`): Hit@1, R@10, Hit@10, nDCG@10, routing recall per stage, gold-cluster recall at 1/5/10/15%, median and p95 seconds and tokens per question.

Routing recall per stage shows where navigation loses the gold page. The paper does not report it; it is the main measurement for the proposal's later work.

## Open items

- [ ] Ada smoke test: FP8 against bf16, fast against forked, seconds per question.
- [ ] Describe rerun with the paper's prompt, and the e5 check.
- [ ] 20-question pilot.
- [ ] Jev backend, once API access and its request format are known.
- [ ] Baseline: dense retrieval + Qwen3-Reranker-8B.
