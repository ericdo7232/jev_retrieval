# DecisionRAG on Natural Questions: results

Milestone 1: reproduce DecisionRAG ([arXiv 2610.35868](https://arxiv.org/abs/2610.35868)) on DAPR Natural Questions (108,626 pages, 2.68M paragraphs, the paper's 500-question test sample), with a pplx decision model standing in for Jev. Setup and decisions: [IMPLEMENTATION.md](IMPLEMENTATION.md). Decision models and scoring modes: [../decision_models/README.md](../decision_models/README.md).

All results are with **pplx-decider-flash-v1.3 (4B)** on one A6000 per shard, bf16, float32 readout, keeping 10% of clusters. The 27B pplx-decider-v1.2 passed its smoke tests but has not run the navigation pipeline (about 15 min per question on 2 × A6000); Jev itself needs API access we don't have.

Raw per-question results (rankings, scores, gold ranks per stage, tokens, time) are on the cluster in `$DRAG_DIR/runs/<run>/` (`results-*.jsonl`, `run.json` with the exact settings, `metrics.json`). Metrics: `scripts/evaluate.py --run <run>`.

## Scoring modes

Each stage asks one question per candidate about a shared context (the "state"). The modes differ only in how that request is computed:

| Mode | What it computes | Cost |
|---|---|---|
| `fast` | `forked`, plus the question text every question shares moved into the state; branches end at the readout marker | lowest |
| `forked` | the state computed once and cached; each question a branch that sees the state and itself; **the state never sees the questions** | ~1.4× fast |
| `isolated` | the checkpoint's own package as shipped: one sequence per request, the state sees every question (Flash's training layout); `key_budget` splits a request into parts of ≤ ~150 questions, each re-reading the state | ~7× fast |
| `isolated-fast` | isolated's computation with the per-question key copies replaced by an exact log-sum-exp merge (`decision_models/pplx/iso_merged.py`); with `key_budget: null`, one sequence per request | ~2× fast |

## Headline: 500 test questions

Runs `nq500-flash-r32` (fast) and `nq500-flash-forked-r32` (forked), 2026-11-30.

| | Hit@1 | R@10 | Hit@10 | nDCG@10 | Median s/question | GPU-hours (500 q) |
|---|---|---|---|---|---|---|
| **Flash, fast** | **47.0** | **62.0** | 63.6 | **54.5** | 100 (p95 116) | 14.2 |
| Flash, forked | 46.8 | 61.1 | 62.4 | 53.8 | 141 (p95 161) | 19.9 |
| Paper, Jev | 65.4 | 86.7 | – | 76.0 | 1.7 (API) | – |
| Paper, dense + Qwen3-Reranker-8B | 48.0 | 89.0 | – | 69.0 | – | – |

- **Flash is 18–25 points below Jev.** It ties dense + reranker on Hit@1 and is far below it on recall.
- **Fast and forked are tied.** On the same questions, Hit@1 differs on 89 (45 fast only, 44 forked only, McNemar p = 1.0); Hit@10 on 88 (47 vs 41, p = 0.59); gold page kept on 79 (39 vs 40, p = 1.0). Moving the shared question text into the state costs nothing, and fast is 1.4× cheaper, so fast is the default.
- **The 20-question pilot was luck:** fast scored 60.0 / 80.0 / 72.1 there (2026-11-29, bf16 readout), against 47.0 / 62.0 / 54.5 on 500. At 20 questions the standard error is about ±11 points; at 500, about ±2.

## Where the gold paragraph is lost (fast, 500 questions)

| Stage | Gold survives | Lost here |
|---|---|---|
| 1: clusters (keep 10% of 1,000) | 97.2% | 2.8 |
| 2: gold page among the page candidates | 97.2% | 0 |
| **2: gold page in the top 30 of ~11,500** | **73.0%** | **24.2** |
| 3: paragraph rule selects it (pages 1–3 all, 4–10 first 10, 11–30 first 3) | 66.8% | 6.2 |
| 3: ranked in the top 10 | 62.0% | 4.8 |

- **Stage 1 is on target:** gold cluster within 1% / 5% / 10% / 15% of clusters: 74.6 / 94.8 / 97.2 / 98.6%.
- **Stage 2 is the gap.** Flash ranks ~11,500 pages from their titles alone, across ~8 requests of 20k tokens. The paper's R@10 of 86.7 implies Jev keeps the gold page at least ~87% of the time.
- **Mostly far misses, not near ones.** Of the 121 gold pages lost at stage 2, 41 rank 31–100 and 80 rank past 100 (31–50: 22; 51–100: 19; 101–300: 28; 301–1,000: 26; past 1,000: 26). Keeping 100 pages instead of 30 would recover at most ~8 points, and would push the stage-3 state to ~75k tokens.
- **Not label confusion in long lists.** For those questions, only 18% (fast) and 12% (forked) of Flash's top 5 pages come from the gold page's own cluster (5% and 8% within 20 places of it). So Flash isn't mixing up neighbouring "Page n" labels; it judges other titles a better fit. Smaller page requests (`navigate.page_request_tokens`) were therefore not tried for fast.
- **Two kinds of miss** (examples): plausible pages that may well hold the answer, where NQ marks one page as gold (Patriots Super Bowls → "List of Super Bowl champions"; NCIS cast → "List of NCIS: New Orleans characters"); and odd picks of the right type (Long John Silver → Milo Minderbinder, Phryne Fisher, Madame Giry, while "Long John Silver" ranked 39th; Florence Cathedral ceiling → Michelangelo, Vivaldi, Erasmus).
- **Final ranking works:** once the gold paragraph is scored, it reaches the top 10 in 93% of cases (62.0 of 66.8).

## The shortcut that costs recall: the state not seeing the questions

### 20 questions (isolated pilot, `pilot20-flash-isolated-r32-kb3m`, against the same 20 from the 500 runs)

All columns but the last are Flash; only the scoring mode differs (isolated = Flash through its own package, in the layout it was trained on). The paper reports Jev on all 500 questions only, so its column is not on these 20; at n = 20 the standard error is about ±11 points.

| | isolated | fast | forked | Paper, Jev (500 q) |
|---|---|---|---|---|
| Hit@1 | 75.0 | 60.0 | 55.0 | 65.4 |
| R@10 | 85.0 | 75.0 | 75.0 | 86.7 |
| nDCG@10 | 79.4 | 68.0 | 65.3 | 76.0 |
| Gold page kept | 95% | 85% | 85% | not reported |
| Median s/question | 687 | 107 | 149 | 1.7 (API) |

Stage-2 failures came back under isolated: Long John Silver 39 → 1, Patriots 98 → 3, Scooby-Doo 124 → 7, Wonder Woman Blu-ray 11 → 2. Isolated had the better gold page rank on 10 questions, fast on 4 (5 tied). Hit@1 differed on 5 questions only (4 vs 1, not significant).

### 100 questions (first 100 of the 500; 2026-12-03)

All Flash columns differ only in scoring mode. The paper's Jev numbers are on all 500 questions (it reports no per-stage routing), so that column is a reference, not a paired comparison; at n = 100 the standard error is about ±5 points. On the full 500, Flash fast scores 47.0 / 62.0 / 54.5, so these first 100 are somewhat easier than average for Flash.

| | fast | forked | isolated | isolated-fast (no parts) | Paper, Jev (500 q) |
|---|---|---|---|---|---|
| Hit@1 | 53.0 | 50.0 | 52.0 | 41.0 | 65.4 |
| R@10 | 62.7 | 58.7 | **73.0** | 51.7 | 86.7 |
| Hit@10 | 64.0 | 60.0 | **76.0** | 53.0 | not reported |
| nDCG@10 | 57.2 | 53.6 | **62.8** | 46.3 | 76.0 |
| Gold page kept | 74 | 73 | **84** | 63 | not reported |
| Gold paragraph scored | 67 | 66 | 78 | 54 | not reported |
| Median s/question | 101 | 142 | 691 | 209 | 1.7 (API) |
| Median tokens/question | 477k | 680k | 3,284k | 932k | – |
| Stage-2 tokens (median) | 381k | 565k | 3,125k | 805k | – |

**From Jev to Flash:** on these 100, Flash isolated (Flash at its best, in its trained layout) is 13.4 points below Jev on Hit@1, 13.7 on R@10 and 13.2 on nDCG@10; Flash fast is 12.4, 24.0 and 18.8 below. So of fast's 24-point R@10 gap to Jev, isolated closes about 10 points; the remaining ~14 points look like Flash vs Jev. Caveat: Jev's numbers are on 500 questions and these on 100, and Flash fast scores higher on these 100 than on all 500.

Paired (questions only A gets right / only B):

| | Hit@1 | Hit@10 | Gold page kept |
|---|---|---|---|
| isolated vs fast | 8 / 9, p = 1.0 | **16 / 4, p = 0.012** | **12 / 2, p = 0.013** |
| isolated-fast vs fast | 5 / 17, p = 0.017 | 8 / 19, p = 0.052 | 10 / 21, p = 0.071 |
| isolated-fast vs isolated | 7 / 18, p = 0.043 | 3 / 26, p < 0.001 | 3 / 24, p < 0.001 |
| isolated-fast vs forked | 10 / 19, p = 0.136 | 11 / 18, p = 0.265 | 13 / 23, p = 0.132 |

- **Isolated beats fast on recall, significantly: Hit@10 +12, gold page kept +10. Hit@1 is tied.** The shortcut shared by fast and forked (the state never sees the questions, unlike training) costs stage-2 recall, not the top answer. So part of the gap to the paper is our implementation, not only Flash vs Jev. The price is ~7× the time.
- **Isolated-fast without parts is much worse than isolated** (gold page kept 3 vs 24). Most likely the layout, not the merge: without parts, a stage-2 request is ~20k tokens of state plus ~1,400 questions of ~56 tokens, which the package halves into sequences of ~60k tokens, twice Flash's 30,720-token training length; isolated's parts (≤ ~150 questions, ~28k tokens) stay within it. Isolated-fast and isolated disagree on the gold page rank on 74 of 97 questions (more than 10× apart on 29; median rank 8 vs 2). A merge bug is not yet ruled out (the GPU self-check only covers a small request).
- **No cheap middle ground with 20k-token page requests:** staying within the training length allows at most ~190 questions per 20k-token state, which is about isolated's parts already; more questions per part leaves the training length, fewer means re-reading the state more.

## Instability and fusion (500 questions, fast vs forked)

- **Individual questions move a lot** although the totals tie: Hit@1 differs on 89 of 500 questions, and the gold page rank changes more than 10-fold on 70 (fast vs forked differ only in where the shared question text sits). Many pages sit at nearly the same score.
- **Offline fusion** of the two runs' saved top-100 paragraph scores:

  | | Hit@1 | R@10 | Hit@10 | nDCG@10 |
  |---|---|---|---|---|
  | fast | 47.0 | 62.0 | 63.6 | 54.5 |
  | forked | 46.8 | 61.1 | 62.4 | 53.8 |
  | fused, sum of scores | 45.8 | **67.6** | **69.2** | **56.2** |
  | fused, reciprocal rank | 44.0 | 59.8 | 61.4 | 51.6 |

  The gain comes mostly from stage 2: the two runs keep different pages, and their union holds the gold page for 81% of questions (405 of 500) against 73% for one run. Cost: 2.4× one fast run. Exploratory only: two fusion rules were tried on the test set.

## Fixes found along the way

- **bf16 readout ties (2026-11-29).** The readout logits were bf16 (~3 significant digits), so P(yes) took few distinct values and hundreds of the ~11,500 stage-2 pages tied exactly, with document order breaking the ties. That made gold page ranks jump between fast and forked (2 → 51, 580 → 23). The readout now runs in float32 (`pplx.readout_fp32`, default true); all results above use it.
- **Stage 3 exceeds Flash's training length.** Stage 3 sends all selected paragraphs in one request: a ~46k-token state, against training sequences of at most 30,720 tokens. Our scorer has no limit, so every mode runs it that way. It doesn't look like the bottleneck (93% of scored gold paragraphs reach the top 10).
- **The package's isolated mode needed two settings.** Its default `max_length` (32,768) rejects stage 3 (`LengthError`, 45,891 tokens), so `pplx.max_length` is 65,536. Its attention then copies the state's keys once per question (49.5 GiB for one request, out of memory), so `pplx.key_budget` (3M, ~12 GiB) splits a request into parts, each re-reading the state, the package's own rule for over-length requests.

## Speed (1 × A6000, bf16)

| | Median s/question | Notes |
|---|---|---|
| Flash fast | 100 | smoke test estimated ~1.9 min at 15% of clusters |
| Flash forked | 141 | |
| Flash isolated | 691 | |
| Flash isolated-fast (no parts) | 209 | |
| v1.2 (27B) forked, 2 × A6000 | ~900 | smoke-test estimate only |

## Not yet measured

- **Isolated-fast with isolated's parts** (bug check: should reproduce the isolated pilot), and **isolated-fast with 5k-token page requests** (one sequence per request within the training length: a candidate cheap trained-layout mode).
- **The 27B v1.2 model end to end**, and **Jev**.
- **Dense retrieval + Qwen3-Reranker-8B** run by us (the paper's numbers are quoted above).
- **Tree seeds 1 and 2** (how much k-means randomness alone moves the scores).

## Bottom line

The DecisionRAG pipeline reproduces with Flash at 47.0 / 62.0 / 54.5 (Hit@1 / R@10 / nDCG@10) on the 500 test questions, against the paper's 65.4 / 86.7 / 76.0 with Jev. The gap sits at stage 2, ranking ~11,500 pages by title. Part of it is our forked/fast shortcut (~10 points of recall against Flash's trained layout, at 7× the time); the rest is Flash vs Jev.
