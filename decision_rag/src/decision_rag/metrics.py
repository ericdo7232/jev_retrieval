"""Retrieval metrics over navigator results (one dict per question, as written by navigate.Navigator.run).

  Hit@1    the top paragraph is gold
  R@10     fraction of the question's gold paragraphs in the top 10 (DAPR/BEIR convention)
  Hit@10   any gold paragraph in the top 10
  nDCG@10  binary relevance: sum over gold in the top 10 of 1/log2(rank+1), divided by the best possible
Routing recall per stage: the gold cluster kept after stage 1, the gold page kept after stage 2 (top 30), any gold
paragraph scored in stage 3. The cluster-budget curve comes from the gold cluster's stage-1 rank.
All in percent, averaged over questions.
"""
from __future__ import annotations

import math
import statistics

PAPER = {"hit@1": 65.4, "r@10": 86.7, "ndcg@10": 76.0}  # DecisionRAG with Jev 1.13, 500 questions
BASELINE = {"hit@1": 48.0, "r@10": 89.0, "ndcg@10": 69.0}  # dense + Qwen3-Reranker-8B (paper)


def scores(ranking, gold, k=10):
    gold = set(gold)
    top = ranking[:k]
    hits = [i for i, x in enumerate(top) if x in gold]
    dcg = sum(1 / math.log2(i + 2) for i in hits)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return {"hit@1": float(bool(ranking) and ranking[0] in gold), "r@10": len(hits) / len(gold),
            "hit@10": float(bool(hits)), "ndcg@10": dcg / ideal if ideal else 0.0}


def percentile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def evaluate(results, budgets=(0.01, 0.05, 0.10, 0.15)):
    if not results:
        raise ValueError("no results")
    n = len(results)
    per_q = [scores(r["ranking"], r["gold_paragraphs"]) for r in results]
    out = {"questions": n, **{m: 100 * statistics.mean(s[m] for s in per_q) for m in per_q[0]}}
    g = [r["gold"] for r in results]
    k = results[0]["sizes"]["clusters"]
    out["routing"] = {
        "gold_cluster_kept": 100 * statistics.mean(x["cluster_kept"] for x in g),
        "gold_page_candidate": 100 * statistics.mean(x["page_candidate"] for x in g),
        "gold_page_kept": 100 * statistics.mean(x["page_kept"] for x in g),
        "gold_paragraph_scored": 100 * statistics.mean(x["paragraph_rank_stage3"] is not None for x in g),
    }
    ranks = [x["cluster_rank"] for x in g]
    out["cluster_budget_recall"] = {f"{round(b * 100)}%": 100 * statistics.mean(
        r is not None and r <= math.ceil(b * k) for r in ranks) for b in budgets}
    out["cost"] = {
        "seconds_median": statistics.median(r["seconds"] for r in results),
        "seconds_p95": percentile([r["seconds"] for r in results], 0.95),
        "tokens_median": statistics.median(r["tokens"] for r in results),
        "page_candidates_median": statistics.median(r["sizes"]["page_candidates"] for r in results),
    }
    return out


def table(m):
    lines = [f"{m['questions']} questions          ours   paper (Jev)   dense+reranker (paper)"]
    for key, name in [("hit@1", "Hit@1"), ("r@10", "R@10"), ("hit@10", "Hit@10"), ("ndcg@10", "nDCG@10")]:
        p, b = PAPER.get(key), BASELINE.get(key)
        lines.append(f"  {name:<8}          {m[key]:5.1f}   {p if p else '-':>11}   {b if b else '-':>22}")
    lines.append("routing recall (gold survives the stage): " +
                 ", ".join(f"{k} {v:.1f}" for k, v in m["routing"].items()))
    lines.append("gold cluster within budget: " +
                 ", ".join(f"{k} {v:.1f}" for k, v in m["cluster_budget_recall"].items()))
    c = m["cost"]
    lines.append(f"per question: median {c['seconds_median']:.0f} s (p95 {c['seconds_p95']:.0f} s), "
                 f"{c['tokens_median']:.0f} tokens, {c['page_candidates_median']:.0f} page candidates")
    return "\n".join(lines)
