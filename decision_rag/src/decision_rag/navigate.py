"""DecisionRAG navigation: clusters -> pages -> paragraphs -> multiple-choice rerank, through a DecisionModel.

Per question (settings in config.yaml `navigate`; sources in IMPLEMENTATION.md):
  1. Clusters    all cluster descriptions ("Topic n"), split into `cluster_requests` requests in cluster-ID order;
                 binary P(yes); keep the top `cluster_budget` share.
  2. Pages       the titles of every page in the kept clusters, in document order (clusters by ID, pages in corpus
                 order) under their cluster's description; requests of at most `page_request_tokens` context
                 tokens, never splitting a cluster; binary P(yes); keep the top `pages_kept`.
  3. Paragraphs  chosen by the page's rank (`paragraph_rule`), shown in document order under their page title, all in
                 one request; score = P(paragraph) x P(its page).
  4. Rerank      the top `rerank` paragraphs as one multiple-choice question; they are reordered by its
                 probabilities, the rest keep their stage-3 order.
Each stage builds a new context; earlier scores are never shown to the model. Candidates are numbered from 1 within
each request. Ties are broken by document order.

Every result records the rank of the gold cluster, page and paragraph at each stage (and whether it survived), the
usage per stage, and the final ranking.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict

import numpy as np

from .deciders import BinaryRequest, Candidate, ChoiceRequest, Usage, render


def top(scores, keys, n):
    """Indices of the n highest scores; ties by key (document order)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], keys[i]))
    return order[:n]


def rank_of(ranked, gold):
    """1-based rank of the first gold item in a ranked list, or None if absent."""
    return next((i + 1 for i, x in enumerate(ranked) if x in gold), None)


def cut_words(text, n):
    w = text.split()
    return text if len(w) <= n else " ".join(w[:n]) + " ..."


class Corpus:
    """Page titles and paragraphs, indexed by page_idx (paragraphs sorted by page, then paragraph number)."""

    def __init__(self, titles, para_ids, para_pages, para_texts):
        self.titles = list(titles)
        self.para_ids = np.asarray(para_ids, dtype=object)
        self.para_texts = np.asarray(para_texts, dtype=object)
        para_pages = np.asarray(para_pages)
        if len(para_pages) > 1 and (np.diff(para_pages) < 0).any():
            raise ValueError("paragraphs must be sorted by page")
        self.start = np.searchsorted(para_pages, np.arange(len(self.titles)), side="left")
        self.end = np.searchsorted(para_pages, np.arange(len(self.titles)), side="right")
        self.page_of = dict(zip(self.para_ids, para_pages.tolist()))

    def paragraphs(self, page, first=None):
        s, e = int(self.start[page]), int(self.end[page])
        if first is not None:
            e = min(e, s + first)
        return list(range(s, e))  # row numbers, in document order

    @classmethod
    def load(cls):
        from .data import load_pages, load_paragraphs
        pages = load_pages().sort_values("page_idx")
        paras = load_paragraphs(columns=["_id", "page_idx", "text"])
        return cls(pages["title"].tolist(), paras["_id"].to_numpy(), paras["page_idx"].to_numpy(),
                   paras["text"].to_numpy())


class Navigator:
    def __init__(self, cfg, decider, tree, corpus):
        self.c = cfg["navigate"]
        self.q = self.c["questions"]
        self.decider = decider
        self.clusters = sorted(tree["clusters"], key=lambda cl: cl["id"])
        self.cluster_of = {p: cl["id"] for cl in self.clusters for p in cl["pages"]}
        self.corpus = corpus
        self._tokens = {}  # cached token counts of context lines

    def _count(self, line):
        if line not in self._tokens:
            self._tokens[line] = self.decider.count_tokens(line)
        return self._tokens[line]

    # ------------------------------------------------------------------ stages

    def stage_clusters(self, query):
        k = len(self.clusters)
        per = math.ceil(k / self.c["cluster_requests"])
        requests = []
        for s in range(0, k, per):
            chunk = self.clusters[s:s + per]
            requests.append(BinaryRequest(query, [Candidate(f"Topic {j + 1}", cl["description"])
                                                  for j, cl in enumerate(chunk)], self.q["cluster"]))
        res = self.decider.binary(requests)
        p = [x for row in res.p for x in row]
        ids = [cl["id"] for cl in self.clusters]
        kept = sorted(ids[i] for i in top(p, ids, math.ceil(self.c["cluster_budget"] * k)))
        ranked = [ids[i] for i in top(p, ids, k)]
        return dict(zip(ids, p)), kept, ranked, res.usage

    def page_requests(self, query, kept_clusters):
        """Kept clusters in ID order, their pages in corpus order, packed into requests under the token limit
        without splitting a cluster (a cluster larger than the limit gets a request of its own)."""
        limit = self.c["page_request_tokens"]
        by_id = {cl["id"]: cl for cl in self.clusters}
        requests, current, used = [], [], self._count(f"User question: {query}")
        base = used
        for cid in kept_clusters:
            cl = by_id[cid]
            heading = f"Topic: {cl['description']}"
            block = [(p, self.corpus.titles[p]) for p in cl["pages"]]
            cost = self._count(heading) + sum(self._count(f"Page 0: {t}") for _, t in block)
            if current and used + cost > limit:
                requests.append(current)
                current, used = [], base
            current.append((heading, block))
            used += cost
        if current:
            requests.append(current)
        out, pages = [], []
        for groups in requests:
            cands, ids = [], []
            for heading, block in groups:
                for p, title in block:
                    cands.append(Candidate(f"Page {len(cands) + 1}", title, heading))
                    ids.append(p)
            out.append(BinaryRequest(query, cands, self.q["page"]))
            pages.append(ids)
        return out, pages

    def stage_pages(self, query, kept_clusters):
        requests, page_ids = self.page_requests(query, kept_clusters)
        res = self.decider.binary(requests)
        ids = [p for row in page_ids for p in row]
        p = [x for row in res.p for x in row]
        ranked = [ids[i] for i in top(p, ids, len(ids))]
        return dict(zip(ids, p)), ranked, len(requests), res.usage

    def select_paragraphs(self, ranked_pages):
        """Rows of the paragraphs to score, by page rank (paragraph_rule), in document order."""
        rows = []
        for rank, page in enumerate(ranked_pages[:self.c["pages_kept"]], start=1):
            first = next(n for upto, n in self.c["paragraph_rule"] if rank <= upto)
            rows += self.corpus.paragraphs(page, first)
        return sorted(rows)

    def paragraph_candidates(self, rows):
        cut = self.c["paragraph_max_words"]
        return [Candidate(f"Paragraph {i + 1}", cut_words(self.corpus.para_texts[r], cut),
                          self.corpus.titles[self.corpus.page_of[self.corpus.para_ids[r]]])
                for i, r in enumerate(rows)]

    def stage_paragraphs(self, query, rows, page_p):
        res = self.decider.binary([BinaryRequest(query, self.paragraph_candidates(rows), self.q["paragraph"])])
        ids = [self.corpus.para_ids[r] for r in rows]
        score = [p * page_p[self.corpus.page_of[i]] for p, i in zip(res.p[0], ids)]
        order = top(score, rows, len(rows))  # ties: document order
        return [ids[i] for i in order], [score[i] for i in order], dict(zip(ids, res.p[0])), res.usage

    def stage_rerank(self, query, ranked_ids, row):
        """row: paragraph id -> corpus row, for the stage-3 candidates."""
        n = min(self.c["rerank"], len(ranked_ids))
        if n < 2:
            return ranked_ids, None, Usage()
        chosen = sorted(ranked_ids[:n], key=lambda pid: row[pid])  # reading (document) order
        res = self.decider.choice([ChoiceRequest(query, self.paragraph_candidates([row[p] for p in chosen]),
                                                 self.q["rerank"])])
        probs = dict(zip(chosen, res.p[0]))
        head = sorted(ranked_ids[:n], key=lambda pid: (-probs[pid], row[pid]))
        return head + ranked_ids[n:], probs, res.usage

    # ------------------------------------------------------------------ one question

    def run(self, qid, query, gold_paragraphs):
        t0 = time.perf_counter()
        gold_pages = {self.corpus.page_of[g] for g in gold_paragraphs if g in self.corpus.page_of}
        gold_clusters = {self.cluster_of[p] for p in gold_pages}

        cluster_p, kept, cluster_ranked, u1 = self.stage_clusters(query)
        page_p, page_ranked, n_page_requests, u2 = self.stage_pages(query, kept)
        rows = self.select_paragraphs(page_ranked)
        para_ranked, para_score, para_p, u3 = self.stage_paragraphs(query, rows, page_p)
        row = {self.corpus.para_ids[r]: r for r in rows}
        final, choice_p, u4 = self.stage_rerank(query, para_ranked, row)
        score_of = dict(zip(para_ranked, para_score))

        kept_pages = page_ranked[:self.c["pages_kept"]]
        g_cluster = rank_of(cluster_ranked, gold_clusters)
        g_page = rank_of(page_ranked, gold_pages)
        usage = {"clusters": asdict(u1), "pages": asdict(u2), "paragraphs": asdict(u3), "rerank": asdict(u4)}
        total = u1 + u2 + u3 + u4
        return {
            "qid": qid, "query": query, "gold_paragraphs": sorted(gold_paragraphs), "gold_pages": sorted(gold_pages),
            "gold_clusters": sorted(gold_clusters),
            "gold": {
                "cluster_rank": g_cluster, "cluster_kept": g_cluster is not None and g_cluster <= len(kept),
                "page_candidate": g_page is not None, "page_rank": g_page,
                "page_kept": g_page is not None and g_page <= len(kept_pages),
                "paragraph_rank_stage3": rank_of(para_ranked, gold_paragraphs),
                "paragraph_rank_final": rank_of(final, gold_paragraphs),
            },
            "sizes": {"clusters": len(cluster_p), "clusters_kept": len(kept), "page_candidates": len(page_p),
                      "page_requests": n_page_requests, "paragraph_candidates": len(rows)},
            "ranking": [str(x) for x in final[:self.c["ranking_kept"]]],
            "ranking_scores": [score_of[x] for x in final[:self.c["ranking_kept"]]],
            "rerank_p": {str(k): v for k, v in (choice_p or {}).items()},
            "pages_kept": [{"page": int(p), "title": self.corpus.titles[p], "p": page_p[p]} for p in kept_pages],
            "usage": usage, "tokens": total.tokens, "model_seconds": total.seconds,
            "seconds": time.perf_counter() - t0,
        }


def load_tree(seed):
    from .config import tree_dir
    return json.loads((tree_dir(seed) / "tree.json").read_text())
