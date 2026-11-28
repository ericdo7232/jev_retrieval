"""Navigator, metrics and run script on a synthetic tree (20 clusters x 3 pages x 5 paragraphs) with the keyword
decider, which "knows" the answer when the candidate shares words with the query."""
import json
import math
import sys

import pandas as pd
import pytest

from decision_rag.deciders import Result, Usage
from decision_rag.deciders.fake import FakeDecider
from decision_rag.metrics import evaluate, scores
from decision_rag.navigate import Corpus, Navigator

K, PAGES, PARAS = 20, 3, 5
QUERY = "where is zeta7 alpha2 fact"     # gold: cluster 7, its page 2 (page_idx 23), paragraph 3


def synthetic():
    titles, ids, page_of, texts = [], [], [], []
    for c in range(K):
        for j in range(PAGES):
            p = c * PAGES + j
            titles.append(f"zeta{c} alpha{j}")
            for k in range(PARAS):
                ids.append(f"d{p}-{k}")
                page_of.append(p)
                texts.append(f"zeta{c} alpha{j} paragraph{k}" + (" fact" if (p, k) == (23, 3) else ""))
    tree = {"clusters": [{"id": c, "description": f"Pages on zeta{c} subjects",
                          "pages": list(range(c * PAGES, (c + 1) * PAGES))} for c in reversed(range(K))]}
    return tree, Corpus(titles, ids, page_of, texts)


@pytest.fixture
def nav_cfg(cfg):
    cfg["navigate"].update(cluster_budget=0.10, cluster_requests=8, page_request_tokens=40, pages_kept=4,
                           paragraph_rule=[[1, None], [2, 2], [30, 1]], rerank=3, ranking_kept=10)
    return cfg


class Recorder(FakeDecider):
    """The keyword decider, keeping every request it was sent."""

    def __init__(self):
        self.binary_requests, self.choice_requests = [], []

    def binary(self, requests):
        self.binary_requests.append(requests)
        return super().binary(requests)

    def choice(self, requests):
        self.choice_requests.append(requests)
        return super().choice(requests)


def test_navigator_finds_the_gold_and_logs_every_stage(nav_cfg):
    tree, corpus = synthetic()
    d = Recorder()
    r = Navigator(nav_cfg, d, tree, corpus).run("q1", QUERY, {"d23-3"})
    assert r["gold"] == {"cluster_rank": 1, "cluster_kept": True, "page_candidate": True, "page_rank": 1,
                         "page_kept": True, "paragraph_rank_stage3": 1, "paragraph_rank_final": 1}
    assert r["ranking"][0] == "d23-3" and r["gold_pages"] == [23] and r["gold_clusters"] == [7]
    s = r["sizes"]
    assert s["clusters"] == 20 and s["clusters_kept"] == 2 and s["page_candidates"] == 6
    # Paragraphs: rank 1 page all 5, rank 2 page first 2, ranks 3-4 first 1 each.
    assert s["paragraph_candidates"] == 5 + 2 + 1 + 1
    assert r["usage"]["clusters"]["requests"] == math.ceil(K / math.ceil(K / 8))
    assert r["usage"]["rerank"]["requests"] == 1 and r["tokens"] > 0


def test_stage1_requests_are_in_cluster_id_order_and_numbered_per_request(nav_cfg):
    tree, corpus = synthetic()
    d = Recorder()
    Navigator(nav_cfg, d, tree, corpus).run("q1", QUERY, {"d23-3"})
    stage1 = d.binary_requests[0]
    assert [c.text for c in stage1[0].candidates] == [f"Pages on zeta{c} subjects" for c in range(3)]
    assert [c.label for c in stage1[1].candidates] == ["Topic 1", "Topic 2", "Topic 3"]
    assert stage1[0].question.startswith("Is the page with the information")


def test_stage2_lists_kept_clusters_in_document_order_not_rank_order(nav_cfg):
    tree, corpus = synthetic()
    d = Recorder()
    Navigator(nav_cfg, d, tree, corpus).run("q1", QUERY, {"d23-3"})
    # Stage 1 ranks cluster 7 first (keyword match), then cluster 0 (tie, broken by ID); stage 2 lists 0 before 7.
    headings = [c.group for req in d.binary_requests[1] for c in req.candidates]
    assert headings[0] == "Topic: Pages on zeta0 subjects" and headings[-1] == "Topic: Pages on zeta7 subjects"


def test_paragraph_score_is_multiplied_by_the_page_score(nav_cfg):
    tree, corpus = synthetic()
    nav = Navigator(nav_cfg, FakeDecider(), tree, corpus)
    rows = nav.corpus.paragraphs(5) + nav.corpus.paragraphs(40)   # equal P(yes): no query word matches
    ranked, score, para_p, _ = nav.stage_paragraphs("unrelated words", rows, {5: 0.1, 40: 0.9})
    assert all(pid.startswith("d40-") for pid in ranked[:5])        # the better page's paragraphs first
    assert score[0] == pytest.approx(para_p[ranked[0]] * 0.9)


def test_page_requests_document_order_token_limit_and_whole_clusters(nav_cfg):
    tree, corpus = synthetic()
    nav = Navigator(nav_cfg, FakeDecider(), tree, corpus)
    requests, pages = nav.page_requests(QUERY, [3, 7, 12])   # kept clusters, in ID order
    flat = [p for row in pages for p in row]
    assert flat == list(range(9, 12)) + list(range(21, 24)) + list(range(36, 39))  # document order
    assert len(requests) > 1
    for row in pages:                                          # never splits a cluster: all its pages or none
        for c in {p // PAGES for p in row}:
            assert set(range(c * PAGES, (c + 1) * PAGES)) <= set(row)
    for req in requests:                                       # labels restart at 1, grouped under the description
        assert req.candidates[0].label == "Page 1" and req.candidates[0].group.startswith("Topic: Pages on zeta")


def test_paragraphs_follow_the_page_rank_rule_in_document_order(nav_cfg):
    tree, corpus = synthetic()
    nav = Navigator(nav_cfg, FakeDecider(), tree, corpus)
    rows = nav.select_paragraphs([40, 5, 23, 0, 59])           # pages by rank; only the top 4 are kept
    assert rows == sorted(rows)
    by_page = pd.Series([corpus.page_of[corpus.para_ids[r]] for r in rows]).value_counts().to_dict()
    assert by_page == {40: 5, 5: 2, 23: 1, 0: 1}


class ChoosesLast(FakeDecider):
    def choice(self, requests):
        n = len(requests[0].options)
        return Result([[0.0] * (n - 1) + [1.0]], Usage(1, 1, 1, 0.0))


def test_rerank_reorders_only_the_top_options(nav_cfg):
    tree, corpus = synthetic()
    nav = Navigator(nav_cfg, ChoosesLast(), tree, corpus)
    ranked = ["d23-3", "d23-0", "d5-0", "d40-1", "d40-2"]
    rows = {pid: i for i, pid in enumerate(corpus.para_ids)}
    final, probs, _ = nav.stage_rerank(QUERY, ranked, rows)
    # Options in reading order are d5-0, d23-0, d23-3: the last one (d23-3) wins; the rest keep binary order.
    assert final[0] == "d23-3" and final[3:] == ["d40-1", "d40-2"] and sorted(final[:3]) == sorted(ranked[:3])
    assert probs["d23-3"] == 1.0


def test_scores_by_hand():
    s = scores(["a", "g1", "b", "g2"], {"g1", "g2"})
    assert s["hit@1"] == 0 and s["r@10"] == 1 and s["hit@10"] == 1
    assert s["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
    assert scores(["g"], {"g", "h"})["r@10"] == 0.5
    assert scores([], {"g"})["hit@1"] == 0


def test_evaluate_summarizes_results(nav_cfg):
    tree, corpus = synthetic()
    nav = Navigator(nav_cfg, FakeDecider(), tree, corpus)
    good = nav.run("q1", QUERY, {"d23-3"})
    miss = nav.run("q2", "nothing relevant here", {"d50-0"})
    m = evaluate([good, miss])
    assert m["questions"] == 2 and m["hit@1"] == 50.0
    assert m["routing"]["gold_cluster_kept"] == 50.0
    assert m["cluster_budget_recall"]["10%"] == 50.0


def test_run_script_resumes(drag_dir, nav_cfg, monkeypatch):
    """End to end through scripts/navigate.py with the keyword decider; a second run skips finished questions."""
    from decision_rag.config import nq_dir, splits_dir, tree_dir
    tree, corpus = synthetic()
    nq_dir().mkdir(parents=True)
    pd.DataFrame({"page_idx": range(len(corpus.titles)), "title": corpus.titles}).to_parquet(nq_dir() / "pages.parquet")
    pd.DataFrame({"_id": corpus.para_ids, "page_idx": [corpus.page_of[i] for i in corpus.para_ids],
                  "text": corpus.para_texts}).to_parquet(nq_dir() / "paragraphs.parquet")
    pd.DataFrame({"_id": ["q1", "q2"], "text": [QUERY, "zeta3 alpha0 paragraph1"]}).to_parquet(
        nq_dir() / "queries_test.parquet")
    pd.DataFrame({"query_id": ["q1", "q2"], "corpus_id": ["d23-3", "d9-1"], "score": [1, 1]}).to_parquet(
        nq_dir() / "qrels_test.parquet")
    splits_dir().mkdir(parents=True, exist_ok=True)
    (splits_dir() / "nq_test500.txt").write_text("q1\nq2\n")
    tree_dir(0).mkdir(parents=True)
    (tree_dir(0) / "tree.json").write_text(json.dumps(tree))

    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate as ev
    import navigate as script
    monkeypatch.setattr(script, "load_config", lambda: nav_cfg)
    monkeypatch.setattr(sys, "argv", ["navigate", "--run", "t", "--backend", "fake", "--shard", "0/1"])
    script.main()
    run_dir = drag_dir / "drag" / "runs" / "t"
    lines = (run_dir / "results-0of1.jsonl").read_text().splitlines()
    assert [json.loads(l)["qid"] for l in lines] == ["q1", "q2"]
    script.main()                                               # resume: nothing new
    assert len((run_dir / "results-0of1.jsonl").read_text().splitlines()) == 2
    assert json.loads((run_dir / "run.json").read_text())["decider"]["name"].startswith("fake")
    m = evaluate(ev.load_results(run_dir))
    assert m["questions"] == 2 and m["hit@1"] == 100.0


def test_set_overrides_decider_settings(nav_cfg):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import navigate as script
    cfg = script.apply_sets(nav_cfg, ["pplx.fp8=false", "pplx.mode=forked", "pplx.budget=8192"])
    assert cfg["decider"]["pplx"]["fp8"] is False and cfg["decider"]["pplx"]["mode"] == "forked"
    assert cfg["decider"]["pplx"]["budget"] == 8192
    with pytest.raises(SystemExit):
        script.apply_sets(nav_cfg, ["fp8=false"])
