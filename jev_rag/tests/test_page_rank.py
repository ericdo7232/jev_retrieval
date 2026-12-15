"""scripts/page_rank.py: pages read in leaf order up to a budget, then ranked by similarity."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import page_rank as pr  # noqa: E402


def test_read_pages_is_budgeted_and_prefix_consistent():
    members = [[0, 1, 2], [2, 3], [4, 5, 6, 7]]          # page 2 in two leaves (overlap counts once)
    order = [1, 0, 2]
    rng = np.random.default_rng(0)
    r = pr.read_pages(order, members, 4, rng)
    assert len(r) == 4 and len(set(r.tolist())) == 4
    assert set(r[:2].tolist()) == {2, 3}                   # the first leaf is read whole first
    assert set(r.tolist()) <= {0, 1, 2, 3}
    assert len(pr.read_pages(order, members, 100, rng)) == 8   # never more than the tree


def test_evaluate_and_dense():
    members = [[0, 1], [2, 3], [4, 5]]
    total = 6
    sims = np.array([[0.9, 0.1, 0.2, 0.3, 0.4, 0.5],      # q0: gold 0, leaf 0 first: read, rank 1
                     [0.1, 0.2, 0.3, 0.9, 0.8, 0.0],      # q1: gold 4, leaf 1 first then 2: rank 2 once read
                     [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]])     # q2: gold page not in the tree
    scores = np.array([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]])
    golds = [0, 4, None]
    res = pr.evaluate(scores, members, sims, golds, total, budgets=(1 / 6, 4 / 6, 1.0))
    assert res[1 / 6]["read"] == 1 / 3                     # 1 page: only q0 can have its gold read
    assert res[4 / 6]["read"] == 2 / 3 and res[4 / 6]["hit@1"] == 1 / 3 and res[4 / 6]["hit@10"] == 2 / 3
    assert res[1.0]["read"] == 2 / 3                       # q2 never: its gold is not in the tree
    d = pr.dense(sims, golds, total, budgets=(1 / 6, 1.0))
    assert d[1 / 6]["read"] == 1 / 3 and d[1.0]["hit@1"] == 1 / 3 and d[1.0]["hit@10"] == 2 / 3
