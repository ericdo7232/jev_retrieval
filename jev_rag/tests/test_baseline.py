"""CPU tests of the embedding baseline on synthetic unit vectors in 5 well-separated groups."""
import copy

import numpy as np

from jev_rag.baseline import embedding_tree
from jev_rag.build import Page, label_text
from jev_rag.config import load_config


def data(per=30, groups=5, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(dim)[:groups] * 5
    x = np.concatenate([c + rng.normal(size=(per, dim)) for c in centers]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    ids = list(range(100, 100 + per * groups))              # page ids are not row numbers
    group = {p: i // per for i, p in enumerate(ids)}
    pages = {p: Page(p, f"Page {p}", f"About group {group[p]}.") for p in ids}
    return x, ids, pages, group


def cfg():
    c = copy.deepcopy(load_config()["build"])
    c["e"] = 3
    return c


def test_recovers_groups_with_central_exemplars():
    x, ids, pages, group = data()
    node = embedding_tree(x, ids, pages, k=5, cfg=cfg(), seed=0)
    assert len(node["categories"]) == 5 and node["stats"]["memberships_per_page"] == 1.0
    for c in node["categories"]:
        assert len({group[int(p)] for p in c["members"]}) == 1           # pure
        sims = c["members"]
        ex = c["exemplars"]
        assert c["pivot"] == ex[0] and len(ex) == 3
        assert [sims[str(p)] for p in ex] == sorted((sims[str(p)] for p in ex), reverse=True)
        assert sims[str(ex[0])] == max(sims.values())                     # the pivot is the most central
        assert c["label"] == label_text(pages, ex, cfg())                 # same label code as the jev tree
    assert sorted(int(p) for c in node["categories"] for p in c["members"]) == ids


def test_matches_the_jev_trees_memberships():
    x, ids, pages, _ = data()
    node = embedding_tree(x, ids, pages, k=5, cfg=cfg(), memberships_per_page=1.5, m=3)
    per_page = {}
    for c in node["categories"]:
        for p in c["members"]:
            per_page[p] = per_page.get(p, 0) + 1
    assert abs(node["stats"]["memberships_per_page"] - 1.5) < 1 / len(ids) + 1e-9
    assert max(per_page.values()) <= 3 and len(per_page) == len(ids)
    hard = embedding_tree(x, ids, pages, k=5, cfg=cfg(), memberships_per_page=1.0)
    assert hard["stats"]["memberships_per_page"] == 1.0
