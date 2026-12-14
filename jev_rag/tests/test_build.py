"""CPU tests of the option A builder with the fake (keyword-overlap) decider on a synthetic corpus of 5 topics."""
import copy
import random
from collections import Counter

import pytest

from jev_rag.build import Builder, Cluster, Page, build_tree
from jev_rag.config import load_config
from decision_rag.deciders import load_decider

TOPICS = {
    "music": ["beatles", "song", "album", "lennon", "guitar", "lyrics"],
    "australia": ["australia", "sydney", "coast", "state", "melbourne", "outback"],
    "space": ["planet", "orbit", "solar", "moon", "nasa", "comet"],
    "sport": ["basketball", "nba", "court", "player", "season", "coach"],
    "chemistry": ["chemical", "element", "atom", "molecule", "acid", "reaction"],
}


def corpus(per_topic=20, seed=0):
    rng = random.Random(seed)
    pages, topic_of = {}, {}
    for t, vocab in TOPICS.items():
        for k in range(per_topic):
            pid = len(pages)
            pages[pid] = Page(pid, f"{vocab[0].title()} {pid}", " ".join(rng.sample(vocab, 3)) + ".")
            topic_of[pid] = t
    return pages, topic_of


def config(**merge):
    """Small settings for the synthetic corpus. tau 0.95: with the fake (word-overlap) decider, halves of one topic
    score ~0.85 on the members test and different topics >= 0.98 (the real model's tau is open)."""
    c = copy.deepcopy(load_config()["build"])
    c.update(r=15, e=3, cleanup_min_size=2, depth=1)
    c["merge"].update({"test": "members", "n_sep": 5, "tau": 0.95, "min_clusters": 2, "max_rounds": 10, **merge})
    return c


@pytest.fixture
def fake():
    return load_decider(load_config(), backend="fake")


def purity(node, topic_of):
    """Share of pages whose top category's members are mostly their own topic."""
    major = {}
    for c in node["categories"]:
        counts = Counter(topic_of[int(m)] for m in c["members"])
        major[c["id"]] = counts.most_common(1)[0][0] if counts else None
    ok = total = 0
    for c in node["categories"]:
        for m, p in c["members"].items():
            total += 1
            ok += major[c["id"]] == topic_of[int(m)]
    return ok / total


def test_root_split_recovers_the_topics(fake):
    pages, topic_of = corpus()
    root, log = build_tree(fake, config(), pages)
    s = root["stats"]
    assert s["clusters_after_assign"] > 5 and len(root["categories"]) == 5, s
    assert purity(root, topic_of) == 1.0
    assert all(c["pivot"] in c["exemplars"] and len(c["exemplars"]) <= 3 for c in root["categories"])
    assert {r["step"] for r in log.rows} == {"assign", "represent", "candidates", "member", "membership"}
    passes = len(s["refine_rounds"])                                 # one membership pass per refinement round
    assert sum(r["step"] == "assign" for r in log.rows) == 100
    assert sum(r["step"] == "membership" for r in log.rows) == 100 * passes
    assert all(abs(sum(r["p"]) - 1) < 1e-4 for r in log.rows)
    placed = {int(m) for c in root["categories"] for m in c["members"]}
    assert placed == set(pages)  # every page has a category


def test_the_test_blocks_merges_the_mutual_rule_allows(fake):
    """The proposal's rule (mutual picks only) merges across topics down to the floor; the test stops at them."""
    pages, topic_of = corpus()
    strict, _ = build_tree(fake, config(), pages)
    loose, _ = build_tree(fake, config(test="none"), pages)
    assert len(loose["categories"]) < len(strict["categories"]) and purity(loose, topic_of) < 1.0


@pytest.mark.parametrize("test", ["members", "separability"])
def test_split_topics_score_lower_than_different_topics(fake, test):
    pages, topic_of = corpus()
    b = Builder(fake, config(test=test), pages)
    music = [p for p, t in topic_of.items() if t == "music"]
    space = [p for p, t in topic_of.items() if t == "space"]
    clusters = [Cluster(1, music[::2]), Cluster(2, music[1::2]), Cluster(3, space[:10])]  # arbitrary halves
    b.represent(clusters)
    f = b.member_similarity if test == "members" else b.separability
    same, different = f([(clusters[0], clusters[1]), (clusters[0], clusters[2])], rnd=1)
    assert different > 0.95 and same < 0.8, (same, different)


def test_min_clusters_is_a_floor(fake):
    pages, _ = corpus()
    root, _ = build_tree(fake, config(test="none", min_clusters=4), pages)
    assert root["stats"]["clusters_after_merge"] >= 4


def test_overlap_rule_and_flags(fake):
    pages, _ = corpus()
    c = config()
    c["overlap"].update(rule="none")
    single, _ = build_tree(fake, c, pages)
    assert single["stats"]["memberships_per_page"] == 1.0
    c["overlap"].update(rule="dropoff", delta=100.0, m=2)  # everything within delta: exactly m memberships
    c["flat_flag"] = 0.0
    double, _ = build_tree(fake, c, pages)
    assert double["stats"]["memberships_per_page"] == 2.0


def test_depth_two_splits_large_categories_again(fake):
    pages, _ = corpus(per_topic=30)
    c = config()
    c.update(depth=2, max_leaf=20, r=10)
    root, _ = build_tree(fake, c, pages)
    big = [x for x in root["categories"] if x["size"] > 20]
    assert big and all("children" in x and x["children"]["level"] == 2 for x in big)
    assert all("children" not in x for x in root["categories"] if x["size"] <= 20)


def test_label_formats(fake):
    pages, _ = corpus()
    c = config()
    b = Builder(fake, c, pages)
    cl = Cluster(1, [0, 1, 2], pivot=0, exemplars=[0, 1, 2])
    b.c["label_format"] = "titles"
    assert b.label_text(cl) == "; ".join(pages[i].title for i in (0, 1, 2))
    b.c["label_format"] = "pivot_sentence"
    assert b.label_text(cl) == f"{pages[0].title}. {pages[0].sentence} Also: {pages[1].title}; {pages[2].title}"
    b.c["label_format"] = "all_sentences"
    assert b.label_text(cl).count(" | ") == 2


def test_check_limits_keeps_every_question_within_max_options():
    from jev_rag.build import check_limits
    check_limits(load_config()["build"])                       # the shipped settings pass
    for change in ({"r": 255}, {"represent_sample": 300}, {"max_options": 100}):
        c = copy.deepcopy(load_config()["build"])
        c.update(change)
        with pytest.raises(ValueError, match="max_options"):
            check_limits(c)
    c = copy.deepcopy(load_config()["build"])
    c["merge"]["member_options"] = 200
    with pytest.raises(ValueError, match="member_options"):
        check_limits(c)


def test_build_refuses_before_any_call(fake):
    c = config()
    c["r"] = 300
    with pytest.raises(ValueError, match="depth"):
        build_tree(fake, c, corpus()[0])


def refine_config(rounds=3, stop=0.02):
    c = config()
    c["refine"] = {"rounds": rounds, "stop_moved": stop}
    c["overlap"] = {"rule": "none", "delta": 0.693, "m": 1}
    return c


def test_refine_relabels_from_new_members_and_stops(fake):
    pages, topic_of = corpus()
    music = [p for p in pages if topic_of[p] == "music"]
    space = [p for p in pages if topic_of[p] == "space"]
    b = Builder(fake, refine_config(), pages)
    a = Cluster(1, sorted(music[:16] + space[:4]), exemplars=[space[0], space[1], music[0]])  # label mostly space
    s = Cluster(2, sorted(space[4:] + music[16:]), exemplars=[space[4], space[5], space[6]])
    ids = sorted(music + space)
    snaps = []
    cats, members, _, _, log = b.refine(ids, [a, s], snaps)
    assert log[0]["round"] == 0 and log[0]["moved"] is None
    final = {c.id: c for c in cats}
    assert all(topic_of[x] == "music" for x in final[1].exemplars)  # A's label now comes from its music members
    tops = {pid: cats[max(range(len(cats)), key=lambda j: members[j].get(pid, 0))].id for pid in ids}
    assert {tops[p] for p in music} == {1} and {tops[p] for p in space} == {2}
    assert len(log) < 4 and log[-1]["moved"] < 0.02                 # stopped early on the moved-pages rule
    assert len(snaps) == len(log)


def test_refine_drops_categories_nobody_picks_first(fake):
    pages, topic_of = corpus()
    music = [p for p in pages if topic_of[p] == "music"]
    space = [p for p in pages if topic_of[p] == "space"]
    chem = [p for p in pages if topic_of[p] == "chemistry"]
    b = Builder(fake, refine_config(), pages)
    cats = [Cluster(1, music, exemplars=music[:3]), Cluster(2, space, exemplars=space[:3]),
            Cluster(3, chem[:2], exemplars=chem[:2])]               # no page of the build is about chemistry
    out, _, _, _, log = b.refine(sorted(music + space), cats)
    assert [c.id for c in out] == [1, 2] and log[1]["dropped_empty"] == 1


def test_final_cleanup_drops_categories_that_end_small(fake):
    """A category can pass cleanup and still end under cleanup_min_size after the final membership pass; it is
    dropped there and every page chooses again among the rest."""
    pages, topic_of = corpus()
    music = [p for p in pages if topic_of[p] == "music"]
    space = [p for p in pages if topic_of[p] == "space"]
    chem = [p for p in pages if topic_of[p] == "chemistry"]
    c = refine_config()
    c["cleanup_min_size"] = 5
    ids = sorted(music + space + chem[:2])                          # only 2 chemistry pages in this build
    cats = [Cluster(1, music, exemplars=music[:3]), Cluster(2, space, exemplars=space[:3]),
            Cluster(3, chem[:2], exemplars=chem[:2])]
    for passes, want in ((0, [1, 2, 3]), (3, [1, 2])):
        c["final_cleanup_passes"] = passes
        b = Builder(fake, c, pages)
        members, flagged, objective, _ = b.membership(ids, cats)
        assert len(members[2]) == 2                                 # ended under the floor
        out, members, _, _, stats = b.final_cleanup(ids, cats, members, flagged, objective)
        assert [x.id for x in out] == want and len(stats) == (passes > 0)
        assert {p for m in members for p in m} == set(ids)          # every page still has a category


def test_refine_rounds_zero_is_version_one(fake):
    pages, _ = corpus()
    root, log = build_tree(fake, refine_config(rounds=0), pages)
    assert [r["round"] for r in root["stats"]["refine_rounds"]] == [0] and len(log.snapshots) == 1


def test_build_with_refinement_keeps_every_round(fake):
    pages, _ = corpus()
    root, log = build_tree(fake, refine_config(rounds=3, stop=0.0), pages)
    rounds = root["stats"]["refine_rounds"]
    assert len(log.snapshots) == len(rounds) == 4
    assert log.snapshots[-1]["categories"] == root["categories"]
    assert {r["step"] for r in log.rows if r.get("round") == 2} >= {"represent", "membership"}


def uneven_corpus():
    """music: 80 pages; the other four topics: 5 pages each. Random pivots land mostly in music."""
    pages, topic_of = corpus(per_topic=5)
    rng = random.Random(1)
    for _ in range(75):
        pid = len(pages)
        pages[pid] = Page(pid, f"Beatles {pid}", " ".join(rng.sample(TOPICS["music"], 3)) + ".")
        topic_of[pid] = "music"
    return pages, topic_of


def test_plusplus_seeding_covers_rare_topics(fake):
    pages, topic_of = uneven_corpus()
    ids = sorted(pages)
    covered = {}
    for method in ("random", "plusplus"):
        cfg = config()
        cfg["r"] = 5
        cfg["seeding"] = {"method": method, "start": 1, "per_round": 1, "sample": 1000, "weight": "none", "power": 1}
        hits = []
        for seed in range(5):
            cfg["seed"] = seed
            b = Builder(fake, cfg, pages)
            piv = b.seed(ids)
            assert len(piv) == 5 and len(set(piv)) == 5
            hits.append(len({topic_of[x] for x in piv}))
            if method == "plusplus":
                st = b.seed_stats
                assert len(st) == 4 and sum(r["p_none_mean_picked"] for r in st) > sum(r["p_none_mean"] for r in st)
                assert {r["step"] for r in b.log.rows} == {"seed"} and b.log.rows[0]["options"][-1] == "None"
        covered[method] = sum(hits) / len(hits)
    assert covered["plusplus"] >= covered["random"] + 1, covered      # 4.0 vs 2.6 topics of 5


def test_plusplus_build_end_to_end(fake):
    pages, topic_of = uneven_corpus()
    cfg = config()
    cfg["seeding"] = {"method": "plusplus", "start": 3, "per_round": 4, "sample": 50, "weight": "none", "power": 1}
    root, log = build_tree(fake, cfg, pages)
    assert root["stats"]["seeding"] and root["stats"]["clusters_after_assign"] <= cfg["r"]
    assert {int(m) for c in root["categories"] for m in c["members"]} == set(pages)
    assert len({topic_of[c["pivot"]] for c in root["categories"]}) == 5


def test_contrastive_labels_avoid_a_page_that_fits_every_group(fake):
    """Group A holds a broad page sharing words with every group. Represent alone ranks it first (most typical: it
    shares the most words with A's members); contrast moves A's pivot to a page of A only, since the broad page fits
    the other groups too (low P(None))."""
    pages = {0: Page(0, "Overview", "beatles song album sydney coast planet orbit."),   # broad: fits A, B and C
             1: Page(1, "Beatles", "beatles song lyrics."), 2: Page(2, "Lennon", "beatles album guitar."),
             3: Page(3, "Sydney", "sydney coast state."), 4: Page(4, "Melbourne", "sydney coast outback."),
             5: Page(5, "Planet", "planet orbit moon."), 6: Page(6, "Comet", "planet orbit comet.")}
    cfg = config()
    cfg["represent_prompt"] = "common"
    plain = Builder(fake, copy.deepcopy(cfg), pages)
    a, b, c = (Cluster(1, [0, 1, 2]), Cluster(2, [3, 4]), Cluster(3, [5, 6]))
    plain.represent([a, b, c])
    plain.contrast([a, b, c], "assign")                       # disabled by default: nothing changes
    assert not plain.contrast_stats and not [r for r in plain.log.rows if r["step"] == "contrast"]

    cfg["contrastive"] = {"enabled": True, "candidates": 10, "power": 1.0}
    b2 = Builder(fake, cfg, pages)
    a, b, c = (Cluster(1, [0, 1, 2]), Cluster(2, [3, 4]), Cluster(3, [5, 6]))
    a.typical = {0: 0.6, 1: 0.2, 2: 0.2}                      # what represent would say: the broad page first
    a.pivot, a.exemplars = 0, [0, 1, 2]
    b.pivot, b.exemplars, b.typical = 3, [3, 4], {3: 0.5, 4: 0.5}
    c.pivot, c.exemplars, c.typical = 5, [5, 6], {5: 0.5, 6: 0.5}
    b2.contrast([a, b, c], "assign")
    assert a.pivot in (1, 2) and set(a.exemplars) == {0, 1, 2} and a.exemplars[-1] == 0
    st = b2.contrast_stats[0]
    assert st["pivots_changed"] >= 1 and st["distinct_new_pivot"] > st["distinct_old_pivot"]
    rows = [r for r in b2.log.rows if r["step"] == "contrast"]
    assert rows and all(r["options"][-1] == "None" for r in rows)
    assert all(len(r["options"]) == 3 for r in rows)          # the two other groups + None, never its own


def test_contrastive_split_end_to_end(fake):
    pages, topic_of = corpus(per_topic=20)
    cfg = config()
    cfg["contrastive"] = {"enabled": True, "candidates": 5, "power": 1.0}
    node, log = build_tree(fake, cfg, pages)
    stages = [s["stage"] for s in node["stats"]["contrast"]]
    assert stages == ["assign", "final"]
    assert purity(node, topic_of) > 0.9
    for cat in node["categories"]:
        assert cat["pivot"] == cat["exemplars"][0] and len(cat["exemplars"]) <= cfg["e"]
    assert sum(r["step"] == "contrast" for r in log.rows) > 0
