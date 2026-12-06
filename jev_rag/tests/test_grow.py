"""CPU tests of PILOT_V2.md v2c (mini-batch growth) with the fake decider on the synthetic corpus."""
from jev_rag.build import Builder, build_tree
from test_build import config, corpus, fake, purity  # noqa: F401  (fake: fixture)

def grow_config(batch=20, **extra):
    c = config()
    c.update(represent_prompt="common", grow={"batch": batch, "reseed_min": 2}, **extra)
    return c


def test_grow_builds_topics_and_logs_every_batch(fake):
    pages, topic_of = corpus()
    root, log = build_tree(fake, grow_config(), pages)
    s = root["stats"]
    assert len(s["grow_batches"]) == 5                                  # 85 non-pivot pages in batches of 20
    assert purity(root, topic_of) >= 0.9
    assert {int(m) for c in root["categories"] for m in c["members"]} == set(pages)
    asked = sum(r["step"] == "grow" for r in log.rows)
    assert asked >= 100 - 15                     # every non-pivot page once, plus pages of reseeded clusters again
    assert purity(root, topic_of) == 1.0 and len(root["categories"]) == 5
    assert sum(r["step"] == "membership" for r in log.rows) == 100          # final pass


def test_grow_reseeds_a_pivot_nobody_joins(fake):
    pages, topic_of = corpus()
    music = [p for p in pages if topic_of[p] == "music"]
    space = [p for p in pages if topic_of[p] == "space"]
    chem = next(p for p in pages if topic_of[p] == "chemistry")
    b = Builder(fake, grow_config(batch=10), pages)
    clusters, stats = b.grow(sorted(music + space + [chem]), [music[0], space[0], chem])
    assert sum(s["reseeded"] for s in stats) >= 1                         # the chemistry pivot gets moved
    assert sum(len(c.members) for c in clusters) == len(music) + len(space) + 1
