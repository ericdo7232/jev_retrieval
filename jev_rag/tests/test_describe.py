"""CPU tests of the LM relabelling (PILOT_V2.md v2d, no loop) with a stub tokenizer and generator."""
import pytest

from jev_rag.config import load_config
from jev_rag.describe import describe_trees, typical_titles
from jev_rag.route import flash_scores
from decision_rag.config import load_config as drag_config
from decision_rag.deciders.base import Result, Usage


class StubTok:
    def apply_chat_template(self, msg, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return msg[0]["content"]


def tree():
    return {"categories": [
        {"id": 7, "pivot": 1, "exemplars": [1], "label": "Hey Jude. A song. Also: Help!",
         "members": {"1": 0.2, "2": 0.9, "3": 0.5}, "size": 3},
        {"id": 8, "pivot": 4, "exemplars": [4], "label": "Canberra. A city.", "members": {"4": 0.7}, "size": 1}],
        "stats": {"categories": 2}}


TITLES = {1: "Hey Jude", 2: "Let It Be", 3: "Yesterday", 4: "Canberra"}


def test_titles_most_typical_first_and_capped():
    assert typical_titles(tree(), TITLES, 300) == [["Let It Be", "Yesterday", "Hey Jude"], ["Canberra"]]
    assert typical_titles(tree(), TITLES, 2)[0] == ["Let It Be", "Yesterday"]


def test_describe_replaces_labels_only_and_shortens_long_outputs():
    cfg = drag_config()
    seen = []

    def generate(texts):
        seen.append(texts)
        if "Shorten" in texts[0]:
            return ["Short sentence about songs." for _ in texts]
        return [" ".join(["word"] * 40) if "Let It Be" in t else "Pages about Australian cities." for t in texts]

    out, rows = describe_trees({"jev": tree()}, TITLES, cfg, StubTok(), generate, log=lambda *_: None)
    t = out["jev"]
    assert [c["label"] for c in t["categories"]] == ["Short sentence about songs.", "Pages about Australian cities."]
    assert t["categories"][0]["members"] == tree()["categories"][0]["members"]      # structure unchanged
    assert t["categories"][0]["exemplar_label"].startswith("Hey Jude")
    assert t["stats"]["label_kind"] == "description" and rows["jev"][0]["shortened"]
    assert seen[0][0].index("Let It Be") < seen[0][0].index("Hey Jude")              # most typical first
    assert tree()["categories"][0]["label"].startswith("Hey Jude")                   # input not modified


class Capture:
    def __init__(self):
        self.headers = []

    def choices(self, requests):
        self.headers += [r.header for r in requests]
        return Result([[[1 / len(r.options)] * len(r.options) for _ in r.questions] for r in requests], Usage())


@pytest.mark.parametrize("kind,expect", [(None, "most representative pages"), ("description", "described in one")])
def test_routing_header_follows_the_label_kind(kind, expect):
    t = tree()
    if kind:
        t["stats"]["label_kind"] = kind
    d = Capture()
    flash_scores(d, t, [{"text": "who sang let it be", "page_idx": 2}], load_config()["build"], "choice",
                 log=lambda *_: None)
    assert expect in d.headers[0]


def test_tree_names_resolve_to_files():
    import importlib
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    route = importlib.import_module("route")                     # scripts/route.py
    assert route.tree_file("jev_qwen") == "tree_qwen.json"
    assert route.tree_file("embedding_qwen") == "embedding_tree_qwen.json"
    assert route.tree_file("embedding_hard") == "embedding_tree_hard.json"
    assert route.baseline_for("jev_qwen") == "embedding_qwen" and route.baseline_for("jev") == "embedding"
