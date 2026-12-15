"""Option A tree builder (IMPLEMENTATION.md): one node is split by

  seed        r random pages become pivots; or (seeding.method: plusplus, TODO J5e) a k-means++ analogue: a few
              random pivots, then in rounds a sample of pages picks among the current pivots or "None", and new
              pivots are drawn in proportion to P(None), the pages the current pivots do not cover
  assign      each page picks its most similar pivot (one multiple-choice question per page, shared context)
  represent   each cluster picks its most representative member: the top one is the pivot, the top e the label
  merge       rounds of: mutual top picks propose pairs (3a); a pair merges only if the model cannot separate their
              pages (3b, separability test); merged clusters are re-represented. Stops when a round merges nothing
              or min_clusters remain.
  clean up    clusters smaller than cleanup_min_size are dropped as categories
  membership  each page picks among the final categories; overlap rule (per-page dropoff) adds up to m - 1 more
  refine      (PILOT_V2.md; refine.rounds > 0) each category keeps the pages whose top choice it is, picks its
              pivot and exemplars again from them, and every page chooses again; repeated until fewer than
              refine.stop_moved of the pages change their top category, or refine.rounds rounds
  final clean up  categories that ended under cleanup_min_size after the last membership pass are dropped and every
              page chooses again among the rest (final_cleanup_passes passes at most)

split_node() is that procedure on one set of pages; build_tree() calls it on the root and, with depth > 1, again on
every category larger than max_leaf (the method is recursive by level). Every question the model answers is logged
with its full probability distribution, so thresholds (tau, delta, m, flat_flag) can be revisited offline.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import config  # noqa: F401  (puts decision_rag on sys.path)
from decision_rag.deciders import Candidate, SharedChoiceRequest

NONE = "None"


@dataclass
class Page:
    id: int
    title: str
    sentence: str = ""


@dataclass
class Cluster:
    id: int
    members: list[int]                                # page ids
    pivot: int | None = None
    exemplars: list[int] = field(default_factory=list)
    typical: dict[int, float] = field(default_factory=dict)   # represent's probability per shown member


@dataclass
class Log:
    """Every question asked: step, round, what it was about, the options and the model's probabilities."""
    rows: list[dict] = field(default_factory=list)
    tokens: int = 0
    seconds: float = 0.0
    questions: int = 0
    snapshots: list[dict] = field(default_factory=list)   # the root node after every refinement round (round 0 first)

    def add(self, step, about, options, p, **extra):
        self.rows.append({"step": step, "about": about, "options": options,
                          "p": [round(x, 6) for x in p], **extra})


def cut(text, max_words):
    words = text.split()
    return text if len(words) <= max_words else " ".join(words[:max_words]) + " …"


def page_text(page: Page, max_words):
    s = cut(page.sentence, max_words).strip()
    return f"{page.title}. {s}" if s else page.title


def label_text(pages, exemplars, cfg):
    """A category shown by its exemplars, best first (label_format; IMPLEMENTATION.md, 'How option A shows ...').
    Shared by the jev tree and the embedding baseline, so the two differ only in structure."""
    fmt, n = cfg["label_format"], cfg["sentence_max_words"]
    if fmt == "titles":
        return "; ".join(pages[x].title for x in exemplars)
    if fmt == "pivot_sentence":
        rest = "; ".join(pages[x].title for x in exemplars[1:])
        return page_text(pages[exemplars[0]], n) + (f" Also: {rest}" if rest else "")
    if fmt == "all_sentences":
        return " | ".join(page_text(pages[x], n) for x in exemplars)
    raise ValueError(f"unknown label_format {fmt!r}")


class Builder:
    def __init__(self, decider, cfg, pages: dict[int, Page], log: Log | None = None):
        self.d, self.c, self.pages = decider, cfg, pages
        self.q, self.h = cfg["questions"], cfg["headers"]
        self.log = log or Log()
        self.rng = random.Random(cfg["seed"])
        self._next_id = 0
        self.seed_stats = []
        self.contrast_stats = []
        self.topic_stats = None
        self.barred = set() # pages that may not be pivots or exemplars (a split category's own label pages,
                              # split_jev bar_parent), unless a cluster holds nothing else

    # ------------------------------------------------------------------ text

    def page_text(self, pid):
        return page_text(self.pages[pid], self.c["sentence_max_words"])

    def label_text(self, cl: Cluster):
        return label_text(self.pages, cl.exemplars or cl.members[:self.c["e"]], self.c)

    def new_cluster(self, members):
        self._next_id += 1
        return Cluster(self._next_id, sorted(members))

    def ask(self, requests, step, abouts, **extra):
        """Send SharedChoiceRequests in one call; log every question. abouts: per request, per question."""
        res = self.d.choices(requests)
        self.log.tokens += res.usage.tokens
        self.log.seconds += res.usage.seconds
        self.log.questions += res.usage.questions
        for r, rows, ab in zip(requests, res.p, abouts, strict=True):
            labels = [o.label for o in r.options]
            for p, a in zip(rows, ab, strict=True):
                self.log.add(step, a, labels, p, **extra)
        return res.p

    # ------------------------------------------------------------------ steps

    def seed(self, page_ids):
        s = self.c.get("seeding") or {}
        self.seed_stats = []                                  # per node
        if s.get("method", "random") == "random":
            ids = sorted(page_ids)
            free = [p for p in ids if p not in self.barred]
            ids = free if len(free) >= min(self.c["r"], len(ids)) else ids
            return self.rng.sample(ids, min(self.c["r"], len(ids)))
        if s["method"] != "plusplus":
            raise ValueError(f"unknown seeding.method {s['method']!r}")
        return self.seed_plusplus(sorted(page_ids), s)

    def seed_plusplus(self, ids, s):
        """k-means++ analogue (TODO J5e a). Start from s.start random pivots. Each round, a sample of the other pages
        picks among the current pivots plus "None" (the assign question with a None option); a page's weight is
        P(None) (weight: none) or 1 - P(top pivot) (weight: top), to the power s.power; s.per_round new pivots are
        drawn without replacement in proportion to it (Efraimidis-Spirakis keys). Repeats until r pivots. Per round
        it records how P(None) is spread, so a flat P(None) (no signal: seeding is then close to random) shows."""
        r = min(self.c["r"], len(ids))
        pivots = self.rng.sample(ids, min(s["start"], r))
        none_opt = Candidate(NONE, "No reference page is similar in topic.")
        rnd = 0
        while len(pivots) < r:
            rnd += 1
            chosen = set(pivots)
            rest = [p for p in ids if p not in chosen]
            sample = rest if len(rest) <= s["sample"] else sorted(self.rng.sample(rest, s["sample"]))
            opts = [Candidate(f"Pivot {i + 1}", self.page_text(pv)) for i, pv in enumerate(pivots)] + [none_opt]
            qs = [self.q["seed"].format(page=self.page_text(pid)) for pid in sample]
            (p,) = self.ask([SharedChoiceRequest(self.h["assign"], opts, qs)], "seed", [sample], round=rnd)
            p_none = [row[-1] for row in p]
            top = [max(row[:-1]) for row in p]
            raw = p_none if s.get("weight", "none") == "none" else [1 - t for t in top]
            w = [max(x, 0.0) ** s.get("power", 1) for x in raw]
            k = min(s["per_round"], r - len(pivots), len(sample))
            keys = sorted(((self.rng.random() ** (1 / w_i) if w_i > 0 else 0.0, pid) for w_i, pid in zip(w, sample)),
                          reverse=True)
            new = [pid for _, pid in keys[:k]]
            pivots += new
            picked = set(new)
            q = sorted(p_none)
            st = {"round": rnd, "pivots": len(pivots), "sampled": len(sample),
                  "p_none_mean": sum(q) / len(q), "p_none_median": q[len(q) // 2], "p_none_p90": q[int(0.9 * len(q))],
                  "none_top_share": sum(x >= t for x, t in zip(p_none, top)) / len(q),
                  "top_mean": sum(top) / len(top), "corr_none_vs_1_minus_top": corr(p_none, [1 - t for t in top]),
                  "p_none_mean_picked": sum(x for x, pid in zip(p_none, sample) if pid in picked) / max(len(new), 1)}
            self.seed_stats.append(st)
            print(f"  seed round {rnd}: {len(pivots)} pivots; P(None) mean {st['p_none_mean']:.3f}, median "
                  f"{st['p_none_median']:.3f}, p90 {st['p_none_p90']:.3f}, None on top {100 * st['none_top_share']:.1f}%"
                  f"; picked pages' P(None) {st['p_none_mean_picked']:.3f}; corr with 1 - top "
                  f"{st['corr_none_vs_1_minus_top']:.2f}", flush=True)
        return pivots

    def assign(self, page_ids, pivots):
        opts = [Candidate(f"Pivot {i + 1}", self.page_text(pv)) for i, pv in enumerate(pivots)]
        qs = [self.q["assign"].format(page=self.page_text(pid)) for pid in page_ids]
        (p,) = self.ask([SharedChoiceRequest(self.h["assign"], opts, qs)], "assign", [list(page_ids)])
        groups = {}
        for pid, row in zip(page_ids, p):
            groups.setdefault(max(range(len(row)), key=row.__getitem__), []).append(pid)
        return [self.new_cluster(groups[i]) for i in sorted(groups)]

    def topic_distributions(self, page_ids, topics):
        """Each page's distribution over LLM-proposed subcategories ("Name: description") plus "None" (last)."""
        opts = [Candidate(f"Subcategory {i + 1}", t) for i, t in enumerate(topics)]
        opts.append(Candidate(NONE, "None of these subcategories fits this page."))
        qs = [self.q["assign_topic"].format(page=self.page_text(pid)) for pid in page_ids]
        (p,) = self.ask([SharedChoiceRequest(self.h["assign_topic"], opts, qs)], "assign_topic", [list(page_ids)])
        return p

    def assign_topics(self, page_ids, topics):
        """Option B (src/jev_rag/propose.py): each page picks among LLM-proposed subcategories ("Name: description")
        or "None". Pages whose top choice is None join no group here; the final membership places them."""
        p = self.topic_distributions(page_ids, topics)
        groups, none = {}, 0
        for pid, row in zip(page_ids, p):
            j = max(range(len(row)), key=row.__getitem__)
            if j == len(topics):
                none += 1
                continue
            groups.setdefault(j, []).append(pid)
        self.topic_stats = {"topics": list(topics), "none_share": none / max(1, len(page_ids)),
                            "topic_sizes": [len(groups.get(j, [])) for j in range(len(topics))]}
        print(f"  assign to {len(topics)} proposed subcategories: {len(groups)} used, None for "
              f"{100 * self.topic_stats['none_share']:.0f}% of pages, sizes {sorted(map(len, groups.values()))}",
              flush=True)
        return [self.new_cluster(groups[j]) for j in sorted(groups)]

    def grow(self, page_ids, pivots):
        """PILOT_V2.md v2c: mini-batch growth. Every pivot starts a one-page cluster; the other pages, in random order
        and in batches, pick among the current labels (the membership question) and join their top choice. After each
        batch, clusters still below reseed_min pages (from the second batch on) are replaced by the worst-fitting page
        of the largest cluster, and every cluster re-picks its pivot and exemplars from all it holds so far."""
        g = self.c["grow"]
        clusters = [self.new_cluster([pv]) for pv in pivots]
        for cl in clusters:
            cl.pivot, cl.exemplars = cl.members[0], list(cl.members)
        is_pivot = set(pivots)
        rest = [p for p in page_ids if p not in is_pivot]
        self.rng.shuffle(rest)
        fit = {pv: 1.0 for pv in pivots}             # each page's top probability when it joined
        stats, pending = [], []                      # pending: pages of reseeded clusters, placed in the next batch
        starts = list(range(0, len(rest), g["batch"]))
        for n, s in enumerate(starts, 1):
            batch = pending + rest[s:s + g["batch"]]
            pending = []
            opts = [Candidate(f"Category {i + 1}", self.label_text(c)) for i, c in enumerate(clusters)]
            qs = [self.q["membership"].format(page=self.page_text(pid)) for pid in batch]
            (p,) = self.ask([SharedChoiceRequest(self.h["membership"], opts, qs)], "grow", [batch], batch=n)
            for pid, row in zip(batch, p):
                j = max(range(len(row)), key=lambda i: (row[i], -i))
                clusters[j].members.append(pid)
                fit[pid] = row[j]
            reseeded = 0
            if 2 <= n < len(starts):                 # not after the last batch: its pages must stay placed
                for cl in [c for c in clusters if len(c.members) < g["reseed_min"]]:
                    big = max(clusters, key=lambda c: len(c.members))
                    if len(big.members) <= 2 * g["reseed_min"]:
                        break
                    worst = min(big.members, key=lambda m: (fit[m], m))
                    big.members.remove(worst)
                    pending += cl.members             # the tiny cluster's pages choose again in the next batch
                    cl.members = [worst]
                    fit[worst] = 1.0
                    reseeded += 1
            for cl in clusters:
                cl.members.sort()
            self.represent(clusters, batch=n)
            sizes = sorted((len(c.members) for c in clusters), reverse=True)
            stats.append({"batch": n, "pages": sum(sizes), "reseeded": reseeded, "size_max": sizes[0],
                          "size_median": sizes[len(sizes) // 2], "size_min": sizes[-1],
                          "top10_share": round(sum(sizes[:10]) / sum(sizes), 4)})
            print(f"  grow batch {n}: {sum(sizes)} pages placed, reseeded {reseeded}, sizes "
                  f"{sizes[-1]}/{sizes[len(sizes) // 2]}/{sizes[0]}, 10 largest hold "
                  f"{100 * stats[-1]['top10_share']:.1f}%", flush=True)
        return clusters, stats

    def represent(self, clusters, **extra):
        """Pivot and exemplars per cluster from one multiple-choice question over its members (sampled)."""
        asks, todo = [], []
        for cl in clusters:
            if len(cl.members) <= 1:
                cl.pivot, cl.exemplars = cl.members[0], list(cl.members)
                continue
            pool = [m for m in cl.members if m not in self.barred] or cl.members
            if len(pool) == 1:
                cl.pivot, cl.exemplars = pool[0], list(pool)
                continue
            shown = pool if len(pool) <= self.c["represent_sample"] else \
                sorted(self.rng.sample(pool, self.c["represent_sample"]))
            opts = [Candidate(f"Page {i + 1}", self.page_text(m)) for i, m in enumerate(shown)]
            question = self.q[f"represent_{self.c.get('represent_prompt', 'general')}"]
            asks.append(SharedChoiceRequest(self.h["represent"], opts, [question]))
            todo.append((cl, shown))
        if not asks:
            return
        res = self.ask(asks, "represent", [[cl.id] for cl, _ in todo], **extra)
        for (cl, shown), rows in zip(todo, res):
            order = sorted(range(len(shown)), key=lambda i: (-rows[0][i], i))
            cl.exemplars = [shown[i] for i in order[:self.c["e"]]]
            cl.pivot = cl.exemplars[0]
            cl.typical = {shown[i]: rows[0][i] for i in range(len(shown))}

    def contrast(self, clusters, stage, **extra):
        """Contrastive labels (PILOT_V3.md, "Contrastive labels"; config contrastive). Re-pick each cluster's pivot
        and exemplars among its `candidates` most typical members (represent's probabilities) by
        typical x distinct^power, where distinct = P(None) when the candidate picks among the OTHER clusters' labels
        or "None": a page that fits other groups too (a broad page, the magnet that absorbs a split's pages) scores
        low; a page clearly of this group and no other scores high. Its own cluster's label is left out of the
        options because that label is made of its exemplars (a candidate would match itself). Off by default."""
        s = self.c.get("contrastive") or {}
        if not s.get("enabled") or len(clusters) < 2:
            return
        k, power = s.get("candidates", 10), s.get("power", 1.0)
        labels = [self.label_text(cl) for cl in clusters]           # every label as it stands, before any change
        none_opt = Candidate(NONE, "This page belongs to none of these groups.")
        asks, todo = [], []
        for i, cl in enumerate(clusters):
            typ = cl.typical or {m: 1.0 for m in cl.exemplars}
            cands = sorted((m for m in typ if m not in self.barred), key=lambda m: (-typ[m], m))[:k]
            if len(cands) < 2:
                continue
            opts = [Candidate(f"Group {j + 1}", labels[j]) for j in range(len(clusters)) if j != i] + [none_opt]
            asks.append(SharedChoiceRequest(self.h["candidates"], opts,
                                            [self.q["contrast"].format(page=self.page_text(m)) for m in cands]))
            todo.append((cl, cands, typ))
        if not asks:
            return
        res = self.ask(asks, "contrast", [[(m, cl.id) for m in cands] for cl, cands, _ in todo], stage=stage, **extra)
        changed, chosen_none, old_none = 0, [], []
        for (cl, cands, typ), rows in zip(todo, res):
            distinct = {m: row[-1] for m, row in zip(cands, rows)}
            score = {m: typ[m] * max(distinct[m], 1e-9) ** power for m in cands}
            order = sorted(cands, key=lambda m: (-score[m], m))
            new = order[:self.c["e"]]
            new += [x for x in cl.exemplars if x not in new][:self.c["e"] - len(new)]
            if cl.pivot in distinct:
                old_none.append(distinct[cl.pivot])
            chosen_none.append(distinct[new[0]])
            changed += new[0] != cl.pivot
            cl.exemplars, cl.pivot = new, new[0]
        st = {"stage": stage, "clusters": len(todo), "pivots_changed": changed,
              "distinct_old_pivot": round(sum(old_none) / max(1, len(old_none)), 4),
              "distinct_new_pivot": round(sum(chosen_none) / max(1, len(chosen_none)), 4)}
        self.contrast_stats.append(st)
        print(f"  contrast ({stage}): {changed} of {len(todo)} pivots changed; P(None among the others) of the pivot "
              f"{st['distinct_old_pivot']:.3f} -> {st['distinct_new_pivot']:.3f}", flush=True)

    def candidates(self, clusters, rnd):
        """3a: each cluster's most similar other cluster; mutual top picks (excluding itself and None)."""
        labels = [f"Group {i + 1}" for i in range(len(clusters))]
        opts = [Candidate(lab, self.label_text(cl)) for lab, cl in zip(labels, clusters)]
        opts.append(Candidate(NONE, "No other group is similar."))
        qs = [self.q["candidates"].format(label=lab) for lab in labels]
        (p,) = self.ask([SharedChoiceRequest(self.h["candidates"], opts, qs)], "candidates",
                        [[cl.id for cl in clusters]], round=rnd)
        top = []
        for i, row in enumerate(p):
            row = [0.0 if j == i else x for j, x in enumerate(row)]  # a cluster's pick of itself is dropped
            top.append(max(range(len(row)), key=lambda j: (row[j], -j)))
        n = len(clusters)
        return [(i, j) for i in range(n) for j in range(i + 1, n) if top[i] == j and top[j] == i]

    def separability(self, pairs, rnd):
        """3b: per pair, sampled pages of each cluster pick between the two groups; the share picking their own."""
        k = self.c["merge"]["n_sep"]
        asks, meta = [], []
        for a, b in pairs:
            first, second = (a, b) if self.rng.random() < 0.5 else (b, a)  # random display order
            opts = [Candidate("Group X", self.label_text(first)), Candidate("Group Y", self.label_text(second))]
            sample = [(m, a) for m in self.rng.sample(a.members, min(k, len(a.members)))] + \
                     [(m, b) for m in self.rng.sample(b.members, min(k, len(b.members)))]
            qs = [self.q["separate"].format(page=self.page_text(m)) for m, _ in sample]
            asks.append(SharedChoiceRequest(self.h["separate"], opts, qs))
            meta.append((first, sample))
        res = self.ask(asks, "separate", [[(m, own.id) for m, own in s] for _, s in meta], round=rnd)
        shares = []
        for (first, sample), rows in zip(meta, res):
            p_own = [row[0] if cl is first else row[1] for (_, cl), row in zip(sample, rows)]
            hard = sum(p > 0.5 or (p == 0.5 and cl is first) for p, (_, cl) in zip(p_own, sample)) / len(p_own)
            soft = sum(p_own) / len(p_own)
            shares.append(soft if self.c["merge"]["statistic"] == "soft" else hard)
        return shares

    def member_similarity(self, pairs, rnd):
        """3b, member version: a sampled page of A (or B) picks the most similar page among k random other members
        of A and k of B (shuffled). Clusters were formed against pivots, never member against member, so this does
        not repeat the assign question. The probability mass on its own cluster's members: ~0.5 if A and B are one
        topic split in two, ~1 if they are different topics."""
        k = self.c["merge"]["n_sep"]
        n_opt = self.c["merge"]["member_options"]
        asks, owners = [], []
        for a, b in pairs:
            for own, other in ((a, b), (b, a)):
                if len(own.members) < 2:
                    continue
                for m in self.rng.sample(own.members, min(k, len(own.members))):
                    mine = self.rng.sample([x for x in own.members if x != m], min(n_opt, len(own.members) - 1))
                    theirs = self.rng.sample(other.members, min(n_opt, len(other.members)))
                    shown = [(x, True) for x in mine] + [(x, False) for x in theirs]
                    self.rng.shuffle(shown)
                    opts = [Candidate(f"Page {i + 1}", self.page_text(x)) for i, (x, _) in enumerate(shown)]
                    asks.append(SharedChoiceRequest(self.h["member"], opts,
                                                    [self.q["member"].format(page=self.page_text(m))]))
                    owners.append((a.id, b.id, m, [is_own for _, is_own in shown]))
        res = self.ask(asks, "member", [[(m, a_id, b_id)] for a_id, b_id, m, _ in owners], round=rnd)
        per_pair = {}
        for (a_id, b_id, _, own_mask), rows in zip(owners, res):
            per_pair.setdefault((a_id, b_id), []).append(sum(p for p, o in zip(rows[0], own_mask) if o))
        return [sum(v) / len(v) if (v := per_pair.get((a.id, b.id))) else 1.0 for a, b in pairs]

    def merge(self, clusters):
        m = self.c["merge"]
        kept = set()  # pairs that passed the test, by cluster id (ids change when a cluster changes)
        rounds = []
        for rnd in range(1, m["max_rounds"] + 1):
            if len(clusters) <= m["min_clusters"]:
                break
            pairs = [(clusters[i], clusters[j]) for i, j in self.candidates(clusters, rnd)]
            pairs = [(a, b) for a, b in pairs if frozenset((a.id, b.id)) not in kept]
            if m["test"] == "separability" and pairs:
                shares = self.separability(pairs, rnd)
            elif m["test"] == "members" and pairs:
                shares = self.member_similarity(pairs, rnd)
            elif m["test"] == "none":
                shares = [0.0] * len(pairs)
            elif pairs:
                raise ValueError(f"unknown merge test {m['test']!r}")
            else:
                shares = []
            failing = sorted((s, i) for i, s in enumerate(shares) if s < m["tau"])  # least separable first
            kept |= {frozenset((a.id, b.id)) for (a, b), s in zip(pairs, shares) if s >= m["tau"]}
            budget = len(clusters) - m["min_clusters"]  # merging never goes below the floor
            merging = [pairs[i] for _, i in failing[:max(0, budget)]]
            rounds.append({"round": rnd, "clusters": len(clusters), "candidates": len(pairs),
                           "merged": len(merging), "own_shares": [round(s, 3) for s in shares]})
            if not merging:
                break
            gone = {c.id for pair in merging for c in pair}
            merged = [self.new_cluster(a.members + b.members) for a, b in merging]
            self.represent(merged)
            clusters = [c for c in clusters if c.id not in gone] + merged
        return clusters, rounds

    def cleanup(self, clusters):
        big = [c for c in clusters if len(c.members) >= self.c["cleanup_min_size"]]
        return big or [max(clusters, key=lambda c: len(c.members))]

    def membership(self, page_ids, categories, **extra):
        """Each page's distribution over the categories, then the overlap rule. Also returns each page's top choice
        (index into categories), which the refinement loop uses."""
        if len(categories) > self.c.get("max_options", 255):
            raise ValueError(f"{len(categories)} categories: over max_options (check_limits should prevent this)")
        opts = [Candidate(f"Category {i + 1}", self.label_text(c)) for i, c in enumerate(categories)]
        qs = [self.q["membership"].format(page=self.page_text(pid)) for pid in page_ids]
        (p,) = self.ask([SharedChoiceRequest(self.h["membership"], opts, qs)], "membership", [list(page_ids)],
                        **extra)
        o = self.c["overlap"]
        members = [dict() for _ in categories]
        flagged, objective, top = [], 0.0, {}
        for pid, row in zip(page_ids, p):
            order = sorted(range(len(row)), key=lambda j: (-row[j], j))
            top[pid] = order[0]
            join = [order[0]]
            if row[order[0]] < self.c["flat_flag"]:
                flagged.append(pid)
            elif o["rule"] == "dropoff":
                for j in order[1:o["m"]]:
                    if row[j] > 0 and math.log(row[order[0]]) - math.log(row[j]) <= o["delta"]:
                        join.append(j)
                    else:
                        break
            elif o["rule"] != "none":
                raise ValueError(f"unknown overlap rule {o['rule']!r}")
            for j in join:
                members[j][pid] = row[j]
                objective += -math.log(max(row[j], 1e-12))
        return members, flagged, objective, top

    def refine(self, page_ids, categories, snapshots=None):
        """PILOT_V2.md: membership -> represent, repeated. Round 0 is version 1's single membership pass. After each
        pass, every category takes as members the pages whose top choice it is (categories nobody picks first are
        dropped), picks its pivot and exemplars again from them, and all pages choose again among the new labels.
        Stops when fewer than stop_moved of the pages change their top category, or after `rounds` rounds.
        Returns the last pass (categories, members, flagged, objective) and per-round stats; with snapshots (a list),
        appends every round's node."""
        r = self.c.get("refine", {}) or {}
        rounds, stop = r.get("rounds", 0), r.get("stop_moved", 0.0)
        members, flagged, objective, top = self.membership(page_ids, categories, round=0)
        log = [self.round_stats(0, categories, members, None, 0, 0)]
        if snapshots is not None:
            snapshots.append(self.node(page_ids, categories, members, flagged, objective))
        for rnd in range(1, rounds + 1):
            owner = {pid: categories[j].id for pid, j in top.items()}
            firsts = {}
            for pid, j in top.items():
                firsts.setdefault(j, []).append(pid)
            kept = [c for j, c in enumerate(categories) if j in firsts]
            dropped = len(categories) - len(kept)
            old_pivots = {c.id: c.pivot for c in kept}
            for j, c in enumerate(categories):
                if j in firsts:
                    c.members = sorted(firsts[j])
            categories = kept
            self.represent(categories, round=rnd)
            changed = sum(c.pivot != old_pivots[c.id] for c in categories)
            members, flagged, objective, top = self.membership(page_ids, categories, round=rnd)
            moved = sum(categories[j].id != owner[pid] for pid, j in top.items()) / len(page_ids)
            log.append(self.round_stats(rnd, categories, members, moved, dropped, changed))
            if snapshots is not None:
                snapshots.append(self.node(page_ids, categories, members, flagged, objective))
            if moved < stop:
                break
        return categories, members, flagged, objective, log

    @staticmethod
    def round_stats(rnd, categories, members, moved, dropped, pivots_changed):
        sizes = sorted((len(m) for m in members), reverse=True)
        s = {"round": rnd, "categories": len(categories), "moved": None if moved is None else round(moved, 4),
             "dropped_empty": dropped, "pivots_changed": pivots_changed, "size_max": sizes[0],
             "size_median": sizes[len(sizes) // 2], "size_min": sizes[-1],
             "top10_share": round(sum(sizes[:10]) / max(1, sum(sizes)), 4)}
        print(f"  refine round {rnd}: {s['categories']} categories, moved {s['moved']}, dropped {dropped}, "
              f"pivots changed {pivots_changed}, sizes {s['size_min']}/{s['size_median']}/{s['size_max']}, "
              f"10 largest hold {100 * s['top10_share']:.1f}% of memberships", flush=True)
        return s

    def node(self, page_ids, categories, members, flagged, objective, **stats):
        """A node in tree.json format."""
        out = []
        for c, mem in zip(categories, members):
            out.append({"id": c.id, "pivot": c.pivot, "exemplars": c.exemplars, "label": self.label_text(c),
                        "members": {str(k): round(v, 6) for k, v in sorted(mem.items())}, "size": len(mem)})
        sizes = sorted(len(m) for m in members)
        return {"pages": len(page_ids), "categories": out, "flagged": flagged,
                "stats": {**stats, "categories": len(out),
                          "size_min": sizes[0], "size_median": sizes[len(sizes) // 2], "size_max": sizes[-1],
                          "memberships_per_page": sum(sizes) / len(page_ids), "flagged": len(flagged),
                          "empty_categories": sum(s == 0 for s in sizes), "objective": objective}}

    # ------------------------------------------------------------------ one node

    def split_node(self, page_ids, snapshots=None, topics=None):
        """Option A on one set of pages: returns the node's categories (pivot, exemplars, members with p).
        snapshots: a list to collect the node after every refinement round (round 0 = version 1).
        topics: option B (propose.py): the first grouping comes from LLM-proposed subcategories instead of random
        pivots; everything after is the same."""
        page_ids = sorted(page_ids)
        grow_stats = []
        self.topic_stats = None
        if topics:
            clusters = self.assign_topics(page_ids, topics)
            if not clusters:                              # every page said None: fall back to random pivots
                clusters = self.assign(page_ids, self.seed(page_ids))
            self.represent(clusters)
        elif (self.c.get("grow") or {}).get("batch", 0) > 0:
            clusters, grow_stats = self.grow(page_ids, self.seed(page_ids))
            clusters = [c for c in clusters if c.members]
        else:
            clusters = self.assign(page_ids, self.seed(page_ids))
            self.represent(clusters)
        self.contrast_stats = []                          # per node
        self.contrast(clusters, "assign")                 # merging compares contrastive labels (when enabled)
        after_assign = len(clusters)
        clusters, rounds = self.merge(clusters)
        after_merge = len(clusters)
        categories = self.cleanup(clusters)
        after_cleanup = len(categories)
        self.contrast(categories, "final")                # pages choose among contrastive labels (when enabled)
        categories, members, flagged, objective, refine = self.refine(page_ids, categories, snapshots)
        categories, members, flagged, objective, final = self.final_cleanup(page_ids, categories, members, flagged,
                                                                            objective)
        return self.node(page_ids, categories, members, flagged, objective,
                         clusters_after_assign=after_assign, clusters_after_merge=after_merge,
                         dropped_small=after_merge - after_cleanup, merge_rounds=rounds, refine_rounds=refine,
                         final_cleanup=final, **({"grow_batches": grow_stats} if grow_stats else {}),
                         **({"seeding": self.seed_stats} if self.seed_stats else {}),
                         **({"contrast": self.contrast_stats} if self.contrast_stats else {}),
                         **({"proposed": self.topic_stats} if self.topic_stats else {}))

    def split_topics_final(self, page_ids, topics, exemplar_pick=None, other=False, parent_qwen=None):
        """Option B with two label channels (PILOT_V3.md, "Qwen labels, two channels"): the LLM's subcategories are
        the children and the first step is final. Each page picks among the subcategories or "None" (one call per
        page, as assign_topics); None is dropped and the rest renormalized, so every page goes to its best
        subcategory; then the overlap rule (dropoff, flat_flag) over that distribution. Subcategories that are the
        top choice of fewer than cleanup_min_size pages are dropped and their pages placed among the rest (repeated).
        No represent / merge / re-choice. Each child keeps the subcategory text as "qwen_label" (what the proposer
        reads at the next level) and is labelled for routing by exemplar pages, picked by Flash's represent step
        over the child's own pages (as every jev label); exemplar_pick(own pages) -> pages overrides it (tests).
        Returns the node, or None when the split failed the guard (cfg.topic_guard: None share
        over none_max, fewer than 2 children, or the largest child holding over largest_max of the pages); the
        reason is in self.topic_stats.

        other (PILOT_V3.md, "Other"): "None" is not dropped but is one more child, "Other": the distribution keeps
        its None slot, so a page whose top choice is None goes to Other (and overlap runs over all slots). Other is
        labelled for routing by its own exemplar pages like any child; its qwen_label says it holds the parent's
        pages that fit none of the subcategories, so the next level proposes for them alone. The none_max guard
        does not apply (Other counts toward the largest-child guard)."""
        page_ids = sorted(page_ids)
        p = self.topic_distributions(page_ids, topics)
        n_p, g = len(topics), self.c.get("topic_guard") or {}
        none = sum(max(range(n_p + 1), key=row.__getitem__) == n_p for row in p) / max(1, len(page_ids))
        if other:
            names = "; ".join(t.split(":")[0].strip() for t in topics)
            topics = list(topics) + [f"{parent_qwen.rstrip('. ') + ', ' if parent_qwen else 'Pages '}that fit "
                                     f"none of these subcategories: {names}"]
        n_t = len(topics)
        dist = {}
        for pid, row in zip(page_ids, p):
            tot = sum(row[:n_t])
            dist[pid] = [x / tot for x in row[:n_t]] if tot > 0 else [1.0 / n_t] * n_t
        keep = list(range(n_t))
        while True:
            count = [0] * len(keep)
            for q in dist.values():
                sub = [q[t] for t in keep]
                count[max(range(len(keep)), key=lambda j: (sub[j], -j))] += 1
            small = {j for j, c in enumerate(count) if c < self.c["cleanup_min_size"]}
            if not small or len(keep) - len(small) < 1:
                break
            keep = [t for j, t in enumerate(keep) if j not in small]
        o = self.c["overlap"]
        members, own, flagged, objective = {t: {} for t in keep}, {t: [] for t in keep}, [], 0.0
        for pid in page_ids:
            sub = [dist[pid][t] for t in keep]
            tot = sum(sub)
            sub = [x / tot for x in sub] if tot > 0 else [1.0 / len(keep)] * len(keep)
            order = sorted(range(len(keep)), key=lambda j: (-sub[j], j))
            join = [order[0]]
            if sub[order[0]] < self.c["flat_flag"]:
                flagged.append(pid)
            elif o["rule"] == "dropoff":
                for j in order[1:o["m"]]:
                    if sub[j] > 0 and math.log(sub[order[0]]) - math.log(sub[j]) <= o["delta"]:
                        join.append(j)
                    else:
                        break
            own[keep[order[0]]].append(pid)
            for j in join:
                members[keep[j]][pid] = sub[j]
                objective += -math.log(max(sub[j], 1e-12))
        kept = [t for t in keep if own[t]]
        largest = max((len(own[t]) for t in kept), default=0) / max(1, len(page_ids))
        reason = None
        if not other and none > g.get("none_max", 1.0):
            reason = f"None for {100 * none:.0f}% of pages (over {100 * g['none_max']:.0f}%)"
        elif len(kept) < 2:
            reason = f"{len(kept)} subcategory kept"
        elif largest > g.get("largest_max", 1.0):
            reason = f"largest child holds {100 * largest:.0f}% of the pages (over {100 * g['largest_max']:.0f}%)"
        self.topic_stats = {"topics": list(topics[:n_p]), "none_share": none, "kept": [topics[t] for t in kept],
                            "other": (len(own.get(n_p, [])) / max(1, len(page_ids))) if other else None,
                            "topic_sizes": [len(own.get(t, [])) for t in range(n_t)], "largest_share": largest,
                            "failed": reason}
        print(f"  {n_p} proposed subcategories: None for {100 * none:.0f}% of pages, {len(kept)} kept"
              f"{' (incl. Other: ' + str(len(own.get(n_p, []))) + ' pages)' if other and own.get(n_p) else ''}, "
              f"largest {100 * largest:.0f}%{'; FAILED: ' + reason if reason else ''}", flush=True)
        if reason:
            return None
        if exemplar_pick:
            picked = {t: list(exemplar_pick(own[t])) for t in kept}
        else:   # the jev way: Flash's represent step over each child's own pages
            cls = [Cluster(id=t + 1, members=sorted(own[t])) for t in kept]
            self.represent(cls)
            picked = {t: cl.exemplars for t, cl in zip(kept, cls)}
        cats = []
        for t in kept:
            ex = picked[t]
            m = members[t]
            cats.append({"id": t + 1, "pivot": ex[0], "exemplars": ex, "label": label_text(self.pages, ex, self.c),
                         "qwen_label": topics[t], **({"other": True} if other and t == n_p else {}), "members": {str(k): round(v, 6) for k, v in sorted(m.items())},
                         "size": len(m)})
        sizes = sorted(c["size"] for c in cats)
        return {"pages": len(page_ids), "categories": cats, "flagged": flagged,
                "stats": {"mode": "topics_final" + ("_other" if other else ""), "categories": len(cats), "size_min": sizes[0],
                          "size_median": sizes[len(sizes) // 2], "size_max": sizes[-1],
                          "memberships_per_page": sum(sizes) / len(page_ids), "flagged": len(flagged),
                          "objective": objective, "proposed": self.topic_stats}}

    def final_cleanup(self, page_ids, categories, members, flagged, objective):
        """Cleanup measured on the final sizes. cleanup() runs before the final membership pass, where every page
        chooses again among all labels, so a category can end below cleanup_min_size. Drop those and let every page
        choose again among the rest; repeat (at most final_cleanup_passes times, one membership pass each) until none
        are below. Pages are never assigned against their choice: dropped categories' pages pick again."""
        floor, passes = self.c["cleanup_min_size"], self.c.get("final_cleanup_passes", 0)
        stats = []
        for n in range(1, passes + 1):
            small = {j for j, m in enumerate(members) if len(m) < floor}
            if not small or len(small) == len(categories):
                break
            categories = [c for j, c in enumerate(categories) if j not in small]
            members, flagged, objective, _ = self.membership(page_ids, categories, final_cleanup=n)
            left = sum(len(m) < floor for m in members)
            stats.append({"pass": n, "dropped": len(small), "categories": len(categories), "below_after": left})
            print(f"  final cleanup pass {n}: dropped {len(small)} categories under {floor} pages, "
                  f"{len(categories)} left, {left} still under", flush=True)
        return categories, members, flagged, objective, stats


def corr(a, b):
    """Pearson correlation (0 when either side is constant)."""
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def check_limits(cfg):
    """No multiple-choice question of the build may have more than max_options options (Flash: 255), so no node can
    have more children than that. A node's children only come from its r pivots (merge and cleanup only reduce them),
    and pages a node cannot hold go down a level (depth, max_leaf), never into a wider node. Checked before any call."""
    cap, m = cfg.get("max_options", 255), cfg["merge"]
    widest = {"r + 1 (merge candidates: every cluster plus None)": cfg["r"] + 1,
              "represent_sample": cfg["represent_sample"],
              "2 x merge.member_options (members test)": 2 * m.get("member_options", 4)}
    over = {k: v for k, v in widest.items() if v > cap}
    if over:
        raise ValueError(f"over max_options = {cap}: {over}. A node may not have more than {cap} children: "
                         f"lower r and use depth > 1 (categories larger than max_leaf are split a level down).")


def build_tree(decider, cfg, pages: dict[int, Page], page_ids=None, log: Log | None = None):
    """The root split, and with depth > 1 the same split again on every category larger than max_leaf."""
    check_limits(cfg)
    b = Builder(decider, cfg, pages, log)
    snapshots = b.log.snapshots

    def node(ids, level):
        n = b.split_node(ids, snapshots if level == 1 else None)
        n["level"] = level
        if level < cfg["depth"]:
            for c in n["categories"]:
                if c["size"] > cfg["max_leaf"]:
                    c["children"] = node([int(k) for k in c["members"]], level + 1)
        return n

    root = node(sorted(page_ids if page_ids is not None else pages), 1)
    return root, b.log
