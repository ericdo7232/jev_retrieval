# Jev Retrieval Extensions

Ideas beyond the current milestone, which compares jev-built hierarchies with k-means hierarchies under the same router ([jev_rag/PILOT_V3.md](jev_rag/PILOT_V3.md)). Each idea gives the motivation, what already exists in the code, what would be new, and how to test it.

| # | Idea | Difficulty | Builds on |
|---|---|---|---|
| 1 | Documents in several clusters, chosen by meaning | Easy to start | overlap rule, Option B subcategories |
| 2 | Multi-path routing: top k per level, backtracking | Medium | path scores, `child_top` |
| 3 | Test on retrieval tasks dense retrieval is bad at (LIMIT) | Medium | 1 and 2 |
| 4 | A graph of documents that Jev walks (stretch) | Hard | |

---

## 1. Documents in several clusters

**Idea.** A page often belongs under more than one topic. A page about Eric at Cornell belongs under "Eric" and under "Cornell". A word or name with several meanings belongs under each meaning. A tree that puts each page in one place loses every question that comes from the other side.

**Why it could favour Jev.** An embedding is one point. k-means puts a page in the cluster nearest that point, and the extra memberships we give it go to the next-nearest centroids, which are neighbours in the same region. Jev can judge membership per topic: "does this page belong in *Cornell*?" and "in *Eric*?" can both be yes even if the two topics are far apart in embedding space. This is the multi-meaning case embeddings handle worst.

**What exists.**
- Membership already allows up to 3 categories per page (the dropoff rule: δ = log 2, m = 3).
- But the k-means baseline is given exactly the same number of memberships on purpose, so that overlap is not an unearned advantage. So far overlap has been treated as a budget to equalise, never tested as a strength.

**What would be new.**
- **Per-topic yes/no membership** instead of one pick per page. Ask "does this page belong in category X?" for the page's top few categories, and keep every yes.
- **Facet-based membership.** With Option B (LLM-proposed subcategories, PILOT_V3.md), categories can be proposed along different facets (person, institution, place, era). A page joins one category per facet it has.
- **The fair test:** the same total memberships for both trees. Do Jev's extra memberships recover more questions than k-means' next-nearest-centroid ones? If yes, that's a structural advantage, not just more reading.

**How to test.**
1. On the existing trees, measure what extra memberships buy, at equal pages read, for both trees.
2. Find questions whose gold page has more than one clear topic (Wikipedia pages about a person at an institution, ambiguous titles). Compare recall on that subset.
3. Then try m = 5 with the per-topic yes/no rule.

---

## 2. Multi-path routing

**Idea.** An embedding router gives its single best guess at every level and never looks back. Jev can route one way, look at where it ended up, decide the documents there aren't good, and try another branch. Or, more simply, it can follow the top k branches at every level instead of one.

**What exists.**
- Routing already scores every leaf by the product of choice probabilities down its path, and reads leaves in that order. That's already a soft top-k: the second-best branch is read next.
- At each level, children are only asked for parents in a question's top 10 (`child_top`).
- No step ever checks whether the documents reached are actually relevant.

**What would be new.**
- **Beam routing with a budget.** Keep the best B nodes per level by path score, not all of them. Following the top k at every level grows as k^depth; a beam keeps the cost fixed, and B can be set by the page budget.
- **Backtracking with verification.** After reaching a leaf, Jev reads a few of its pages, or its label, and answers "does this hold the answer?". If not, the leaf's score drops and routing continues with the next-best branch. decision_rag's navigator already makes page-level decisions, so the verification step can reuse it.
- **Early stopping.** Stop when a leaf is judged to contain the answer. That saves pages at equal recall.

**How to test.** Recall at equal pages read, as now, on both trees, plus the number of Jev calls per question:
- current routing vs beam B = 3, 5, 10;
- then with verification.

The question to answer: does verification let Jev recover its child-level mistakes? Today the split tree loses 3–5 points at 10% of pages because of them.

---

## 3. Retrieval tasks dense retrieval is bad at

**Paper.** Weller, Boratko, Naim, Lee, "On the Theoretical Limitations of Embedding-Based Retrieval" ([arXiv:2508.21038](https://arxiv.org/abs/2508.21038), ICLR 2026).

- **Claim:** a single embedding vector can only return a limited number of distinct top-k sets of documents, bounded by its dimension. Past some corpus size, some combinations of relevant documents can't all be retrieved by any embedding of that size.
- **Dataset, LIMIT** ([github.com/google-deepmind/limit](https://github.com/google-deepmind/limit)):
  - The documents are synthetic people with attributes ("Jon likes Apples"), and queries ask "who likes X?", with 2 relevant documents each.
  - The full version has 50k documents and 1,000 queries. LIMIT-small has 46 documents, chosen so every pair of documents is the answer to some query.
- **Results (to check against the PDF before citing):**

  | | Recall@2 / @10 / @100 on LIMIT-small |
  |---|---|
  | BM25 | 97.8 / 100 / 100 |
  | multi-vector (ColBERT) | 83.5 / 97.6 / 99.1 |
  | best single-vector embedder | 54.3 / 90.0 / 97.7 |
  | Gemini Embedding | 33.7 / 72.4 / 87.9 |

  On the full set, recall@100 is 93.6 for BM25, 54.8 for ColBERT and 18.9 for the best single-vector model. Gemini 2.5 Pro reading all 46 documents at once solved every query. The authors point to cross-encoders, multi-vector models and more expressive similarity functions as ways out.

**Why it could favour Jev.** Jev never scores by one vector. Every decision reads the question and the options together, like a cross-encoder, which is what the paper says avoids the limit. And LIMIT is a multi-membership problem: each person likes many things, so each document must sit under many attributes. That is idea 1 in its purest form.

**What to do.**
1. Run the existing pipeline on LIMIT: build a jev tree and a k-means tree, route with Flash and e5, and measure recall. Small enough to run quickly (46 or 50k documents).
2. Look at the structure Jev builds. Do categories form by attribute ("likes fruit"), and does each person land under each of their attributes? If not, that shows what to change: per-topic membership (idea 1) or facet proposals (Option B).
3. If it works, this is a clean, publishable comparison: on a task where dense retrieval provably fails, a decision-model hierarchy succeeds.

Caveat: LIMIT is lexical (BM25 nearly solves it), so it tests whether Jev escapes the embedding limit, not semantic retrieval. A semantic version of the same setup (paraphrased attributes) would test both.

---

## 4. A graph of documents that Jev walks (stretch)

**Idea.** Instead of only a tree, connect documents in a graph: links between pages, nearest neighbours, or shared categories. Jev walks the edges: from the current page, which neighbour is closer to the answer? A tree forces one path from the top; a graph lets a question enter anywhere and move sideways, which also covers documents that belong to several topics.

**What would be needed.**
- **Edges.** The corpus stores only title and first sentence, so Wikipedia's hyperlinks would need to be fetched, or edges built from nearest neighbours or shared tree categories.
- **A starting point.** The tree's routing, or a cheap embedding shortlist.
- **A walk policy.** At each step Jev picks among the current page's neighbours or "stop". With verification (idea 2) it can tell when it has arrived.
- **A cost model.** Calls per question, against recall.

**Relation to the rest.** The tree with multiple memberships (idea 1) is already a graph in a limited sense. Ideas 1 and 2 are cheaper steps in this direction and should come first.
