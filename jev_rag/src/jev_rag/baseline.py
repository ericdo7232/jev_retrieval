"""Embedding baseline (IMPLEMENTATION.md, build step 5): spherical k-means over the same pages' e5 embeddings
(decision_rag's page_embeddings.npy: e5-base-v2 on "Title. First sentence."), with k = the jev tree's number of
categories, written in the jev tree's format so routing can't tell them apart except by structure.

  exemplars    the e members closest to the centroid; the closest is the "pivot"
  label        the same label_text() as the jev tree (same label_format)
  memberships  every page joins its nearest centroid; to match the jev tree's overlap (memberships_per_page > 1),
               the extra memberships go to the (page, next-nearest centroid) pairs with the smallest cosine gap to the
               page's own centroid, at most m per page (a global budget, as k-means has no per-page probabilities)
"""
from __future__ import annotations

import time

import numpy as np

from .build import label_text


def kmeans(x, k, seed, niter=25, nredo=5, threads=8):
    import faiss
    faiss.omp_set_num_threads(threads)
    km = faiss.Kmeans(x.shape[1], k, niter=niter, nredo=nredo, spherical=True, seed=seed, verbose=False,
                      max_points_per_centroid=len(x), min_points_per_centroid=1)
    km.train(np.ascontiguousarray(x, dtype=np.float32))
    return km.centroids, (float(km.obj[-1]) if len(getattr(km, "obj", [])) else None)


def embedding_tree(x, page_ids, pages, k, cfg, seed=0, memberships_per_page=1.0, m=3, niter=25, nredo=5):
    """x: [len(page_ids), d] L2-normalized embeddings of page_ids (same order). Returns a node like split_node()."""
    t0 = time.time()
    page_ids = list(page_ids)
    centroids, objective = kmeans(x, k, seed, niter, nredo)
    sims = x @ centroids.T                                     # cosine (unit vectors, spherical centroids)
    order = np.argsort(-sims, axis=1, kind="stable")
    top = order[:, 0]
    n = len(page_ids)
    joined = [[int(top[i])] for i in range(n)]
    extra = int(round((memberships_per_page - 1.0) * n))
    if extra > 0:
        cands = [(float(sims[i, top[i]] - sims[i, order[i, j]]), i, int(order[i, j]))
                 for i in range(n) for j in range(1, min(m, k))]
        cands.sort()
        for _, i, c in cands:
            if extra == 0:
                break
            if len(joined[i]) < m:
                joined[i].append(c)
                extra -= 1
    members = [dict() for _ in range(k)]
    for i, cs in enumerate(joined):
        for c in cs:
            members[c][page_ids[i]] = float(sims[i, c])
    cats = []
    for c in range(k):
        own = [i for i in range(n) if top[i] == c]
        if not own:                                            # empty cluster: no category
            continue
        own.sort(key=lambda i: (-sims[i, c], page_ids[i]))
        ex = [page_ids[i] for i in own[:cfg["e"]]]
        cats.append({"id": c, "pivot": ex[0], "exemplars": ex, "label": label_text(pages, ex, cfg),
                     "members": {str(p): round(s, 6) for p, s in sorted(members[c].items())},
                     "size": len(members[c])})
    sizes = sorted(c["size"] for c in cats)
    return {"pages": n, "categories": cats, "flagged": [],
            "stats": {"kind": "embedding", "k": k, "categories": len(cats), "empty_clusters": k - len(cats),
                      "size_min": sizes[0], "size_median": sizes[len(sizes) // 2], "size_max": sizes[-1],
                      "memberships_per_page": sum(sizes) / n, "kmeans_objective": objective, "seed": seed,
                      "seconds": round(time.time() - t0, 1)}}
