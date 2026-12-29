"""Nearest-neighbour search over the bundle's vectors, exact and approximate.

Both indexes score by inner product. The vectors are unit length (the bundle
loader checked), so inner product is cosine similarity.

`ExactIndex` compares the query with every ad. It is the ground truth that the
approximate index's recall is measured against, and the fallback when the
approximate index is suspected of being wrong.

`HNSWIndex` is hnswlib's HNSW graph. Its knobs trade different things:
  * m               links per node: more means better recall and more memory
  * ef_construction beam width while building: better graph, slower build
  * ef_search       beam width per query: better recall, slower query
m and ef_construction are baked into the graph. ef_search is a setting on the
index, fixed at startup: hnswlib has no per-query ef, and changing it while
queries run would race with them.

Why hnswlib rather than faiss: the faiss and torch wheels each bundle their own
OpenMP runtime, and with both in one process the first parallel region crashes
(macOS, faiss-cpu 1.16 + torch 2.14). hnswlib uses plain threads, no OpenMP.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import hnswlib
import numpy as np


# Batches one index is expected to search at the same time; sizes its thread pool.
CONCURRENT_BATCHES = 4


class Index(Protocol):
    kind: str

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, rows), each (len(queries), min(k, count)), best first."""


@dataclass(frozen=True)
class HNSWConfig:
    m: int = 16
    ef_construction: int = 200
    # Ranking asks for 100 candidates, and hnswlib never uses a beam narrower
    # than k, so anything up to 100 performs the same there. On real queries 200
    # takes recall@100 from 0.94 to 0.98 for about 0.5ms (bench_retrieval.py).
    ef_search: int = 200
    seed: int = 42

    def __post_init__(self) -> None:
        if self.m < 2 or self.ef_construction < 1 or self.ef_search < 1:
            raise ValueError(f"invalid HNSW config {self}")


def _as_queries(queries: np.ndarray, dim: int) -> np.ndarray:
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    if queries.ndim != 2 or queries.shape[1] != dim:
        raise ValueError(f"queries have shape {queries.shape}, want (n, {dim})")
    return queries


class ExactIndex:
    kind = "exact"

    def __init__(self, vectors: np.ndarray) -> None:
        self._vectors = vectors
        self.count, self.dim = vectors.shape

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.count)
        scores = _as_queries(queries, self.dim) @ self._vectors.T
        # argpartition finds the top k in O(N); only those k get sorted.
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top_scores = np.take_along_axis(scores, top, axis=1)
        order = np.argsort(-top_scores, axis=1, kind="stable")
        return np.take_along_axis(top_scores, order, axis=1), np.take_along_axis(top, order, axis=1)


class HNSWIndex:
    kind = "hnsw"

    def __init__(
        self, vectors: np.ndarray, config: HNSWConfig = HNSWConfig(), search_threads: int = 1
    ) -> None:
        """search_threads: how many threads share one batch's queries. It
        changes only the speed, never the results: each query is searched on
        its own either way."""
        if search_threads < 1:
            raise ValueError(f"search_threads must be at least 1, got {search_threads}")
        self.search_threads = search_threads
        # Shared by every batch being searched, with room for several at once.
        self._pool = (
            ThreadPoolExecutor(search_threads * CONCURRENT_BATCHES, thread_name_prefix="hnsw")
            if search_threads > 1
            else None
        )
        self.count, self.dim = vectors.shape
        self.config = config
        self._index = hnswlib.Index(space="ip", dim=self.dim)
        self._index.init_index(
            max_elements=self.count,
            ef_construction=config.ef_construction,
            M=config.m,
            random_seed=config.seed,
        )
        # One thread: parallel insertion order is nondeterministic, and the
        # same bundle + config should always build the same graph so recall
        # numbers reproduce.
        self._index.add_items(vectors, np.arange(self.count), num_threads=1)
        self._index.set_ef(config.ef_search)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.count)
        queries = _as_queries(queries, self.dim)
        parts = min(self.search_threads, len(queries))
        if parts <= 1:
            return self._search(queries, k)
        # The batch is split here rather than with knn_query's num_threads,
        # because hnswlib quietly uses one thread unless there are more than 4
        # queries per thread: 4 threads would do nothing for a batch of 16.
        found = list(self._pool.map(lambda q: self._search(q, k), np.array_split(queries, parts)))
        return np.concatenate([s for s, _ in found]), np.concatenate([r for _, r in found])

    def _search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        # num_threads=1: hnswlib's default would fan out over all cores.
        rows, distances = self._index.knn_query(queries, k=k, num_threads=1)
        # hnswlib's "ip" space reports 1 - dot product as a distance.
        return 1.0 - distances, rows.astype(np.int64)


def search_with_fallback(
    hnsw: Index, exact: Index, queries: np.ndarray, k: int, exact_below: float | None
) -> tuple[np.ndarray, np.ndarray, int]:
    """HNSW, then exact search again for the queries HNSW did badly on.

    HNSW fails on queries that are far from every ad: their scores are low and
    flat, the greedy descent settles in whichever cluster it reaches first, and
    the beam fills with that cluster's near-identical ads. A low best score is
    the visible symptom, so a query whose HNSW top score is below
    `exact_below` is searched exactly. Those are a small share of traffic, and
    exact search over the whole corpus is cheap enough to pay for them.

    Returns (scores, rows, how many queries fell back). exact_below=None turns
    the fallback off.
    """
    scores, rows = hnsw.search(queries, k)
    if exact_below is None:
        return scores, rows, 0
    redo = np.flatnonzero(scores[:, 0] < exact_below)
    if len(redo):
        scores[redo], rows[redo] = exact.search(queries[redo], k)
    return scores, rows, len(redo)
