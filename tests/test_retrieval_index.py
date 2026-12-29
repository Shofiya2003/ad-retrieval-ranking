"""Exact and HNSW search: correctness, determinism and thread safety.

Recall at different HNSW settings is measured separately, against the real
bundle; these tests pin the behaviour that must hold at ANY setting.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from retrieval import bundle as B
from retrieval.index import ExactIndex, HNSWConfig, HNSWIndex, search_with_fallback

N, DIM = 2000, 16
SMALL = HNSWConfig(m=8, ef_construction=40, ef_search=16)


def unit_vectors(n, dim, seed):
    v = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(scope="module")
def vectors():
    return unit_vectors(N, DIM, seed=7)


@pytest.fixture(scope="module")
def queries():
    return unit_vectors(50, DIM, seed=8)


@pytest.fixture(scope="module")
def exact(vectors):
    return ExactIndex(vectors)


@pytest.fixture(scope="module")
def hnsw(vectors):
    return HNSWIndex(vectors, SMALL)


def test_exact_matches_a_full_sort(exact, vectors, queries):
    scores, rows = exact.search(queries, 10)
    expected = np.argsort(-(queries @ vectors.T), axis=1)[:, :10]
    assert np.array_equal(rows, expected)
    assert np.all(np.diff(scores, axis=1) <= 0), "best first"


def test_hnsw_scores_are_dot_products(hnsw, vectors, queries):
    scores, rows = hnsw.search(queries, 10)
    expected = np.einsum("qd,qkd->qk", queries, vectors[rows])
    assert np.allclose(scores, expected, atol=1e-5)
    assert np.all(np.diff(scores, axis=1) <= 1e-6), "best first"


def test_hnsw_with_ef_covering_everything_equals_exact(vectors, exact, queries):
    """With a beam as wide as the corpus nothing is approximated, so any
    difference is a broken graph or search, not a recall trade-off."""
    wide = HNSWIndex(vectors, HNSWConfig(m=8, ef_construction=40, ef_search=N))
    _, approx = wide.search(queries, 10)
    _, truth = exact.search(queries, 10)
    assert np.array_equal(approx, truth)


def test_same_config_builds_the_same_graph(vectors, tmp_path):
    for name in ("a", "b"):
        HNSWIndex(vectors, SMALL)._index.save_index(str(tmp_path / name))
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()


def test_concurrent_searches_match_sequential(hnsw, queries):
    def run(i):
        row = i % len(queries)
        return hnsw.search(queries[row : row + 1], 10)[1][0]

    sequential = [run(i) for i in range(800)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        concurrent = list(pool.map(run, range(800)))
    for want, got in zip(sequential, concurrent):
        assert np.array_equal(want, got)


@pytest.mark.parametrize("index_name", ["exact", "hnsw"])
def test_k_beyond_the_corpus_returns_every_row(vectors, index_name):
    small = ExactIndex(vectors[:5]) if index_name == "exact" else HNSWIndex(vectors[:5], SMALL)
    scores, rows = small.search(vectors[:1], 8)
    assert sorted(rows[0]) == [0, 1, 2, 3, 4]
    assert scores.shape == (1, 5)


@pytest.mark.parametrize("index_name", ["exact", "hnsw"])
def test_wrong_query_dimension_is_an_error(request, index_name):
    index = request.getfixturevalue(index_name)
    with pytest.raises(ValueError):
        index.search(np.ones((1, DIM + 1), dtype=np.float32), 5)


@pytest.mark.parametrize("config", [dict(m=1), dict(ef_construction=0), dict(ef_search=0)])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        HNSWConfig(**config)


# --- exact fallback ----------------------------------------------------------

@pytest.fixture(scope="module")
def poor_hnsw(vectors):
    """A graph and beam too small to be right, so the fallback has work to do."""
    return HNSWIndex(vectors, HNSWConfig(m=2, ef_construction=2, ef_search=1))


def test_fallback_off_is_plain_hnsw(poor_hnsw, exact, queries):
    scores, rows, fell_back = search_with_fallback(poor_hnsw, exact, queries, 10, None)
    want_scores, want_rows = poor_hnsw.search(queries, 10)
    assert fell_back == 0
    assert np.array_equal(rows, want_rows) and np.array_equal(scores, want_scores)


def test_fallback_above_every_score_is_exact(poor_hnsw, exact, queries):
    scores, rows, fell_back = search_with_fallback(poor_hnsw, exact, queries, 10, 1.5)
    want_scores, want_rows = exact.search(queries, 10)
    assert fell_back == len(queries)
    assert np.array_equal(rows, want_rows) and np.allclose(scores, want_scores)


def test_only_queries_under_the_threshold_fall_back(poor_hnsw, exact, queries):
    hnsw_scores, hnsw_rows = poor_hnsw.search(queries, 10)
    _, exact_rows = exact.search(queries, 10)
    threshold = float(np.median(hnsw_scores[:, 0]))
    low = hnsw_scores[:, 0] < threshold
    assert low.any() and not low.all()
    assert not np.array_equal(hnsw_rows[low], exact_rows[low]), "fixture should miss somewhere"

    _, rows, fell_back = search_with_fallback(poor_hnsw, exact, queries, 10, threshold)
    assert fell_back == low.sum()
    assert np.array_equal(rows[low], exact_rows[low])
    assert np.array_equal(rows[~low], hnsw_rows[~low])


# --- the real bundle --------------------------------------------------------

PUBLISHED = Path("data/published")
GROUND_TRUTH = Path("data/eval/ground_truth.json")


def test_exact_search_agrees_with_the_python_ground_truth():
    """Exact search must reproduce probe_embeddings.py's brute force, since it
    is the reference HNSW recall is measured against."""
    if not (PUBLISHED / "LATEST").exists() or not GROUND_TRUTH.exists():
        pytest.skip("needs the published bundle and `make ground-truth`")
    loaded = B.load(PUBLISHED)
    truth = json.loads(GROUND_TRUTH.read_text())
    assert truth["bundle_version"] == loaded.version, "ground truth is stale: re-run make ground-truth"

    exact = ExactIndex(loaded.vectors)
    for query in truth["queries"]:
        scores, rows = exact.search(np.array([query["vector"]], dtype=np.float32), truth["k"])
        expected = query["top_k"]
        assert [loaded.ad_ids[r] for r in rows[0]] == [hit["ad_id"] for hit in expected]
        assert np.allclose(scores[0], [hit["score"] for hit in expected], atol=1e-5)


@pytest.mark.parametrize("size", [1, 3, 16, 50])
def test_search_threads_change_nothing_but_speed(vectors, hnsw, queries, size):
    threaded = HNSWIndex(vectors, SMALL, search_threads=4)
    scores, rows = threaded.search(queries[:size], 10)
    want_scores, want_rows = hnsw.search(queries[:size], 10)
    assert np.array_equal(rows, want_rows)
    assert np.array_equal(scores, want_scores)


def test_threaded_batches_searched_at_once_keep_their_own_answers(vectors, hnsw, queries):
    threaded = HNSWIndex(vectors, SMALL, search_threads=4)
    batches = [queries[i : i + 10] for i in range(0, 50, 5)]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda b: threaded.search(b, 10)[1], batches))
    for batch, rows in zip(batches, got):
        assert np.array_equal(rows, hnsw.search(batch, 10)[1])


def test_search_threads_must_be_positive(vectors):
    with pytest.raises(ValueError, match="search_threads"):
        HNSWIndex(vectors, SMALL, search_threads=0)
