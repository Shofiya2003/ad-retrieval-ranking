"""The gRPC service end to end, over a real local server, with the fake embedder.

These go through the network stack on purpose: status codes, the health
protocol and concurrent calls are properties of the server, not of the
servicer class on its own.
"""

from concurrent.futures import ThreadPoolExecutor

import grpc
import numpy as np
import pytest
from grpc_health.v1 import health_pb2, health_pb2_grpc

from adretrieval.v1 import retrieval_pb2 as pb
from adretrieval.v1 import retrieval_pb2_grpc
from ingestion.embed import compose_text
from retrieval import bundle as B
from retrieval.ads import AdDetails
from retrieval.index import ExactIndex, HNSWConfig, HNSWIndex
from retrieval.service import (
    MAX_K,
    SERVICE_NAME,
    ModelMismatchError,
    RetrievalServicer,
    create_server,
)
from tests.conftest import FakeEmbedder, make_ad

CONFIG = HNSWConfig(m=4, ef_construction=20, ef_search=16)


@pytest.fixture
def loaded(published_root):
    return B.load(published_root)


@pytest.fixture
def server(loaded, fake_embedder):
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors)
    )
    srv, health_servicer, port = create_server(servicer, "127.0.0.1:0", threads=8)
    srv.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    yield retrieval_pb2_grpc.RetrievalServiceStub(channel), channel, health_servicer
    channel.close()
    srv.stop(grace=None)


@pytest.fixture
def stub(server):
    return server[0]


def ad_text(row):
    return compose_text(make_ad(row))


def test_an_ads_own_text_retrieves_that_ad_first(stub, loaded):
    response = stub.Retrieve(pb.RetrieveRequest(query=ad_text(3), k=5))

    assert response.hits[0].ad_id == "ad_00003"
    assert response.hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert response.bundle_version == loaded.version
    assert len(response.hits) == 5


def test_hits_are_best_first_and_ids_match_rows(stub, loaded):
    response = stub.Retrieve(pb.RetrieveRequest(query="running shoes", k=12))
    scores = [hit.score for hit in response.hits]
    assert scores == sorted(scores, reverse=True)
    for hit in response.hits:
        assert hit.ad_id == loaded.ad_ids[hit.row]


class NumberedAds:
    """An AdStore whose answers name the row they were asked for."""

    def details(self, rows):
        return [AdDetails(bid_cpm_usd=row + 0.5, category=f"c{row}", advertiser_id=f"adv{row}") for row in rows]


def test_every_hit_carries_its_own_ads_details(loaded, fake_embedder):
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors),
        ads=NumberedAds(),
    )
    srv, _, port = create_server(servicer, "127.0.0.1:0", threads=2)
    srv.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = retrieval_pb2_grpc.RetrievalServiceStub(channel)
            response = stub.RetrieveBatch(pb.RetrieveBatchRequest(queries=[
                pb.BatchQuery(request_id="a", query=ad_text(3), k=4),
                pb.BatchQuery(request_id="b", query=ad_text(9), k=12),
            ]))
    finally:
        srv.stop(grace=None)
    assert [len(r.hits) for r in response.results] == [4, 12]
    for hit in (h for r in response.results for h in r.hits):
        assert (hit.bid_cpm_usd, hit.category, hit.advertiser_id) == (
            hit.row + 0.5, f"c{hit.row}", f"adv{hit.row}",
        )


def test_details_come_from_the_bundle_by_default(stub, loaded):
    response = stub.Retrieve(pb.RetrieveRequest(query="running shoes", k=12))
    for hit, ad in zip(response.hits, loaded.ads.details([h.row for h in response.hits])):
        assert (hit.bid_cpm_usd, hit.category, hit.advertiser_id) == (
            ad.bid_cpm_usd, ad.category, ad.advertiser_id,
        )


def test_k_beyond_the_corpus_returns_every_ad(stub):
    response = stub.Retrieve(pb.RetrieveRequest(query="running shoes", k=50))
    assert sorted(hit.row for hit in response.hits) == list(range(12))


def test_exact_and_hnsw_agree_on_a_tiny_corpus(stub):
    request = dict(query="running shoes", k=12)
    hnsw = stub.Retrieve(pb.RetrieveRequest(**request))
    exact = stub.Retrieve(pb.RetrieveRequest(**request, exact=True))
    assert [h.ad_id for h in hnsw.hits] == [h.ad_id for h in exact.hits]


class WrongIndex:
    """An "HNSW" that always answers with the last rows, at a low score."""

    kind = "hnsw"
    config = CONFIG

    def search(self, queries, k):
        rows = np.tile(np.arange(11, 11 - k, -1), (len(queries), 1))
        return np.full(rows.shape, 0.1, dtype=np.float32), rows


@pytest.mark.parametrize("exact_below, want_exact", [(None, False), (0.5, True)])
def test_low_scoring_hnsw_answers_fall_back_to_exact(loaded, fake_embedder, exact_below, want_exact):
    servicer = RetrievalServicer(
        fake_embedder, loaded, WrongIndex(), ExactIndex(loaded.vectors), exact_below=exact_below
    )
    srv, _, port = create_server(servicer, "127.0.0.1:0", threads=2)
    srv.start()
    try:
        stub = retrieval_pb2_grpc.RetrievalServiceStub(grpc.insecure_channel(f"127.0.0.1:{port}"))
        got = stub.Retrieve(pb.RetrieveRequest(query=ad_text(3), k=3))
        exact = stub.Retrieve(pb.RetrieveRequest(query=ad_text(3), k=3, exact=True))
    finally:
        srv.stop(grace=None)
    rows = [h.row for h in got.hits]
    assert (rows == [h.row for h in exact.hits]) is want_exact
    if not want_exact:
        assert rows == [11, 10, 9]


def test_query_is_cleaned_like_the_ads_were(stub):
    clean = stub.Retrieve(pb.RetrieveRequest(query=ad_text(2), k=3))
    messy = stub.Retrieve(pb.RetrieveRequest(query=f"  <b>{ad_text(2)}</b>​ ", k=3))
    assert [h.ad_id for h in messy.hits] == [h.ad_id for h in clean.hits]


def test_timings_are_reported(stub):
    response = stub.Retrieve(pb.RetrieveRequest(query="running shoes", k=3))
    assert response.embed_us > 0
    assert response.search_us > 0
    assert response.total_us >= response.embed_us + response.search_us


def test_batch_timings_cover_the_whole_handler(stub):
    response = stub.RetrieveBatch(
        pb.RetrieveBatchRequest(queries=[
            pb.BatchQuery(request_id="a", query="running shoes", k=3),
            pb.BatchQuery(request_id="b", query="tax", k=3),
        ])
    )
    assert response.embed_us > 0
    assert response.search_us > 0
    assert response.total_us >= response.embed_us + response.search_us


@pytest.mark.parametrize(
    "request_fields",
    [
        pytest.param(dict(query="", k=5), id="empty"),
        pytest.param(dict(query="   \t ", k=5), id="whitespace"),
        pytest.param(dict(query="<b></b>", k=5), id="only-markup"),
        pytest.param(dict(query="word " * 20, k=5), id="over-token-limit"),
        pytest.param(dict(query="shoes", k=0), id="k-zero"),
        pytest.param(dict(query="shoes", k=MAX_K + 1), id="k-too-large"),
    ],
)
def test_bad_requests_are_invalid_argument(stub, request_fields):
    with pytest.raises(grpc.RpcError) as err:
        stub.Retrieve(pb.RetrieveRequest(**request_fields))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_get_info_describes_what_is_served(stub, loaded):
    info = stub.GetInfo(pb.GetInfoRequest())
    assert info.bundle_version == loaded.version
    assert (info.model_name, info.model_revision) == ("fake/test-embedder", "0" * 40)
    assert (info.dim, info.ad_count) == (8, 12)
    assert (info.index_kind, info.hnsw_m, info.hnsw_ef_construction, info.hnsw_ef_search_default) == (
        "hnsw", 4, 20, 16,
    )
    assert info.max_batch_size == 64


def test_health_flips_to_not_serving_on_shutdown(server):
    _, channel, health_servicer = server
    health = health_pb2_grpc.HealthStub(channel)
    for name in ("", SERVICE_NAME):
        status = health.Check(health_pb2.HealthCheckRequest(service=name)).status
        assert status == health_pb2.HealthCheckResponse.SERVING

    health_servicer.enter_graceful_shutdown()
    status = health.Check(health_pb2.HealthCheckRequest(service=SERVICE_NAME)).status
    assert status == health_pb2.HealthCheckResponse.NOT_SERVING


def test_concurrent_calls_return_what_sequential_calls_do(stub):
    queries = [ad_text(i % 12) for i in range(200)]

    def call(query):
        return [h.ad_id for h in stub.Retrieve(pb.RetrieveRequest(query=query, k=5)).hits]

    sequential = [call(q) for q in queries]
    with ThreadPoolExecutor(max_workers=16) as pool:
        assert list(pool.map(call, queries)) == sequential


@pytest.mark.parametrize(
    "field, value", [("name", "some/other-model"), ("revision", "f" * 40), ("dim", 16)]
)
def test_refuses_an_embedder_that_did_not_embed_the_ads(loaded, field, value):
    embedder = FakeEmbedder()
    setattr(embedder, field, value)
    with pytest.raises(ModelMismatchError):
        RetrievalServicer(
            embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors)
        )


def test_a_second_server_cannot_share_the_port(loaded, fake_embedder):
    """With SO_REUSEPORT (gRPC's default) both would bind and split traffic."""
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors)
    )
    first, _, port = create_server(servicer, "127.0.0.1:0", threads=1)
    first.start()
    try:
        with pytest.raises(RuntimeError):
            create_server(servicer, f"127.0.0.1:{port}", threads=1)
    finally:
        first.stop(grace=None)


# --- RetrieveBatch ---------------------------------------------------------


def batch(*queries, exact=False):
    """queries: (request_id, query, k) tuples."""
    return pb.RetrieveBatchRequest(
        queries=[pb.BatchQuery(request_id=r, query=q, k=k) for r, q, k in queries], exact=exact
    )


def test_batch_results_line_up_with_queries(stub, loaded):
    rows = [7, 0, 11, 3, 5]
    response = stub.RetrieveBatch(batch(*[(f"req-{r}", ad_text(r), 3) for r in rows]))

    assert len(response.results) == len(rows)
    for row, result in zip(rows, response.results):
        assert result.request_id == f"req-{row}"
        assert not result.HasField("error")
        assert result.hits[0].ad_id == f"ad_{row:05d}"
    assert response.bundle_version == loaded.version


def test_each_query_gets_its_own_k(stub):
    response = stub.RetrieveBatch(batch(("a", "running shoes", 1), ("b", "running shoes", 7), ("c", "shoes", 3)))
    assert [len(r.hits) for r in response.results] == [1, 7, 3]


@pytest.mark.parametrize("exact", [False, True], ids=["hnsw", "exact"])
def test_a_batched_query_gets_what_it_would_get_alone(stub, exact):
    # k stays at or below ef_search (16), where HNSW results are identical
    # whatever else shares the batch.
    queries = [("a", ad_text(1), 2), ("b", "running shoes", 12), ("c", ad_text(9), 5)]
    batched = stub.RetrieveBatch(batch(*queries, exact=exact))
    for (_, query, k), result in zip(queries, batched.results):
        alone = stub.Retrieve(pb.RetrieveRequest(query=query, k=k, exact=exact))
        assert [h.ad_id for h in result.hits] == [h.ad_id for h in alone.hits]
        # Scores to float tolerance: a batch goes through a matrix-matrix
        # product and a single query through matrix-vector, and BLAS rounds
        # the two differently in the last bit.
        assert [h.score for h in result.hits] == pytest.approx([h.score for h in alone.hits], abs=1e-6)


def test_bad_queries_fail_alone_and_the_rest_are_served(stub):
    response = stub.RetrieveBatch(
        batch(
            ("ok-1", ad_text(4), 3),
            ("empty", "  <b></b> ", 3),
            ("long", "word " * 20, 3),
            ("k0", "shoes", 0),
            ("kbig", "shoes", MAX_K + 1),
            ("ok-2", ad_text(8), 3),
        )
    )
    by_id = {r.request_id: r for r in response.results}
    assert by_id["ok-1"].hits[0].ad_id == "ad_00004"
    assert by_id["ok-2"].hits[0].ad_id == "ad_00008"
    expected = {
        "empty": pb.QueryError.EMPTY_QUERY,
        "long": pb.QueryError.TOO_MANY_TOKENS,
        "k0": pb.QueryError.INVALID_K,
        "kbig": pb.QueryError.INVALID_K,
    }
    for request_id, code in expected.items():
        result = by_id[request_id]
        assert result.HasField("error"), request_id
        assert result.error.code == code, request_id
        assert result.error.message
        assert len(result.hits) == 0


def test_the_whole_batch_is_embedded_in_one_call(loaded):
    # A fresh embedder: the fixture one already embedded the bundle.
    fake_embedder = FakeEmbedder()
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors)
    )
    request = batch(("a", "shoes", 3), ("bad", "", 3), ("b", "running", 3), ("c", "miles", 3))
    servicer.RetrieveBatch(request, context=None)
    # The empty query is dropped before embedding; the other three go together.
    assert fake_embedder.encode_calls == [3]


def test_a_batch_with_no_valid_queries_embeds_nothing(loaded):
    fake_embedder = FakeEmbedder()
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors)
    )
    response = servicer.RetrieveBatch(batch(("a", "", 3), ("b", "shoes", 0)), context=None)
    assert fake_embedder.encode_calls == []
    assert all(r.HasField("error") for r in response.results)


def test_request_ids_are_echoed_not_interpreted(stub):
    response = stub.RetrieveBatch(batch(("same", "shoes", 1), ("same", "running", 1), ("", "miles", 1)))
    assert [r.request_id for r in response.results] == ["same", "same", ""]


@pytest.mark.parametrize("size", [0, 65], ids=["empty", "over-max"])
def test_malformed_batches_fail_the_whole_call(stub, size):
    request = batch(*[(str(i), "shoes", 1) for i in range(size)])
    with pytest.raises(grpc.RpcError) as err:
        stub.RetrieveBatch(request)
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_max_batch_size_is_enforced_and_reported(loaded, fake_embedder):
    servicer = RetrievalServicer(
        fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors),
        max_batch_size=2,
    )
    srv, _, port = create_server(servicer, "127.0.0.1:0", threads=2)
    srv.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = retrieval_pb2_grpc.RetrievalServiceStub(channel)
            assert stub.GetInfo(pb.GetInfoRequest()).max_batch_size == 2
            assert len(stub.RetrieveBatch(batch(("a", "shoes", 1), ("b", "shoes", 1))).results) == 2
            with pytest.raises(grpc.RpcError) as err:
                stub.RetrieveBatch(batch(*[(str(i), "shoes", 1) for i in range(3)]))
            assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        srv.stop(grace=None)


def test_max_batch_size_must_be_positive(loaded, fake_embedder):
    with pytest.raises(ValueError):
        RetrievalServicer(
            fake_embedder, loaded, HNSWIndex(loaded.vectors, CONFIG), ExactIndex(loaded.vectors),
            max_batch_size=0,
        )


def test_concurrent_batches_each_get_their_own_answers(stub):
    def call(start):
        rows = [(start + j) % 12 for j in range(8)]
        response = stub.RetrieveBatch(batch(*[(f"{start}-{r}", ad_text(r), 2) for r in rows]))
        return [(res.request_id, res.hits[0].ad_id) for res in response.results], rows

    with ThreadPoolExecutor(max_workers=8) as pool:
        for answers, rows in pool.map(call, range(40)):
            for (request_id, top), row in zip(answers, rows):
                assert request_id.endswith(f"-{row}")
                assert top == f"ad_{row:05d}"


# --- GetAds -------------------------------------------------------------------


def test_get_ads_returns_each_ads_text_in_order(stub, loaded):
    ids = ["ad_00004", "ad_00001", "ad_00004"]
    response = stub.GetAds(pb.GetAdsRequest(ad_ids=ids, bundle_version=loaded.version))

    assert [a.ad_id for a in response.ads] == ids
    want = make_ad(4)
    assert response.ads[0].headline == want["headline"]
    assert response.ads[0].description == want["description"]
    assert response.ads[1].headline == make_ad(1)["headline"]
    assert response.bundle_version == loaded.version


def test_get_ads_text_matches_what_retrieve_found(stub, loaded):
    hits = stub.Retrieve(pb.RetrieveRequest(query=ad_text(2), k=3)).hits
    response = stub.GetAds(
        pb.GetAdsRequest(ad_ids=[h.ad_id for h in hits], bundle_version=loaded.version)
    )
    assert response.ads[0].headline == make_ad(2)["headline"]


def test_get_ads_refuses_ids_from_another_bundle(stub):
    with pytest.raises(grpc.RpcError) as err:
        stub.GetAds(pb.GetAdsRequest(ad_ids=["ad_00001"], bundle_version="some-other-bundle"))
    assert err.value.code() == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.parametrize(
    "ids", [[], ["ad_00001"] * 101, ["ad_00001", "no_such_ad"]], ids=["empty", "too-many", "unknown"]
)
def test_get_ads_bad_requests_are_invalid_argument(stub, loaded, ids):
    with pytest.raises(grpc.RpcError) as err:
        stub.GetAds(pb.GetAdsRequest(ad_ids=ids, bundle_version=loaded.version))
    assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
