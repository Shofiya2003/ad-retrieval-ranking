"""The gRPC face of retrieval: validate, clean, embed, search, map to ad ids.

The servicer is built from already-loaded parts (embedder, bundle, indexes),
so the fast tests can hand it the fake embedder and a tiny bundle and never
import torch.

Retrieve and RetrieveBatch share one path: validate every query, embed the
survivors in one call, search them in one call, then trim each query's hits to
its own k. A single Retrieve is a batch of one, so the two can't drift apart.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc

from adretrieval.v1 import retrieval_pb2, retrieval_pb2_grpc
from ingestion.clean import clean_text
from ingestion.embedder import Embedder
from retrieval.ads import AdStore
from retrieval.bundle import Bundle
from retrieval.index import ExactIndex, HNSWIndex, search_with_fallback

SERVICE_NAME = retrieval_pb2.DESCRIPTOR.services_by_name["RetrievalService"].full_name
MAX_K = 1000
MAX_GET_ADS = 100
DEFAULT_MAX_BATCH_SIZE = 64

QueryError = retrieval_pb2.QueryError


class ModelMismatchError(RuntimeError):
    """The query model is not the model that embedded the ads."""


@dataclass(frozen=True)
class _Outcome:
    """One query's answer: hits on success, error otherwise."""

    hits: list[retrieval_pb2.Hit]
    error: QueryError | None = None


class RetrievalServicer(retrieval_pb2_grpc.RetrievalServiceServicer):
    def __init__(
        self,
        embedder: Embedder,
        bundle: Bundle,
        hnsw: HNSWIndex,
        exact: ExactIndex,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        exact_below: float | None = None,
        ads: AdStore | None = None,
    ) -> None:
        """exact_below: an HNSW query whose best score is under this is
        searched again exactly (see index.search_with_fallback). None: never.

        ads: where each hit's bid, category and advertiser come from. None:
        the bundle."""
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be at least 1, got {max_batch_size}")
        # Query vectors from a different model than the ad vectors give
        # plausible-looking scores that mean nothing, so this fails closed.
        expected = (bundle.model["name"], bundle.model["revision"], bundle.dim)
        actual = (embedder.name, embedder.revision, embedder.dim)
        if actual != expected:
            raise ModelMismatchError(f"embedder is {actual}, bundle was embedded with {expected}")
        self._embedder = embedder
        self._bundle = bundle
        self._hnsw = hnsw
        self._exact = exact
        self._max_batch_size = max_batch_size
        self._exact_below = exact_below
        self._ads: AdStore = bundle.ads if ads is None else ads
        self._row_of = {ad_id: row for row, ad_id in enumerate(bundle.ad_ids)}

    def Retrieve(self, request, context):
        entered = time.perf_counter()
        outcomes, embed_s, search_s = self._run([(request.query, request.k)], request.exact)
        outcome = outcomes[0]
        if outcome.error is not None:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, outcome.error.message)
        return retrieval_pb2.RetrieveResponse(
            hits=outcome.hits,
            bundle_version=self._bundle.version,
            embed_us=_us(embed_s),
            search_us=_us(search_s),
            total_us=_us(time.perf_counter() - entered),
        )

    def RetrieveBatch(self, request, context):
        entered = time.perf_counter()
        size = len(request.queries)
        if not 1 <= size <= self._max_batch_size:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"batch has {size} queries, want 1..{self._max_batch_size}",
            )
        outcomes, embed_s, search_s = self._run(
            [(q.query, q.k) for q in request.queries], request.exact
        )
        results = [
            retrieval_pb2.QueryResult(request_id=q.request_id, hits=o.hits, error=o.error)
            for q, o in zip(request.queries, outcomes)
        ]
        return retrieval_pb2.RetrieveBatchResponse(
            results=results,
            bundle_version=self._bundle.version,
            embed_us=_us(embed_s),
            search_us=_us(search_s),
            total_us=_us(time.perf_counter() - entered),
        )

    def _run(
        self, queries: list[tuple[str, int]], exact: bool
    ) -> tuple[list[_Outcome], float, float]:
        """Validate, embed and search a batch. Returns one outcome per query,
        in order, plus the embedding and search time for the whole batch."""
        outcomes: list[_Outcome | None] = [None] * len(queries)
        texts: dict[int, str] = {}  # position in the batch -> cleaned text

        for i, (query, k) in enumerate(queries):
            if not 1 <= k <= MAX_K:
                outcomes[i] = _failed(QueryError.INVALID_K, f"k must be 1..{MAX_K}, got {k}")
                continue
            # Same normalisation the ads went through before they were embedded.
            text, _ = clean_text(query)
            if not text:
                outcomes[i] = _failed(QueryError.EMPTY_QUERY, "query is empty")
                continue
            texts[i] = text

        # One tokenizer call for the whole batch.
        positions = list(texts)
        counts = self._embedder.count_tokens([texts[i] for i in positions])
        limit = self._embedder.max_tokens
        for i, tokens in zip(positions, counts):
            if tokens > limit:
                # Rejected rather than silently truncated, as in the ingestion token gate.
                outcomes[i] = _failed(
                    QueryError.TOO_MANY_TOKENS,
                    f"query is {tokens} tokens, the model's limit is {limit}",
                )
                del texts[i]

        if not texts:
            return outcomes, 0.0, 0.0

        positions = list(texts)
        started = time.perf_counter()
        vectors = self._embedder.encode([texts[i] for i in positions], batch_size=len(positions))
        embedded = time.perf_counter()
        # One search at the largest k asked for; each query is trimmed to its
        # own k below. For exact search that's identical to searching each
        # query at its own k. For HNSW, hnswlib widens its beam to max(ef, k),
        # so a query batched with a larger k can only find equal or better
        # neighbours; it's identical whenever the largest k is at most ef.
        widest = max(queries[i][1] for i in positions)
        if exact:
            scores, rows = self._exact.search(vectors, widest)
        else:
            scores, rows, _ = search_with_fallback(
                self._hnsw, self._exact, vectors, widest, self._exact_below
            )
        searched = time.perf_counter()

        ad_ids = self._bundle.ad_ids
        for j, i in enumerate(positions):
            k = queries[i][1]
            # Plain ints and floats: much cheaper to loop over than numpy scalars.
            hit_rows = rows[j][:k].tolist()
            hit_scores = scores[j][:k].tolist()
            outcomes[i] = _Outcome(
                hits=[
                    retrieval_pb2.Hit(
                        ad_id=ad_ids[row],
                        row=row,
                        score=score,
                        bid_cpm_usd=ad.bid_cpm_usd,
                        category=ad.category,
                        advertiser_id=ad.advertiser_id,
                    )
                    for row, score, ad in zip(hit_rows, hit_scores, self._ads.details(hit_rows))
                ]
            )
        return outcomes, embedded - started, searched - embedded

    def GetAds(self, request, context):
        if request.bundle_version != self._bundle.version:
            context.abort(
                grpc.StatusCode.FAILED_PRECONDITION,
                f"ids are from bundle {request.bundle_version!r}, serving {self._bundle.version!r}",
            )
        if not 1 <= len(request.ad_ids) <= MAX_GET_ADS:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"{len(request.ad_ids)} ad ids, want 1..{MAX_GET_ADS}",
            )
        ads = []
        for ad_id in request.ad_ids:
            row = self._row_of.get(ad_id)
            if row is None:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"unknown ad id {ad_id!r}")
            text = self._bundle.texts[row]
            ads.append(
                retrieval_pb2.AdText(
                    ad_id=ad_id, headline=text.headline, description=text.description
                )
            )
        return retrieval_pb2.GetAdsResponse(ads=ads, bundle_version=self._bundle.version)

    def GetInfo(self, request, context):
        config = self._hnsw.config
        return retrieval_pb2.GetInfoResponse(
            bundle_version=self._bundle.version,
            model_name=self._embedder.name,
            model_revision=self._embedder.revision,
            dim=self._bundle.dim,
            ad_count=self._bundle.count,
            index_kind=self._hnsw.kind,
            hnsw_m=config.m,
            hnsw_ef_construction=config.ef_construction,
            hnsw_ef_search_default=config.ef_search,
            max_batch_size=self._max_batch_size,
        )


def _failed(code: int, message: str) -> _Outcome:
    return _Outcome(hits=[], error=QueryError(code=code, message=message))


def _us(seconds: float) -> int:
    return int(seconds * 1e6)


def create_server(
    servicer: RetrievalServicer, address: str, threads: int
) -> tuple[grpc.Server, health.HealthServicer, int]:
    """Bind the retrieval and standard health services. Returns the bound port.

    Requests run on a thread pool. That gives real parallelism because hnswlib
    and torch release the GIL while they compute.

    SO_REUSEPORT is on by default in gRPC, which lets a second server bind the
    same port and silently split traffic with the first -- possibly one still
    serving an older bundle. Off, a second bind fails loudly.
    """
    server = grpc.server(
        ThreadPoolExecutor(max_workers=threads), options=[("grpc.so_reuseport", 0)]
    )
    retrieval_pb2_grpc.add_RetrievalServiceServicer_to_server(servicer, server)

    health_servicer = health.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    for name in ("", SERVICE_NAME):
        health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)

    port = server.add_insecure_port(address)
    return server, health_servicer, port
