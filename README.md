# Ad Retrieval & Ranking

A small but realistic ad-serving system. Given a free-text query such as *"how do I lower my
tax bill"*, it returns the most relevant ads ranked by relevance and bid, within a real-time
latency budget.

It's built the way production ad stacks are split:

- **An offline ingestion pipeline (Python)** validates and cleans raw ad data, turns every ad
  into a semantic embedding, and publishes a versioned, checksummed bundle.
- **A retrieval service (Python)** is the whole retrieval engine: it loads the bundle, embeds
  each query with the same pinned model, and searches an approximate nearest-neighbour index
  (hnswlib HNSW). It runs as several replicas, with Redis next to them as a cache.
- **An online serving layer (Go)** handles the request path: concurrency, deadlines and
  backpressure, batching requests for the retrieval replicas, and ranking. It calls the
  retrieval service over **gRPC** and never touches a vector or the model itself.

The goal isn't scale for its own sake. It's to make the decisions a real ad system depends on
explicit, tested and measured: what counts as bad data, how vectors are produced and shipped,
how the serving process knows its data is intact, and what accuracy is lost when exact search
becomes approximate.

## Architecture

```mermaid
flowchart LR
    C([Client])

    subgraph GO["Go server"]
        API["Serving layer<br/>HTTP API · deadlines · backpressure<br/>batching · replica routing"]
        RK["Ranker"]
    end

    subgraph PY["Retrieval replicas ×N (Python)"]
        EMB["Embedding engine<br/>all-MiniLM-L6-v2"]
        RET["Retrieval engine<br/>hnswlib HNSW"]
    end

    R[("Redis<br/>cache")]
    BUN[["Versioned ad bundle<br/>from the offline pipeline"]]

    C -->|"POST /v1/rank"| API
    API -->|"gRPC RetrieveBatch<br/>query texts"| EMB
    EMB -->|"query vectors"| RET
    RET -->|"gRPC reply<br/>ad_id, similarity, bid, category<br/>per hit"| API
    PY <-->|"cached results"| R
    BUN -.->|"loaded at startup"| PY
    API -->|"candidates"| RK
    RK -->|"ranked ads"| API
    API -->|"top-k ads"| C
```

The Go server owns the request path and the ranking. Python owns everything that needs the
model or the vectors: it embeds the queries and searches the ad index, and keeps repeated
queries' results in Redis. The two talk only over gRPC: Go sends query text, Python sends back
each ad's ID, similarity, bid, category and advertiser.

## How an ad request is served

```mermaid
sequenceDiagram
    autonumber
    actor C as Client
    participant API as Go server<br/>POST /v1/rank
    participant B as Batcher (Go)
    participant RS as Retrieval replicas ×N<br/>(Python: MiniLM + hnswlib HNSW)
    participant R as Redis
    participant RK as Ranker (Go)

    C->>API: query "how do I lower my tax bill", k = 10
    API->>B: (query, k, reply channel)
    Note over B: groups waiting requests into one batch<br/>and picks a replica with a free slot
    B->>RS: gRPC RetrieveBatch([q1 … qn])
    RS->>R: cached results for these queries?
    R-->>RS: hits
    Note right of RS: misses only: embed them as one batch,<br/>then one batched HNSW search over in-memory ad vectors
    RS->>R: cache the new results
    RS-->>B: results[i] for queries[i] + bundle_version
    B-->>API: this request's candidates (similarity, bid, category)
    API->>RK: candidates
    RK-->>API: top k by similarity × bid
    API-->>C: top-k ads (id, score, bid, category)

    Note over API,RS: Ads are never embedded per request. Their vectors were computed offline<br/>and loaded at startup from a verified bundle. Both services must agree on the bundle version.
```

1. **Python does all the vector work.** A retrieval replica embeds the queries with the same
   pinned model that embedded the ads offline, then searches all 62,693 ad vectors with an HNSW
   index and returns ad IDs with their similarity and bid. Go sends text and gets back ads, so
   no vectors cross the wire.
2. **Go batches requests across users.** Concurrent requests are grouped into one
   `RetrieveBatch` call, because the model embeds a batch far more cheaply per query than one
   query at a time (measured below). A batch goes out as soon as a replica has a free slot, so
   at light load a request travels alone with no added wait, and under load the queue turns
   into bigger batches. Each result comes back by position (`results[i]` answers `queries[i]`)
   to its request's own reply channel, with the echoed request id as a check.
3. **The two services must agree on the data.** Go compares the model and bundle version that
   `GetInfo` reports with what it expects, and checks `bundle_version` on every response.
   Otherwise an `ad_id` could point at the wrong ad.
4. **Ranking answers "which relevant ad should win?"** Go retrieves more ads than it
   needs, drops the ones that aren't relevant enough, and orders the rest by similarity × bid.
   The bid is a separate, explicit signal, which is why it's kept out of the vectors.
5. **Redis caches retrieval next to the model.** A repeated query skips embedding and search,
   the most expensive steps on the request path.

Everything on the request path reads from memory or Redis, apart from embedding the one short
query. The expensive step, embedding the ad corpus, happens offline in the Python pipeline,
which publishes a versioned bundle that the retrieval service loads at startup.

Go's concurrency lets the serving layer hold many requests in flight. On a cache miss, though, throughput is capped by the model's compute in the
retrieval replicas, which is why batching and replica routing live in Go.

**Built:** data generation, validation + cleaning, embedding, atomic publishing, the Python gRPC
retrieval service (HNSW + exact search, single and batched queries), the Go HTTP API
(`POST /v1/rank`) with its config, the Go gRPC client, the batcher that groups concurrent
requests and routes batches to healthy replicas, and ranking by relevance and bid.

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Ingestion | **Python 3.11**, managed with **uv** | Pinned to 3.11 because the ML stack lags newer releases; `uv.lock` makes builds reproducible |
| Embeddings | **sentence-transformers** 6.0.1 (`all-MiniLM-L6-v2`), **PyTorch** 2.14, **NumPy** 2.4 | Small, fast 384-dim model; runs on Apple Silicon GPU (MPS) |
| Validation | Python standard library only | The rules stay visible instead of declared in a schema library |
| Retrieval | **hnswlib** (HNSW), served from Python over **gRPC** (`grpcio`) | C++ core that releases the GIL, and no OpenMP (see below); lives next to the model that embeds queries |
| Serving | **Go** 1.26 (standard library HTTP, `log/slog`, `grpc-go`) | Cheap concurrency, deadlines and predictable latency on the request path |
| Service contract | **gRPC + protobuf** | One versioned `.proto` with generated code in both languages, plus per-call deadlines |
| Cache | **Redis** | Retrieval results for repeated queries, next to the Python replicas |
| Data format | JSONL + raw little-endian `float32` + a JSON manifest | Streamable, appendable, and loadable in one pass |
| Testing | **pytest** (232 fast + 10 model-loading), Go `testing` with the race detector | Fast suite runs without downloading the model |
| Orchestration | **Make** | Every stage is a gate; a failure stops the pipeline |

## The data

### Where the ads come from

The corpus is a mix of real products and generated ads: **64,433 raw records, 62,693 accepted.**

**Real products (49,433 ads).** I found no public ads corpus that has readable English text at
this scale along with relevance labels. [ESCI](https://github.com/amazon-science/esci-data)
(Apache 2.0) is the closest fit: real shopping queries paired with real products, each pair
labelled by a person as Exact, Substitute, Complement or Irrelevant. `scripts/import_esci.py`
turns products into ads:

- Products are sampled by **query**: 2,557 queries, each with all its labelled products (51,276
  labels). Sampling products directly would leave most queries missing their right answers.
- The title becomes the headline (cut at 120 characters), the description or bullet points become
  the description, and the brand stands in for the advertiser.
- **Bids and ages are made up** (seeded). ESCI has neither, so nothing here says anything about
  revenue. It has no categories either, so those ads have an empty one.
- Repeated listings are merged and their labels moved to the ad that's kept.
- The 1.2 GB download goes to a temporary directory and is deleted afterwards.

**Generated ads (15,000 raw, 13,260 accepted).** `scripts/generate_raw_ads.py` covers what a shop
doesn't sell (finance, education, food delivery) and supplies the **defects**. It has 12
categories of 10 products, each product with its own features, and every ad is about one product.

- **Seeded defects:** about 11.6% of its records get exactly **one** fatal defect each, at fixed
  rates. Examples include truncated JSON, missing fields, negative bids or cents sent as dollars,
  unknown categories, and duplicate IDs or content.
- **Fixable noise:** a further 15% get cosmetic damage the cleaner should repair: stray HTML,
  extra whitespace, zero-width spaces, `"$4.25"` as a string, or a missing description.

The generator also writes `expected_defects.json`, which records exactly what it injected.
`scripts/mix_raw_ads.py` adds the ESCI ads to it with zero expected rejections, and
`scripts/check_oracle.py` checks the validator's report against it. **All 12 reject codes match
exactly: 62,693 accepted, 1,740 rejected.** You can't trust a data-quality check you've never
seen fire.

### How much we store

| Artifact | Size | Contents |
|---|---|---|
| `data/raw/ads_raw.jsonl` | 35.1 MB | 64,433 raw records, defects included |
| `data/clean/ads_clean.jsonl` | 35.3 MB | 62,693 accepted, cleaned records |
| `data/clean/ads_rejected.jsonl` | 0.8 MB | 1,740 rejects, each with a stable reason code |
| `data/embedded/embeddings.npy` | 96.3 MB | Intermediate 62,693 × 384 embedding matrix |
| `data/eval/esci_queries.json` | 1.4 MB | Labelled queries, for evaluation only |
| **Published bundle** | **≈ 132 MB** | What the retrieval service loads (below) |

Each published bundle is a versioned directory:

```
data/published/
  LATEST                          -> text file naming the current version
  20261217T080750Z-22ea2ee3/
    vectors.f32     96,296,448 bytes = 62,693 ads × 384 dims × 4 bytes, little-endian, row-major
    ads.jsonl       36.1 MB, one ad per line with an explicit `row`; line i ↔ vector row i
    manifest.json   counts, dims, SHA-256 checksums, model name + pinned revision, source provenance
```

The vectors are about 73% of the bundle. That scales linearly: **≈ 15 GB of raw float32 at 10M
ads**. At that size production systems quantize (int8 or product quantization) or move to
memory-mapped or sharded indexes.

### How it's loaded into memory

The retrieval service treats the bundle as untrusted input and **fails closed**. It refuses to
start rather than serve from data it can't verify (`retrieval/bundle.py`).

1. **Resolve `LATEST`.** It's trimmed, and anything empty or containing `/` or `..` is rejected.
2. **Validate the manifest before reading any large file.** It checks the format version, that the
   vectors are `float32` / little-endian / row-major, that they're normalised for dot-product
   similarity, that the vector and ad counts agree, and that `bytes == count × dim × 4`. Cheap
   checks run first.
3. **Vectors.** The file size must match the manifest, which catches truncation without reading
   anything. The file is then read once, its SHA-256 checked, and decoded as little-endian
   `float32` into one contiguous, read-only `(62,693, 384)` array (~96 MB), so nothing
   downstream can modify it by accident. Every value must be finite and every row's length
   within `1e-3` of 1.0. The service re-checks this rather than trusting the writer.
4. **Ads.** `ads.jsonl` is streamed and hashed while reading. Each line's `row` must equal its
   line index, and `ad_id`s must be unique. Only the ids are kept: row *i* of the vectors is
   `ad_ids[i]`.
5. **Immutable result.** Loading returns a frozen `Bundle` that nothing mutates afterwards, so a
   future hot reload can build a new bundle in the background and swap it in.

Exact top-k search runs on the loaded vectors: a dot product against all 62,693 rows. It's
checked against the standalone brute-force probe, which proves the service and the pipeline read
the bundle format identically. The same exact results are the ground truth that HNSW's recall
is measured against, which turns the accuracy-vs-speed trade-off into a measurement rather
than a claim.

## The retrieval service

`python -m retrieval` turns query text into the nearest ads, over gRPC. It owns everything that
touches a vector at request time, so the Go serving layer only ever sends text and receives ads.

**The contract** is one file, `proto/adretrieval/v1/retrieval.proto`, with three calls:

- `Retrieve(query, k, exact)` returns hits (best first), plus the `bundle_version` they came
  from and how long embedding and search took. `exact = true` runs brute-force search instead of
  HNSW. That's used for evaluation, and for spot-checking recall on live traffic.
- `RetrieveBatch(queries, exact)` does the same for many queries at once, and is what the Go
  batcher calls. Each query carries its own `request_id` and `k`. The whole batch is embedded in
  one call and searched in one call, then each query's hits are trimmed to its own `k`.
  `results[i]` always answers `queries[i]`, and each result echoes its `request_id` so the caller
  can check the alignment.
- Every hit carries the ad's `bid_cpm_usd`, `category` and `advertiser_id` next to its
  similarity, so Go ranks without a copy of the catalogue that could disagree with the vectors.
  They come from an `AdStore` (`retrieval/ads.py`), filled from the bundle at startup. An ad
  with no valid bid stops the service from starting.
- `GetInfo()` returns the bundle version, the model name, revision and dimension, the HNSW
  settings, and the largest batch the server accepts. A client checks these before sending
  traffic and refuses on any mismatch.

`Retrieve` reports bad requests as gRPC status codes: `INVALID_ARGUMENT` for an empty query, one
over the model's token limit (rejected, never silently truncated), or `k` outside 1..1000. In a
batch, a status code would fail every query in it, so each bad query instead gets its own
`QueryError` (`EMPTY_QUERY`, `TOO_MANY_TOKENS`, `INVALID_K`) and the rest of the batch is still
answered. Only a malformed batch (empty, or over `--max-batch-size`, default 64) fails the whole
call. Both calls share one code path, so a single `Retrieve` is just a batch of one. The standard
`grpc.health.v1` service is served alongside.

**Batching, end to end over gRPC** (real model, CPU, 32 different queries, k = 10):

```
32 x Retrieve        158.0 ms    4.94 ms per query
1 x RetrieveBatch     25.6 ms    0.80 ms per query   (embed 15.4 ms, search 9.2 ms)
```

About 6x cheaper per query. With embedding batched, HNSW search becomes a visible share: hnswlib
searches a batch's queries one after another on one thread, so search threads are a tuning knob
for later. Batching doesn't change the answers: a short query embedded inside a padded batch gets
the same vector as on its own (to within 1e-5), and the tests check that a batched query returns
the same ads it would alone.

**Startup is ordered so a client that can connect can be served:**

1. Verify the bundle: manifest first, then sizes, SHA-256, finite unit vectors, row alignment
   and unique ids.
2. Load the model the manifest names, and refuse to start if its name, revision or dimension
   differ.
3. Build the indexes.
4. Run one warm-up query, so the first real query isn't the slow one.
5. Only then bind the port.

On SIGTERM, health flips to `NOT_SERVING` so load balancers stop routing to it, and in-flight
requests get 5 s to finish.

**The request path:**

1. Clean the query with the same helpers the ads went through.
2. Check the token limit.
3. Embed the query.
4. Search, and map rows to `ad_id`s and ad details.

Requests run on a thread pool (8 by default). That gives real parallelism because torch and
hnswlib both release the GIL. Each request uses one torch thread and one hnswlib thread, so 8
concurrent requests don't each try to use every core.

**Findings while building it:**

- **faiss and torch can't share a process here.** On macOS, both pip wheels bundle their own
  OpenMP runtime. With both loaded, the first parallel region crashed (`OMP: Error #179`, then a
  segfault), whichever was imported first. Pinning OpenMP to one thread stopped the crash, but
  two OpenMP runtimes in one process is unsupported. hnswlib uses plain threads instead.
- **The trade-off.** hnswlib's `ef` is a property of the index, not of a query, so it's fixed at
  startup (`--ef-search`) rather than settable per request. Building the 62,693-vector graph also
  takes ~65 s single-threaded. Single-threaded is deliberate: the same bundle and settings then
  always build the same graph, so recall numbers can be reproduced.
- **gRPC turns on `SO_REUSEPORT` by default.** That would let a second server, possibly one
  serving an older bundle, bind the same port and silently share its traffic. It's turned off,
  so a second bind fails loudly.

## The serving layer

`serving/` is the Go request path. Every request runs in its own goroutine (from `net/http`) and
goes through one `Ranker` interface: the ranking pipeline (below), which gets its candidates from
a `Retriever`. By default that's the batcher (below). `-unbatched` swaps in `retrieval.Unbatched`,
which sends each request to the replicas in turn as a batch of one: the baseline the batcher is
measured against. `-fake` answers from made-up data without any replica.

**`POST /v1/rank`** takes `{"query": "...", "k": 10}` and returns the ads with a `request_id`, the
`bundle_version` they came from, and timings. Failures map to status codes: `400` bad input,
`413` body too large, `415` wrong content type, `503` at capacity, `504` deadline passed, `499`
client went away, `500` anything else (the detail is logged, not returned). A caller's
`X-Request-ID` is kept if it's short and safe, so one id follows a request across services.
`/healthz` and `/readyz` support shutdown: the server reports not-ready first, then lets in-flight
requests finish.

**Config** is a JSON file over built-in defaults (`serving/config.example.json`). Durations are
strings like `"100ms"`, unknown keys stop the server instead of being ignored, and every problem
is reported at once. Each retrieval replica has its own `max_inflight_batches` (how many batches
Go may have outstanding on it) and `max_batch_size`. They're set by hand for now; the plan is for
each replica to announce them in `GetInfo`, with the config as the fallback.

**The gRPC client** (`internal/retrieval`) holds one connection per replica.

- **Startup checks.** Go connects to every replica in parallel, waiting up to
  `retrieval.startup_timeout` (default 90 s) because a replica only opens its port after
  building its index. It refuses to start if replicas disagree on bundle or model, or if the
  config wants bigger batches than a replica's `max_batch_size`. It reports ready only after
  that.
- **Every response is checked before use.** There must be one result per query, each in the
  right position with the right `request_id`, from the bundle the replica started with.
  Otherwise the whole batch fails, rather than risk handing one user another user's ads. Every
  ad must also have a positive bid: a replica too old to send bids would otherwise score every
  ad 0.
- **Errors are translated for the API.** Python's per-query rejections (such as over the token
  limit) become a `400` for that request only. An unreachable replica fails fast with a `503`
  instead of waiting out the deadline. A deadline becomes `504`.

Run end to end with two replicas, the server connected after 39 s (both indexes building),
answered real queries in about 8–10 ms, and passed Python's token-limit rejection through as a
`400`.

**Ranking** (`internal/ranking`) runs four steps per request:

1. Retrieve `ranking.candidates` ads (default 100), or `k` if that's larger.
2. Drop ads whose similarity is under `ranking.min_similarity` (default 0.40). If that leaves
   fewer than `k`, the response has fewer, or none: an empty slot beats an unrelated ad.
3. Score the rest as `similarity × bid_cpm_usd`. Ad systems rank by expected value per
   impression, bid × predicted click rate. There's no click data here to train a click model on,
   so similarity stands in for the click rate.
4. Return the top `k`, with each ad's `score`, `similarity`, bid, category and advertiser.

Over the 13 of 17 hand-written queries that returned ads, the top 10 went from a mean bid of $2.84
(ordered by similarity alone) to $6.18, while mean similarity fell from 0.571 to 0.534. Retrieving
100 candidates instead of 10 cost about 14% of throughput at 64 clients (1,912 → 1,641 ok/s, two
replicas on one M4, one 6-second run each, so treat it as approximate).

The bid has a lot of pull because bids vary far more than similarity does. When every candidate is
only just above the minimum, the bid decides almost alone: for "spanish lessons", an SQL course
with a $7.39 bid outranks the language programs. A better relevance signal is the fix for that.

**The batcher** (`internal/batch`) groups concurrent requests into one `RetrieveBatch` call and
hands each result back to the request it belongs to:

```mermaid
flowchart TB
    H["Handler goroutine<br/>one per request, from net/http<br/>(Batcher.Retrieve)"]
    Q[("Queue<br/>bounded list under a lock")]
    T{{"Slot tokens<br/>one channel, max_inflight_batches per replica"}}
    COL["Collector goroutine<br/>one, lives as long as the Batcher"]
    S["Sender goroutine<br/>one per batch, exits when the batch is done"]
    PY["Python retrieval replica"]

    H -->|"push the request + its own reply channel<br/>full → 503 at once"| Q
    Q -->|"wake-up (notify channel)"| COL
    T -->|"a token naming a replica with room"| COL
    COL -->|"pop up to that replica's max batch size<br/>go send(replica, batch)"| S
    S -->|"gRPC RetrieveBatch"| PY
    PY -->|"results[i] for queries[i]"| S
    S -->|"results[i] → batch[i]'s reply channel<br/>(buffered, one slot)"| H
    S -->|"token back"| T
```

- **Handler goroutine** (one per request, from `net/http`): puts the request on the queue with
  its own reply channel, then waits for that channel or its deadline, whichever comes first. If
  the deadline wins while the request is still queued, it removes its own entry.
- **Collector goroutine** (one, started with the batcher): takes the first waiting request, then
  a slot token naming a replica with room, then whatever else is queued, up to that replica's
  max batch size. It never talks to Python itself.
- **Sender goroutine** (one per batch): makes the `RetrieveBatch` call, writes `results[i]`
  into `batch[i]`'s reply channel, which wakes that request's handler, and gives the slot token
  back.

How it behaves:


- **Batches grow with load, with no timer.** At light load a request finds a free slot and
  travels alone. While every slot is busy the queue grows, and the next free slot takes all of
  it. Under 1,000 concurrent requests in the tests, batches averaged about 15 (max 16).
- **Slot tokens cap the work per replica.** Each replica has `max_inflight_batches` tokens in one
  shared channel. A replica that answers faster returns its tokens sooner and so gets more
  batches, which gives load-aware routing without counters or locks.
- **Each reply channel has a buffer of one,** so a sender never blocks on a request whose handler
  already gave up at its deadline. Requests whose deadline passed while queued are dropped
  before sending, so no replica spends time on them.
- **A dead replica is taken out of rotation.** When a batch finds a replica unreachable, that
  replica's tokens are held back, including ones still in the pool, and the batch's requests are
  queued again for another replica (two attempts per request). A probe brings the replica back
  once it answers. If no replica is left, requests fail at once with `503` instead of waiting out
  their deadline.
- **Shutdown order:** the HTTP server drains first, then the batcher finishes the batches in
  flight and fails anything still queued.

**Measured** (two replicas on the M4 CPU, `max_inflight_batches` 2 and `max_batch_size` 32 each,
100 ms deadline, closed-loop load with 64 concurrent clients):

```
                 ok/s    p50      p99      deadline misses
one RPC/request     6    96 ms    210 ms   4,566 of 4,616
batcher           861    51 ms    102 ms   1,292 of 8,179
```

Without batching the replicas fall behind and almost every request misses its deadline. With
it, the same hardware serves about 140 times more. Killing one replica under load (16 clients)
cost no failed requests: it left rotation after one failed batch, whose request was retried on
the other replica, and it rejoined about a second after its restart finished. Before the fix
below, it took gRPC much longer to notice.

**Per-stage timing.** Every response's `timings_ms` breaks the request down: `queue` (waiting
for a free replica slot), `rpc` (the gRPC round trip), and within it `python` (Python's handler,
which reports its own time), `embed`, `search` and `transport` (rpc − python: network,
serialization, waiting for a Python thread). The batcher also records every request, including
those whose handler already returned a `504`, grouped by outcome: `ok`, `late` (the answer came
back after the deadline), `expired` (dropped while queued), `rejected` and `failed`.
`GET /debug/timings` reports percentiles per stage and outcome, and `cmd/loadgen` prints them
after each run. `GET /debug/samples` returns every recorded request as one JSON line, with its
batch's replica, size, longest query and the time it was sent, for comparing late requests with
on-time ones.

Two replicas on the M4 CPU, 64 clients, 10 s:

```
stage (ms)    |  ok (n=13,129)        |  late (n=380)
              |  p50    p99    max    |  p50    p99    max
total         |  42.7   94.4  100.0   | 103.4  147.6  149.0
queue         |   4.5   21.7   43.5   |   8.4   61.7   61.7
rpc           |  37.9   85.4   99.4   |  94.1  129.2  129.2
  python      |  37.3   84.5   90.1   |   (cut off at the deadline, see below)
    embed     |  26.1   68.8   76.9   |
    search    |   9.7   26.9   33.7   |
batch_size    |  21     32     32     |  26     32     32
```

Late requests didn't wait long in the queue (p50 8 ms). Their batch was slow: the call took
90–130 ms where an on-time batch takes about 38 ms. Embedding is most of Python's time, then
search. A batch of 21 took 26 ms to embed here, against about 12 ms on an idle machine: four
batches run at once on one laptop (two replicas × two slots), sharing the same matrix hardware.
In this run calls were still cut at the deadline, so Python's numbers for late requests never
came back. The batcher now lets every call finish (capped at 2 s): Python doesn't stop work when
the caller gives up, so cutting the call only freed the slot while the replica was still busy.

**Batch size.** Same setup, 15 s runs, twice each:

```
max batch   ok/s           late
8           ~1,000         6.5%    small batches can't keep up, the queue grows
16          1,683 / 1,877  0.3%    the default
32          1,687 / 1,586  0.3%
```

**Why some batches are late.** Late and on-time requests have the same batch size, query
length, longest query in the batch, replica and batches in flight. Lateness belongs to whole
batches: every request in a slow batch is late. The slow batches spend 3–4x longer in embedding
for the same work. Each batch runs on one torch thread, and the M4 has 4 performance and 6
efficiency cores. Under load there are more busy threads than performance cores, so some batches
land on an efficiency core, where a batch of 16 takes 48 ms instead of 8.4 ms. Rare multi-second
stalls of every replica at once line up with heavy swapping on a 16 GB laptop.

**Requests that give up leave the queue at once.** The queue is a list under a lock, not a
channel, so a handler whose deadline passes (or whose client hangs up) removes its own entry.
With a channel, abandoned entries stayed until the collector reached them. During a Python
stall the collector waits for a slot, the queue filled with requests nobody was waiting for,
and live ones were turned away. With both replicas frozen for 3 s under load:

```
                               200      503      504
abandoned entries stay      16,768   29,655    2,710
abandoned entries leave     19,199        0    3,008
```

The `504`s can't be avoided: nothing answers for 3 s. The `503`s were the batcher's own doing.

**Two more bugs found on the way.** A retried request could pick the dead replica's *other*
token and use its last attempt there; a replica's tokens are now all held back once it's out.
And gRPC backs off between reconnect attempts up to 120 s by default, so a replica restarting
for ~50 s stayed unused long after it was back (health probes fail at once while the connection
is backing off). The client caps that backoff at 1 s.

**Why batching, measured** (all-MiniLM-L6-v2 on the M4, one torch thread):

```
batch size     1      8     16     32     64
CPU ms/batch  4.3    6.0    8.6   14.9   26.6     ~230 -> ~2,150 queries/s at batch 32
MPS ms/batch  5.2    5.2    5.8    7.4   10.9     ~190 -> ~5,860 queries/s at batch 64
```

A batch of 16 costs twice a single query but serves 16. Adding Python processes helps far less:
4 CPU processes reached only ~3,100 queries/s in total, because they share the same matrix
hardware. Capacity comes from batching first, then from more machines, not from more threads.

**Two bugs the Go tests caught.** `encoding/json` silently replaces invalid UTF-8 with U+FFFD, so
the handler checks the raw body before decoding. And it decodes array elements on top of the
existing slice without zeroing them, so a replica in the config file could silently inherit the
default replica's settings; replicas are now decoded into an empty list.

## Key design decisions

**Clean first, then validate.** A headline of `"   "` isn't empty until it's trimmed, and
`"<b>Sale!</b>"` isn't 12 characters of ad copy, it's 5. Length checks run on the cleaned text,
because cleaned text is what gets embedded. Every problem is either **fixable** (cleaned, kept,
warning logged) or **fatal** (rejected with a stable code like `E008_BID_OUT_OF_RANGE`).

**Stable reason codes, not free text.** They make the report countable and alertable: the
difference between *"some ads failed"* and *"4.1% failed on bid range, up from 0.2% yesterday."*

**What goes into the vector.** It's `"{headline}. {description}"`. Category and bid are
deliberately left out: ranking scores them as separate, explicit signals. Folding category into
the vector would count it twice, and a bid isn't meaning at all.

**Unit vectors, so similarity is a dot product.** Every vector is L2-normalised, so cosine
similarity equals the dot product and the hot path needs no square roots.

**Ads are embedded offline, queries at request time.** Embedding all 62,693 ads takes ~3 min and
nobody is waiting on it. The serving path embeds only the single short query.

**Guards against silent failure:**

| Guard | The quiet disaster it prevents |
|---|---|
| Token gate | The model truncates at 256 tokens without saying so. Token counts are checked with the model's own tokenizer before embedding. |
| Staleness guard | Publishing stale vectors after re-validating would pair every vector with the *wrong* ad. Publish re-hashes the clean data and refuses if it changed. |
| Integrity checks | A NaN row is invisible to search, and an all-zero row can never be retrieved. Both are rejected. |
| Model identity in the manifest | Query and ad vectors from different models give plausible-looking scores that mean nothing. The retrieval service reads the model from the manifest instead of hard-coding it, and `GetInfo` lets a client check it before sending traffic. |
| Atomic publishing | The bundle is written to a staging directory, `fsync`ed and renamed; `LATEST` is updated last. Readers see the old bundle or the new one, never a mixture. |

## Results so far (Apple M4)

```
validate   64,433 records in 1.35s   oracle matches exactly
embed      62,693 ads in 173s        362 ads/sec on the M4 GPU (mps), batch size 256
tokens     p50=98  p99=198 max=256   limit=256, truncated=0
publish    96,296,448 bytes          checksum verified
retrieval  HNSW (M=16, efC=200) built in ~65s, index 106 MB, process ~700 MB
           per query, one at a time (p50): embed 3.7ms, HNSW k=100 1.0ms, exact 1.7ms
```

The query embedding, not the search, dominates request latency.

**Does HNSW find what exact search finds?** (`make bench`, recall@100, since ranking asks for 100)

```
ef_search   labelled queries   unseen queries   p50 search
64          0.937              0.917            0.4 ms
128         0.954              0.939            0.7 ms
200 (now)   0.975              0.968            1.0 ms
300         0.986              0.982            1.3 ms
```

With exact fallback below 0.40. "Unseen" queries are real ones whose labelled products aren't in
the corpus. Going from 64 to 200 barely changes relevance (nDCG@10 0.443 → 0.444, exact search
0.446): the ads HNSW missed were rarely the good ones.

**Are the ads relevant?** (`make eval`, against ESCI's labels)

```
top 10 by similarity      nDCG@10 0.446   top ad is an Exact match 47%
in the 100 candidates     75% of all Exact ads
```

An ad nobody labelled counts as irrelevant, and about half of the top 10 is unlabelled, so these
are lower bounds.

**What the cutoff and the bid do.** Ranking by similarity × bid, after dropping ads under
`min_similarity`:

```
cutoff      nDCG@10   queries with no ads   unseen queries with no ads
0.40 (now)  0.201      1%                    4%
0.50        0.283      7%                   28%
0.55        0.296     16%                   45%
0.60        0.261     29%                   66%
```

Ordering by bid costs more than half of the relevance at the current cutoff (0.446 → 0.201).

## Running it

```bash
uv sync --extra dev --extra serve --extra data

make pipeline    # generate -> esci -> mix -> validate -> embed -> publish -> probe -> ground-truth

# or one stage at a time
make generate                                           # synthetic ads with seeded defects
make esci                                               # real products + labelled queries (1.2 GB download, once)
make mix                                                # interleave the two into ads_raw.jsonl
uv run python -m ingestion.validate --fail-under 0.85   # gate: non-zero exit stops the pipeline
uv run python scripts/check_oracle.py                   # report matches the seeded defects?
uv run python -m ingestion.embed                        # gate: fails on token-limit overflow
uv run python -m ingestion.publish                      # gate: fails on stale or broken vectors
uv run python scripts/probe_embeddings.py               # brute-force sanity search
make ground-truth   # exact top-10 + query vectors -> data/eval/ground_truth.json
make eval           # relevance against ESCI's labels, and the cutoff sweep
make bench          # HNSW recall, latency, throughput, memory
make retrieval      # gRPC retrieval service on :50051 (PORT=... to change)
make proto          # regenerate Python + Go gRPC code (pinned plugins); make proto-check verifies it
make serve          # Go HTTP API on :8080; needs a replica running (make retrieval)
                    # CONFIG=serving/config.example.json for a file, FAKE=1 for no replicas;
                    # go run ./cmd/server -unbatched for the one-RPC-per-request baseline
cd serving && go run ./cmd/loadgen -c 64 -d 10s   # closed-loop load against /v1/rank

make test        # Python fast suite, no model download
make test-slow   # the tests that load the real model
make go-test     # Go vet + tests with the race detector
```

Tests that need real data skip on a fresh clone because `data/` is gitignored.

## Layout

```
ingestion/
  schema.py     AdRecord, the category taxonomy, every tunable limit
  clean.py      pure normalisation helpers (no I/O, no rejections)
  rules.py      one small function per rule -> None | Violation
  report.py     count aggregation, JSON artifact + terminal summary
  validate.py   CLI: streams raw -> clean/reject -> report
  fileutil.py   checksums + atomic JSON writes, shared by every stage
  embedder.py   Embedder protocol + the pinned MiniLM implementation
  embed.py      CLI: token gate -> batched embeddings.npy
  publish.py    CLI: verify -> versioned bundle -> atomic LATEST
scripts/
  generate_raw_ads.py   synthetic ads with seeded defects + oracle
  import_esci.py        real products and labelled queries from ESCI
  mix_raw_ads.py        interleaves the two sources, extends the oracle
  eval_relevance.py     relevance against human labels, similarity cutoff sweep
  bench_retrieval.py    HNSW recall, latency, throughput and memory
  check_oracle.py       diffs the report against the oracle
  probe_embeddings.py   exact brute-force search; also the retrieval ground truth
retrieval/
  bundle.py     load + verify the bundle; refuses to serve anything it can't prove intact
  ads.py        what ranking needs about each ad (bid, category, advertiser), by row
  index.py      ExactIndex (numpy) and HNSWIndex (hnswlib), one search interface
  service.py    gRPC servicer: validate -> clean -> embed -> search -> ad_ids; server setup
  __main__.py   CLI: verify -> load model -> build -> warm up -> serve; graceful shutdown
proto/adretrieval/v1/retrieval.proto   the gRPC contract
adretrieval/v1/         generated Python code (committed; make proto-check keeps it current)
tests/                  pytest suite (fast + model-loading)
serving/                Go module
  cmd/server/           wires config -> ranker -> HTTP server; graceful shutdown
  cmd/loadgen/          closed-loop load generator for /v1/rank
  internal/config/      JSON config over defaults, strict validation
  internal/api/         POST /v1/rank, /healthz, /readyz; validation and error -> status mapping
  internal/rank/        shared types, the Ranker and Retriever interfaces, the stand-in Fake
  internal/ranking/     the ranking pipeline: retrieve, filter, score, top k
  internal/retrieval/   gRPC client per replica, startup checks, response checks; Unbatched
  internal/batch/       batcher: queue, collector, slot tokens, reply channels, replica health
  gen/adretrieval/v1/   generated Go code (committed; make proto-check keeps it current)
```

The two services share one repository but no code, and their interface is the gRPC contract:
one versioned `.proto` file, with code generated for each language. The retrieval service is
the only process that reads the bundle, so the on-disk format is private to the Python side.

`embed.py` depends on a small `Embedder` protocol rather than on `sentence-transformers`
directly. The fast test suite plugs in a deterministic fake, so it never downloads 90 MB or
imports torch. Everything that can actually go wrong (the token gate, row alignment, checksums,
atomic publishing) is pipeline logic that doesn't need a real neural network to test.
