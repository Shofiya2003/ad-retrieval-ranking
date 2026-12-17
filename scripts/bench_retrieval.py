#!/usr/bin/env python3
"""Benchmark the retrieval engine: HNSW recall, latency, throughput and memory.

    HF_HUB_OFFLINE=1 uv run python scripts/bench_retrieval.py [--out data/eval/bench.json]

Runs in process, on the same code the gRPC server runs (bundle loader,
embedder, HNSWIndex, ExactIndex), so the numbers are the engine's and not
gRPC's.

Quality here means ANN fidelity: how much of exact search's top k HNSW finds.
That is what the HNSW settings change. Whether the ads found are any GOOD is
the embedding model's doing, and scripts/eval_relevance.py measures it.

Query sets:
  * esci      real shopping queries whose labelled products are in the corpus
  * unseen    real shopping queries whose labelled products are not
  * product   hand-written queries a generated ad answers
  * other     hand-written queries no generated ad answers
  * headline  headlines of 2,000 sampled ads. Close to an ad by construction,
              so the easiest set.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from ingestion.embedder import load_embedder  # noqa: E402
from retrieval import bundle as bundle_mod  # noqa: E402
from retrieval.__main__ import DEFAULT_EXACT_BELOW  # noqa: E402
from retrieval.index import ExactIndex, HNSWConfig, HNSWIndex, search_with_fallback  # noqa: E402

# Hand-written queries, each with the generated products that answer it.
# scripts/eval_relevance.py checks retrieval against these.
PRODUCT_QUERIES: list[tuple[str, list[str]]] = [
    ("warm waterproof jacket for winter", ["packable parka"]),
    ("linen shirts for summer", ["linen shirt"]),
    ("slim fit chinos for work", ["chino trousers"]),
    ("cozy wool sweater", ["merino sweater", "knit cardigan"]),
    ("rain coat with a hood", ["rain shell"]),
    ("thermal base layer for skiing", ["thermal base layer"]),
    ("denim jacket", ["denim jacket"]),
    ("button down oxford shirt", ["oxford shirt"]),
    ("trail running shoes with good grip", ["trail runners"]),
    ("comfortable shoes for standing all day", ["walking shoes"]),
    ("leather boots for men", ["hiking boots"]),
    ("waterproof hiking boots", ["hiking boots"]),
    ("wide fit running shoes", ["running shoes"]),
    ("leather loafers for the office", ["leather loafers"]),
    ("noise cancelling headphones for flights", ["noise-cancelling headphones"]),
    ("cheap 4k monitor", ["4K monitor"]),
    ("wireless earbuds with long battery", ["wireless earbuds"]),
    ("portable power bank", ["power bank"]),
    ("external ssd for backups", ["portable SSD"]),
    ("kindle style e-reader", ["e-reader"]),
    ("camera to film my bike rides", ["action camera"]),
    ("mechanical keyboard for typing", ["mechanical keyboard"]),
    ("home espresso machine", ["espresso machine"]),
    ("non-stick frying pan", ["cast iron skillet", "cookware set"]),
    ("sharp chef knife", ["chef's knife"]),
    ("stand mixer for baking bread", ["stand mixer"]),
    ("air purifier for allergies", ["air purifier"]),
    ("electric kettle for tea", ["electric kettle"]),
    ("sunscreen that doesn't leave a white cast", ["daily sunscreen"]),
    ("anti aging serum", ["retinol cream", "vitamin C serum"]),
    ("shampoo for damaged hair", ["repair shampoo"]),
    ("beard grooming kit", ["beard kit"]),
    ("clay face mask", ["clay mask"]),
    ("hand cream for cracked skin", ["hand cream"]),
    ("weights I can use in a small apartment", ["adjustable dumbbells"]),
    ("yoga mat that doesn't slip", ["yoga mat"]),
    ("resistance bands for home workouts", ["resistance band set"]),
    ("fitness tracker watch", ["heart rate monitor"]),
    ("rowing machine for home", ["rowing machine"]),
    ("foam roller for sore muscles", ["foam roller"]),
    ("carry on suitcase", ["carry-on suitcase"]),
    ("packing cubes for a long trip", ["packing cubes"]),
    ("plug adapter for europe", ["universal adapter"]),
    ("backpack for backpacking trips", ["travel backpack"]),
    ("pillow for long flights", ["neck pillow"]),
    ("weekend bag", ["weekender bag"]),
    ("how do I lower my tax bill", ["tax filing service"]),
    ("high yield savings account", ["high-yield savings account"]),
    ("credit card with cash back", ["cash-back card"]),
    ("invest in index funds", ["index fund portfolio"]),
    ("budgeting app", ["budgeting app"]),
    ("retirement planning advice", ["retirement planner"]),
    ("send invoices to clients", ["invoice tool"]),
    ("check my credit score", ["credit monitoring"]),
    ("gaming chair with lumbar support", ["gaming chair"]),
    ("controller for my console", ["wireless controller"]),
    ("gaming headset with mic", ["gaming headset"]),
    ("racing wheel for sim games", ["racing wheel"]),
    ("microphone for streaming", ["streaming microphone"]),
    ("gaming mouse with side buttons", ["gaming mouse"]),
    ("orthopedic bed for an old dog", ["orthopedic dog bed"]),
    ("grain free cat food", ["grain-free cat food"]),
    ("litter box that hides the smell", ["litter box enclosure"]),
    ("chew toys for puppies", ["chew toy bundle"]),
    ("automatic pet feeder", ["automatic feeder"]),
    ("harness for a dog that pulls", ["no-pull harness"]),
    ("healthy meal kit subscription", ["weekly meal kit"]),
    ("free delivery on groceries", ["grocery delivery"]),
    ("vegan meals delivered weekly", ["weekly meal kit", "ready-made dinners"]),
    ("lunch delivery to the office", ["lunch delivery"]),
    ("fresh groceries delivered in an hour", ["grocery delivery"]),
    ("coffee beans subscription", ["coffee subscription"]),
    ("learn python for data analysis", ["data science course"]),
    ("spanish lessons for beginners", ["language program"]),
    ("sat test prep", ["exam prep bundle"]),
    ("coding bootcamp", ["coding bootcamp"]),
    ("math tutor for my kid", ["math tutoring"]),
    ("learn sql", ["SQL intensive"]),
]

# Hand-written queries no generated ad answers. An ESCI product may.
OTHER_QUERIES: list[str] = [
    "plus size dresses",
    "basic white t-shirts in bulk",
    "kids sneakers that light up",
    "high heels that don't hurt",
    "slip-on sandals for the beach",
    "bluetooth speaker for the shower",
    "laptop for college students",
    "smart home security camera",
    "fast phone charger",
    "air fryer for a family",
    "robot vacuum for pet hair",
    "memory foam pillow",
    "blender for smoothies",
    "storage containers for the pantry",
    "vegan lipstick",
    "long lasting perfume",
    "hair dryer that reduces frizz",
    "gym membership near me",
    "protein powder for muscle gain",
    "online personal trainer",
    "foldable treadmill",
    "cheap flights to europe",
    "beach resort all inclusive",
    "hotel deals for the weekend",
    "travel insurance for a family trip",
    "rent a car at the airport",
    "guided tours in japan",
    "refinance my mortgage",
    "personal loan with low interest",
    "new open world video game",
    "multiplayer shooter on pc",
    "strategy games for mobile",
    "graphics card upgrade",
    "flea treatment for dogs",
    "cat scratching post",
    "pizza delivered tonight",
    "order sushi near me",
    "late night food delivery",
    "online mba program",
    "learn to play guitar online",
    "certificate in project management",
]

KS = (1, 10, 100)
EF_SWEEP = (32, 64, 100, 128, 200, 300)
FALLBACK_SWEEP = (None, 0.35, 0.40, 0.45, 0.50)


def rss_mb() -> float:
    """Memory this process is charged for, in MB.

    On macOS that is the physical footprint (what Activity Monitor shows), not
    RSS: macOS compresses idle pages, so RSS can fall while memory is still
    held. Elsewhere, RSS.
    """
    if sys.platform == "darwin":
        import ctypes

        buf = ctypes.create_string_buffer(512)
        libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        if libproc.proc_pid_rusage(os.getpid(), 2, buf) == 0:  # RUSAGE_INFO_V2
            # rusage_info_v2: uuid[16], then u64 fields; phys_footprint is the 8th.
            return int.from_bytes(buf.raw[72:80], "little") / (1 << 20)
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True)
    return int(out.stdout.strip()) / 1024


def maxrss_mb() -> float:
    # ru_maxrss is bytes on macOS, kilobytes on Linux.
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 20) if sys.platform == "darwin" else r / 1024


def pct(values: list[float], p: float) -> float:
    return float(np.percentile(values, p))


def lat_summary(seconds: list[float]) -> dict:
    us = [s * 1e6 for s in seconds]
    return {
        "n": len(us),
        "mean_us": statistics.fmean(us),
        "p50_us": pct(us, 50),
        "p95_us": pct(us, 95),
        "p99_us": pct(us, 99),
        "max_us": max(us),
    }


def exact_topk(exact: ExactIndex, q: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    # Chunked: 2,000 queries x 44,200 ads of scores at once is 350MB.
    return np.vstack([exact.search(q[i : i + chunk], k)[1] for i in range(0, len(q), chunk)])


def recall(rows: np.ndarray, exact_rows: np.ndarray, k: int) -> list[float]:
    return [len(set(h[:k]) & set(e[:k])) / k for h, e in zip(rows, exact_rows)]


def timed_each(fn, items) -> list[float]:
    out = []
    for item in items:
        t = time.perf_counter()
        fn(item)
        out.append(time.perf_counter() - t)
    return out


def throughput(fn, batches: list, threads: int, seconds: float = 3.0) -> float:
    """Queries per second, with `threads` workers each looping over the batches."""
    deadline = time.perf_counter() + seconds

    def worker(offset: int) -> int:
        n, i = 0, offset
        while time.perf_counter() < deadline:
            b = batches[i % len(batches)]
            fn(b)
            n += len(b)
            i += 1
        return n

    started = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(worker, range(threads)))
    return total / (time.perf_counter() - started)


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/published"))
    parser.add_argument("--headline-queries", type=int, default=2000)
    parser.add_argument("--esci-queries", type=Path, default=Path("data/eval/esci_queries.json"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("data/eval/bench.json"))
    args = parser.parse_args()
    report: dict = {"machine": {"cpu": os.uname().machine, "ncpu": os.cpu_count()}}

    # ---- memory: load in the same order as the server, measuring each step
    mem = {"rss_start_mb": rss_mb()}
    b = bundle_mod.load(args.root)
    mem["rss_after_bundle_mb"] = rss_mb()
    embedder = load_embedder(device="cpu", model_name=b.model["name"], revision=b.model["revision"])
    torch.set_num_threads(1)
    embedder.encode(["warm up"], batch_size=1)
    mem["rss_after_model_mb"] = rss_mb()
    mem["maxrss_after_model_mb"] = maxrss_mb()

    ads = [json.loads(line) for line in (b.path / b.manifest["ads"]["file"]).open()]

    # Embedding memory per query: the high-water mark a batch of 256 adds over
    # the warm model. Done before anything else can raise the high-water mark.
    rng = random.Random(args.seed)
    sample_rows = rng.sample(range(b.count), args.headline_queries)
    head_texts = [ads[r]["headline"] for r in sample_rows]
    before = maxrss_mb()
    embedder.encode(head_texts[:256], batch_size=256)
    mem["embed_peak_per_query_kb_batch256"] = (maxrss_mb() - before) * 1024 / 256

    t = time.perf_counter()
    config = HNSWConfig()
    hnsw = HNSWIndex(b.vectors, config)
    build_s = time.perf_counter() - t
    mem["rss_after_hnsw_mb"] = rss_mb()
    exact = ExactIndex(b.vectors)

    # ---- queries
    esci = json.loads(args.esci_queries.read_text())
    texts = {
        "esci": [q["query"] for q in esci["queries"]],
        "unseen": [q["query"] for q in esci["unseen"]],
        "product": [q for q, _ in PRODUCT_QUERIES],
        "other": OTHER_QUERIES,
        "headline": head_texts,
    }
    sets = {name: embedder.encode(t, batch_size=64) for name, t in texts.items()}

    # ---- quality, at the default settings. Each k is its own search: hnswlib
    # searches with a beam of max(ef, k), so the top 10 of a k=100 search is
    # better than what a k=10 search returns.
    exact_rows = {name: exact_topk(exact, vecs, max(KS)) for name, vecs in sets.items()}
    quality = {}
    for name, vecs in sets.items():
        quality[name] = {"queries": len(vecs)}
        for below in (None, DEFAULT_EXACT_BELOW):
            out = {}
            for k in KS:
                _, rows, n = search_with_fallback(hnsw, exact, vecs, k, below)
                per_query = recall(rows, exact_rows[name], k)
                out[f"recall@{k}"] = statistics.fmean(per_query)
                out[f"min_recall@{k}"] = min(per_query)
                out["fallback_rate"] = n / len(vecs)
            quality[name]["hnsw" if below is None else f"fallback_{below}"] = out
    report["quality"] = quality

    # ---- latency (single thread, one query per call, k=10 and k=100)
    all_vecs = np.vstack([sets["esci"][:1500], sets["unseen"][:500]])
    singles = [all_vecs[i : i + 1] for i in range(len(all_vecs))]
    for s in singles[:200]:
        hnsw.search(s, 10)
    latency = {
        "hnsw_k10": lat_summary(timed_each(lambda q: hnsw.search(q, 10), singles)),
        "hnsw_k100": lat_summary(timed_each(lambda q: hnsw.search(q, 100), singles)),
        "fallback_k100": lat_summary(
            timed_each(lambda q: search_with_fallback(hnsw, exact, q, 100, DEFAULT_EXACT_BELOW), singles)
        ),
        "exact_k10": lat_summary(timed_each(lambda q: exact.search(q, 10), singles[:500])),
    }
    batch32 = [all_vecs[i : i + 32] for i in range(0, len(all_vecs) - 31, 32)]
    per_batch = timed_each(lambda q: hnsw.search(q, 10), batch32)
    latency["hnsw_k10_batch32_per_query_us"] = statistics.fmean(per_batch) / 32 * 1e6
    embed_texts = texts["esci"][:200]
    latency["embed_batch1"] = lat_summary(
        timed_each(lambda t: embedder.encode([t], batch_size=1), embed_texts)
    )
    eb = [embed_texts[i : i + 32] for i in range(0, len(embed_texts), 32)]
    latency["embed_batch32_per_query_us"] = (
        statistics.fmean(timed_each(lambda t: embedder.encode(t, batch_size=32), eb)) / 32 * 1e6
    )
    latency["embed_plus_hnsw_batch1"] = lat_summary(
        timed_each(lambda t: hnsw.search(embedder.encode([t], batch_size=1), 10), embed_texts)
    )
    report["latency"] = latency

    # ---- ef_search x exact fallback sweep, on the same graph.
    # Cost is measured both ways the server runs: one query per call, and a
    # batch of 32 in one call on one thread (what RetrieveBatch does), per query.
    probe = np.vstack([sets["esci"][:400], sets["unseen"][:200]])
    probe_singles = [probe[i : i + 1] for i in range(len(probe))]
    probe_b32 = [probe[i : i + 32] for i in range(0, len(probe) - 31, 32)]

    def cost(fn) -> dict:
        single = timed_each(fn, probe_singles)
        batched = timed_each(fn, probe_b32)
        return {"p50_us": pct(single, 50) * 1e6, "p99_us": pct(single, 99) * 1e6,
                "batch32_per_query_us": statistics.fmean(batched) / 32 * 1e6}

    sweep = []
    for ef in EF_SWEEP:
        hnsw._index.set_ef(ef)
        for below in FALLBACK_SWEEP:
            row = {"ef": ef, "exact_below": below}
            for name, vecs in sets.items():
                for k in (10, 100):
                    _, rows, n = search_with_fallback(hnsw, exact, vecs, k, below)
                    row[f"recall@{k}_{name}"] = statistics.fmean(recall(rows, exact_rows[name], k))
                row[f"fallback_rate_{name}"] = n / len(vecs)
            row.update(cost(lambda q: search_with_fallback(hnsw, exact, q, 10, below)))
            sweep.append(row)
    hnsw._index.set_ef(config.ef_search)
    report["ef_fallback_sweep"] = sweep
    report["exact_cost"] = cost(lambda q: exact.search(q, 10))

    # ---- throughput
    tp = {}
    for threads in (1, 2, 4, 8):
        tp[f"hnsw_search_batch1_{threads}t"] = throughput(lambda q: hnsw.search(q, 10), singles, threads)
    tp["exact_search_batch1_1t"] = throughput(lambda q: exact.search(q, 10), singles, 1)
    text_batches = [embed_texts[i : i + 32] for i in range(0, len(embed_texts) - 31, 32)]
    e2e = lambda t: hnsw.search(embedder.encode(t, batch_size=len(t)), 10)  # noqa: E731
    for threads in (1, 4, 8):
        tp[f"embed_plus_hnsw_batch32_{threads}t"] = throughput(e2e, text_batches, threads, 4.0)
    tp["embed_plus_hnsw_batch1_1t"] = throughput(e2e, [[t] for t in embed_texts], 1)
    report["throughput_qps"] = tp

    # ---- memory and disk
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "bench_hnsw.bin"
    hnsw._index.save_index(str(tmp))
    index_file = tmp.stat().st_size
    tmp.unlink()
    n, dim = b.count, b.dim
    vec_bytes = b.vectors.nbytes
    m0 = 2 * config.m
    level0_links = n * (4 + 4 * m0)  # link count + M0 neighbour ids per node
    labels = n * 8
    upper = index_file - (n * (dim * 4 + 4 + 4 * m0 + 8)) - 96  # 96 = header, approx
    mem.update(
        {
            "vectors_bytes": vec_bytes,
            "bytes_per_vector_raw": dim * 4,
            "hnsw_index_bytes": index_file,
            "hnsw_bytes_per_vector": index_file / n,
            "hnsw_graph_overhead_bytes": index_file - vec_bytes,
            "hnsw_graph_overhead_per_vector": (index_file - vec_bytes) / n,
            "hnsw_graph_overhead_pct_of_vectors": (index_file - vec_bytes) / vec_bytes * 100,
            "hnsw_level0_link_bytes": level0_links,
            "hnsw_label_bytes": labels,
            "hnsw_upper_level_bytes_approx": upper,
            "ad_ids_in_memory_bytes_approx": sum(sys.getsizeof(a) for a in b.ad_ids) + sys.getsizeof(b.ad_ids),
            "search_visited_list_bytes_per_thread": n * 2,
            "search_build_s": build_s,
            "rss_final_mb": rss_mb(),
            "maxrss_final_mb": maxrss_mb(),
        }
    )
    published = args.root
    latest = b.path
    mem["disk"] = {
        "latest_bundle_bytes": dir_bytes(latest),
        "latest_vectors_bytes": (latest / b.manifest["vectors"]["file"]).stat().st_size,
        "latest_ads_bytes": (latest / b.manifest["ads"]["file"]).stat().st_size,
        "all_published_bytes": dir_bytes(published),
        "published_versions": sorted(p.name for p in published.iterdir() if p.is_dir()),
        "data_dir_bytes": dir_bytes(Path("data")),
    }
    report["memory"] = mem
    report["config"] = {"m": config.m, "ef_construction": config.ef_construction, "ef_search": config.ef_search,
                        "count": n, "dim": dim, "bundle": b.version}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
