#!/usr/bin/env python3
"""Benchmark the retrieval engine: quality, latency, throughput and memory.

    HF_HUB_OFFLINE=1 uv run python scripts/bench_retrieval.py [--out data/eval/bench.json]

Runs in process, on the same code the gRPC server runs (bundle loader,
embedder, HNSWIndex, ExactIndex), so the numbers are the engine's and not
gRPC's.

Two query sets:
  * in_catalog / out_of_catalog
             hand-written queries, each labelled with the category a person
             would expect and whether any product in the catalog answers it.
             Small, but realistic in wording.
  * headline headlines of 2,000 sampled ads, labelled with that ad's category.
             Large enough for stable recall numbers. The corpus vector is
             headline + description, so the query vector is not the ad's own
             vector, except for ads with no description.

Two kinds of quality:
  * ANN fidelity  HNSW against exact search: recall@k, and MRR of the true
                  nearest neighbour. This is what HNSW settings change.
  * relevance     against category labels: precision@k and MRR of the first
                  ad in the expected category, for exact and HNSW. This is
                  bounded by the embedding model, not the index. For the
                  headline set the query's own ad is left out.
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
from retrieval.index import ExactIndex, HNSWConfig, HNSWIndex, search_with_fallback  # noqa: E402

# Hand-written queries, labelled with the category a person would expect and
# whether the catalog has a product that answers them. The generator's catalog
# is about ten products per category (scripts/generate_raw_ads.py), so many
# natural queries ask for something no ad sells. Those are kept: real users ask
# them too. But they measure something else -- what we return when nothing is
# right -- so they are scored separately from queries that have a right answer.
IN, OUT = True, False
TEXT_QUERIES: list[tuple[str, str, bool]] = [
    # apparel: merino sweater, linen shirt, rain shell, chinos, wool coat, denim jacket,
    # thermal base layer, packable parka, oxford shirt, knit cardigan
    ("warm waterproof jacket for winter", "apparel", IN), ("linen shirts for summer", "apparel", IN),
    ("slim fit chinos for work", "apparel", IN), ("cozy wool sweater", "apparel", IN),
    ("rain coat with a hood", "apparel", IN), ("thermal base layer for skiing", "apparel", IN),
    ("denim jacket", "apparel", IN), ("button down oxford shirt", "apparel", IN),
    ("plus size dresses", "apparel", OUT), ("basic white t-shirts in bulk", "apparel", OUT),
    # footwear: running shoes, hiking boots, loafers, trail runners, court sneakers,
    # waterproof boots, recovery slides, walking shoes, cycling shoes, canvas sneakers
    ("trail running shoes with good grip", "footwear", IN),
    ("comfortable shoes for standing all day", "footwear", IN),
    ("leather boots for men", "footwear", IN), ("waterproof hiking boots", "footwear", IN),
    ("wide fit running shoes", "footwear", IN), ("leather loafers for the office", "footwear", IN),
    ("kids sneakers that light up", "footwear", OUT), ("high heels that don't hurt", "footwear", OUT),
    ("slip-on sandals for the beach", "footwear", OUT),
    # electronics: ANC headphones, portable SSD, mechanical keyboard, 4K monitor, earbuds,
    # USB-C hub, e-reader, smart display, action camera, power bank
    ("noise cancelling headphones for flights", "electronics", IN), ("cheap 4k monitor", "electronics", IN),
    ("wireless earbuds with long battery", "electronics", IN), ("portable power bank", "electronics", IN),
    ("external ssd for backups", "electronics", IN), ("kindle style e-reader", "electronics", IN),
    ("camera to film my bike rides", "electronics", IN), ("mechanical keyboard for typing", "electronics", IN),
    ("bluetooth speaker for the shower", "electronics", OUT), ("laptop for college students", "electronics", OUT),
    ("smart home security camera", "electronics", OUT), ("fast phone charger", "electronics", OUT),
    # home_kitchen: cast iron skillet, espresso machine, chef's knife, stand mixer, air purifier,
    # cookware set, electric kettle, food processor, dutch oven, compost bin
    ("home espresso machine", "home_kitchen", IN), ("non-stick frying pan", "home_kitchen", IN),
    ("sharp chef knife", "home_kitchen", IN), ("stand mixer for baking bread", "home_kitchen", IN),
    ("air purifier for allergies", "home_kitchen", IN), ("electric kettle for tea", "home_kitchen", IN),
    ("air fryer for a family", "home_kitchen", OUT), ("robot vacuum for pet hair", "home_kitchen", OUT),
    ("memory foam pillow", "home_kitchen", OUT), ("blender for smoothies", "home_kitchen", OUT),
    ("storage containers for the pantry", "home_kitchen", OUT),
    # beauty: vitamin C serum, sunscreen, repair shampoo, clay mask, lip balm, retinol cream,
    # cleansing oil, beard kit, hand cream, hair treatment oil
    ("sunscreen that doesn't leave a white cast", "beauty", IN), ("anti aging serum", "beauty", IN),
    ("shampoo for damaged hair", "beauty", IN), ("beard grooming kit", "beauty", IN),
    ("clay face mask", "beauty", IN), ("hand cream for cracked skin", "beauty", IN),
    ("vegan lipstick", "beauty", OUT), ("long lasting perfume", "beauty", OUT),
    ("hair dryer that reduces frizz", "beauty", OUT),
    # fitness: adjustable dumbbells, rowing machine, yoga mat, resistance bands, heart rate
    # monitor, kettlebells, foam roller, exercise bike, pull-up bar, weight vest
    ("weights I can use in a small apartment", "fitness", IN), ("yoga mat that doesn't slip", "fitness", IN),
    ("resistance bands for home workouts", "fitness", IN), ("fitness tracker watch", "fitness", IN),
    ("rowing machine for home", "fitness", IN), ("foam roller for sore muscles", "fitness", IN),
    ("gym membership near me", "fitness", OUT), ("protein powder for muscle gain", "fitness", OUT),
    ("online personal trainer", "fitness", OUT), ("foldable treadmill", "fitness", OUT),
    # travel: carry-on suitcase, travel backpack, packing cubes, neck pillow, universal adapter,
    # weekender bag, compression sacks, toiletry kit, day pack, luggage scale
    ("carry on suitcase", "travel", IN), ("packing cubes for a long trip", "travel", IN),
    ("plug adapter for europe", "travel", IN), ("backpack for backpacking trips", "travel", IN),
    ("pillow for long flights", "travel", IN), ("weekend bag", "travel", IN),
    ("cheap flights to europe", "travel", OUT), ("beach resort all inclusive", "travel", OUT),
    ("hotel deals for the weekend", "travel", OUT), ("travel insurance for a family trip", "travel", OUT),
    ("rent a car at the airport", "travel", OUT), ("guided tours in japan", "travel", OUT),
    # finance: savings account, budgeting app, tax filing, credit monitoring, index funds,
    # business checking, expense tracker, retirement planner, invoice tool, cash-back card
    ("how do I lower my tax bill", "finance", IN), ("high yield savings account", "finance", IN),
    ("credit card with cash back", "finance", IN), ("invest in index funds", "finance", IN),
    ("budgeting app", "finance", IN), ("retirement planning advice", "finance", IN),
    ("send invoices to clients", "finance", IN), ("check my credit score", "finance", IN),
    ("refinance my mortgage", "finance", OUT), ("personal loan with low interest", "finance", OUT),
    # gaming: controller, headset, capture card, racing wheel, streaming mic, gaming chair,
    # handheld console, keypad, mousepad, gaming mouse
    ("gaming chair with lumbar support", "gaming", IN), ("controller for my console", "gaming", IN),
    ("gaming headset with mic", "gaming", IN), ("racing wheel for sim games", "gaming", IN),
    ("microphone for streaming", "gaming", IN), ("gaming mouse with side buttons", "gaming", IN),
    ("new open world video game", "gaming", OUT), ("multiplayer shooter on pc", "gaming", OUT),
    ("strategy games for mobile", "gaming", OUT), ("graphics card upgrade", "gaming", OUT),
    # pet_supplies: orthopedic dog bed, grain-free cat food, automatic feeder, no-pull harness,
    # litter box enclosure, chew toys, water fountain, grooming kit, training treats, travel carrier
    ("orthopedic bed for an old dog", "pet_supplies", IN), ("grain free cat food", "pet_supplies", IN),
    ("litter box that hides the smell", "pet_supplies", IN), ("chew toys for puppies", "pet_supplies", IN),
    ("automatic pet feeder", "pet_supplies", IN), ("harness for a dog that pulls", "pet_supplies", IN),
    ("flea treatment for dogs", "pet_supplies", OUT), ("cat scratching post", "pet_supplies", OUT),
    # food_delivery: meal kit, grocery delivery, ready-made dinners, coffee subscription,
    # produce box, bakery bundle, family meal plan, lunch delivery, pantry crate, smoothie kit
    ("healthy meal kit subscription", "food_delivery", IN), ("free delivery on groceries", "food_delivery", IN),
    ("vegan meals delivered weekly", "food_delivery", IN), ("lunch delivery to the office", "food_delivery", IN),
    ("fresh groceries delivered in an hour", "food_delivery", IN),
    ("coffee beans subscription", "food_delivery", IN),
    ("pizza delivered tonight", "food_delivery", OUT), ("order sushi near me", "food_delivery", OUT),
    ("late night food delivery", "food_delivery", OUT),
    # education: data science course, language program, coding bootcamp, exam prep, design
    # certificate, math tutoring, public speaking, SQL intensive, photography class, writing seminar
    ("learn python for data analysis", "education", IN), ("spanish lessons for beginners", "education", IN),
    ("sat test prep", "education", IN), ("coding bootcamp", "education", IN),
    ("math tutor for my kid", "education", IN), ("learn sql", "education", IN),
    ("online mba program", "education", OUT), ("learn to play guitar online", "education", OUT),
    ("certificate in project management", "education", OUT),
]

KS = (1, 10, 100)
EF_SWEEP = (16, 32, 64, 100, 128, 200, 300, 500)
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


def ann_fidelity(hnsw_rows: np.ndarray, exact_rows: np.ndarray) -> dict:
    out = {}
    for k in KS:
        hits = [len(set(h[:k]) & set(e[:k])) / k for h, e in zip(hnsw_rows, exact_rows)]
        out[f"recall@{k}"] = statistics.fmean(hits)
        out[f"min_recall@{k}"] = min(hits)
    # Where does the true nearest neighbour land in the HNSW list?
    rr = []
    for h, e in zip(hnsw_rows, exact_rows):
        where = np.flatnonzero(h == e[0])
        rr.append(1.0 / (where[0] + 1) if len(where) else 0.0)
    out["mrr_true_nn"] = statistics.fmean(rr)
    return out


def relevance(rows: np.ndarray, labels: list[str], cats: np.ndarray, exclude: list[int | None]) -> dict:
    precision = {k: [] for k in (1, 10, 100)}
    rr = []
    for r, label, skip in zip(rows, labels, exclude):
        r = [x for x in r if x != skip]
        rel = [cats[x] == label for x in r]
        for k in precision:
            precision[k].append(sum(rel[:k]) / k)
        first = next((i for i, ok in enumerate(rel) if ok), None)
        rr.append(0.0 if first is None else 1.0 / (first + 1))
    out = {f"precision@{k}": statistics.fmean(v) for k, v in precision.items()}
    out["mrr"] = statistics.fmean(rr)
    return out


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
    cats = np.array([a["category"] for a in ads])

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
    text_vecs = embedder.encode([q for q, _, _ in TEXT_QUERIES], batch_size=64)
    head_vecs = embedder.encode(head_texts, batch_size=64)
    in_cat = np.array([inside for _, _, inside in TEXT_QUERIES])
    text_labels = np.array([c for _, c, _ in TEXT_QUERIES])
    sets = {
        "in_catalog": (text_vecs[in_cat], list(text_labels[in_cat]), [None] * int(in_cat.sum())),
        "out_of_catalog": (text_vecs[~in_cat], list(text_labels[~in_cat]), [None] * int((~in_cat).sum())),
        "headline": (head_vecs, [ads[r]["category"] for r in sample_rows], sample_rows),
    }

    # ---- quality
    quality = {}
    kmax = max(KS) + 1  # +1 so the headline set still has 100 after dropping its own ad
    exact_rows = {}
    for name, (vecs, labels, exclude) in sets.items():
        ex = exact_topk(exact, vecs, kmax)
        exact_rows[name] = ex
        hn = hnsw.search(vecs, kmax)[1]
        quality[name] = {
            "queries": len(vecs),
            "ann": ann_fidelity(hn[:, :100], ex[:, :100]),
            "relevance_exact": relevance(ex, labels, cats, exclude),
            "relevance_hnsw": relevance(hn, labels, cats, exclude),
        }
    report["quality"] = quality

    # ---- latency (single thread, one query per call, k=10 and k=100)
    all_vecs = np.vstack([text_vecs, head_vecs])
    singles = [all_vecs[i : i + 1] for i in range(len(all_vecs))]
    for s in singles[:200]:
        hnsw.search(s, 10)
    latency = {
        "hnsw_k10": lat_summary(timed_each(lambda q: hnsw.search(q, 10), singles)),
        "hnsw_k100": lat_summary(timed_each(lambda q: hnsw.search(q, 100), singles)),
        "exact_k10": lat_summary(timed_each(lambda q: exact.search(q, 10), singles[:500])),
    }
    batch32 = [all_vecs[i : i + 32] for i in range(0, len(all_vecs) - 31, 32)]
    per_batch = timed_each(lambda q: hnsw.search(q, 10), batch32)
    latency["hnsw_k10_batch32_per_query_us"] = statistics.fmean(per_batch) / 32 * 1e6
    embed_texts = [q for q, _, _ in TEXT_QUERIES] + head_texts[:200 - len(TEXT_QUERIES)]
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

    # ---- ef_search x exact fallback sweep (k=10), on the same graph.
    # Cost is measured both ways the server runs: one query per call, and a
    # batch of 32 in one call on one thread (what RetrieveBatch does), per query.
    def recall10(rows, ex):
        return statistics.fmean(len(set(h[:10]) & set(e[:10])) / 10 for h, e in zip(rows, ex))

    probe = np.vstack([text_vecs, head_vecs[:500]])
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
            for name, (vecs, _, _) in sets.items():
                _, rows, n = search_with_fallback(hnsw, exact, vecs, 10, below)
                row[f"recall@10_{name}"] = recall10(rows, exact_rows[name])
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
