#!/usr/bin/env python3
"""Are the ads we retrieve actually relevant, and where should the cutoff be?

    HF_HUB_OFFLINE=1 uv run python scripts/eval_relevance.py [--out data/eval/relevance.json]

Uses exact search throughout, so it measures the embedding model and the
cutoff. scripts/bench_retrieval.py covers what HNSW loses on top of that.

Three parts:
  retrieval  ESCI's human labels, before any cutoff or bid. nDCG@10 uses ESCI's
             own gains. An ad nobody labelled for a query counts as irrelevant,
             so these scores are lower bounds: `judged@10` says how much of the
             top 10 was labelled at all. "esci_ads_only" leaves the generated
             ads out, to show what mixing them in costs.
  products   hand-written queries against the generated ads: is the top ad for
             "rain coat with a hood" a rain shell? Generated ads only, because
             nobody labelled the ESCI ads for these queries.
  cutoffs    what ranking.min_similarity does. Each cutoff replays the ranker
             (100 candidates, drop those under it, top 10 by similarity x bid).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.embedder import load_embedder  # noqa: E402
from retrieval import bundle as bundle_mod  # noqa: E402
from retrieval.index import ExactIndex  # noqa: E402
from scripts.bench_retrieval import PRODUCT_QUERIES, exact_topk  # noqa: E402
from scripts.generate_raw_ads import CATALOG  # noqa: E402

GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}  # from the ESCI benchmark
CANDIDATES = 100  # ranking.candidates
TOP_K = 10
CUTOFFS = [0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def dcg(gains: list[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg(found: list[str | None], labels: list[str], k: int = TOP_K) -> float | None:
    """None when no ad could score: the query says nothing about us."""
    ideal = dcg(sorted((GAIN[x] for x in labels), reverse=True)[:k])
    if ideal == 0:
        return None
    return dcg([GAIN[x] if x else 0.0 for x in found[:k]]) / ideal


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def retrieval_quality(found: list[list[str | None]], labels: list[list[str]]) -> dict:
    """`found`: each query's labels in result order, None where unlabelled."""
    exact_total = [x.count("E") for x in labels]
    return {
        "ndcg@10": mean(ndcg(f, l) for f, l in zip(found, labels)),
        "exact_recall@10": mean(f[:10].count("E") / min(n, 10) if n else None for f, n in zip(found, exact_total)),
        "exact_recall@100": mean(f[:100].count("E") / n if n else None for f, n in zip(found, exact_total)),
        "top1_exact": mean(float(f[0] == "E") for f in found),
        "judged@10": mean(sum(x is not None for x in f[:10]) / 10 for f in found),
        "top10_labels": dict(Counter(x or "unlabelled" for f in found for x in f[:10])),
    }


def rank(scores: np.ndarray, rows: np.ndarray, bids: np.ndarray, cutoff: float) -> np.ndarray:
    """serving/internal/ranking: drop, score by similarity x bid, top k."""
    kept = rows[scores >= cutoff]
    value = scores[scores >= cutoff] * bids[kept]
    return kept[np.argsort(-value, kind="stable")][:TOP_K]


def product_of(ad: dict) -> str:
    """The product a generated ad is for. Longest name first, so "running shoes"
    isn't found inside a longer product's name."""
    text = f"{ad['headline']} {ad['description']}"
    names = sorted(CATALOG[ad["category"]]["products"], key=len, reverse=True)
    return next(name for name in names if name in text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/published"))
    parser.add_argument("--esci-queries", type=Path, default=Path("data/eval/esci_queries.json"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/relevance.json"))
    args = parser.parse_args()

    b = bundle_mod.load(args.root)
    ads = [json.loads(line) for line in (b.path / b.manifest["ads"]["file"]).open(encoding="utf-8")]
    row_of = {ad["ad_id"]: row for row, ad in enumerate(ads)}
    bids = np.array([ad["bid_cpm_usd"] for ad in ads])
    is_esci = np.array([ad["ad_id"].startswith("esci_") for ad in ads])
    embedder = load_embedder(device="cpu", model_name=b.model["name"], revision=b.model["revision"])

    esci = json.loads(args.esci_queries.read_text())
    queries = esci["queries"]
    labels = [{row_of[ad]: label for ad, label in q["labels"].items()} for q in queries]
    label_lists = [list(x.values()) for x in labels]
    vecs = embedder.encode([q["query"] for q in queries], batch_size=64)
    unseen_vecs = embedder.encode([q["query"] for q in esci["unseen"]], batch_size=64)

    exact = ExactIndex(b.vectors)
    rows = exact_topk(exact, vecs, CANDIDATES)
    scores = np.take_along_axis(np.vstack([vecs[i : i + 256] @ b.vectors.T for i in range(0, len(vecs), 256)]),
                                rows, axis=1)
    unseen_scores, unseen_rows = exact.search(unseen_vecs, CANDIDATES)
    report: dict = {"bundle": b.version, "queries": len(queries), "unseen": len(unseen_vecs),
                    "ads": {"esci": int(is_esci.sum()), "generated": int((~is_esci).sum())}}

    # ---- retrieval
    found = [[lab.get(int(r)) for r in rr] for rr, lab in zip(rows, labels)]
    esci_rows = np.flatnonzero(is_esci)
    only = esci_rows[exact_topk(ExactIndex(np.ascontiguousarray(b.vectors[esci_rows])), vecs, CANDIDATES)]
    report["retrieval"] = {
        "all_ads": retrieval_quality(found, label_lists)
        | {"generated_share@10": float((~is_esci[rows[:, :10]]).mean())},
        "esci_ads_only": retrieval_quality([[lab.get(int(r)) for r in rr] for rr, lab in zip(only, labels)], label_lists),
    }

    # ---- products
    generated = np.flatnonzero(~is_esci)
    products = np.array([product_of(ads[r]) for r in generated])
    product_vecs = embedder.encode([q for q, _ in PRODUCT_QUERIES], batch_size=64)
    gen_rows = exact_topk(ExactIndex(np.ascontiguousarray(b.vectors[generated])), product_vecs, TOP_K)
    per_query = {}
    for (query, want), rr in zip(PRODUCT_QUERIES, gen_rows):
        got = [products[r] for r in rr]
        per_query[query] = {"precision@10": sum(p in want for p in got) / TOP_K, "want": want,
                            "got": dict(Counter(got).most_common())}
    report["products"] = {
        "precision@10": fmean(q["precision@10"] for q in per_query.values()),
        "worst": dict(sorted(per_query.items(), key=lambda kv: kv[1]["precision@10"])[:12]),
    }

    # ---- cutoffs
    pair_scores: dict[str, list[float]] = {x: [] for x in GAIN}
    for vec, lab in zip(vecs, labels):
        for row, label in lab.items():
            pair_scores[label].append(float(vec @ b.vectors[row]))
    report["label_scores"] = {
        label: {f"p{p}": float(np.percentile(v, p)) for p in (5, 10, 25, 50, 75, 90, 95)} for label, v in pair_scores.items()
    }
    report["top1_scores"] = {
        name: {f"p{p}": float(np.percentile(s[:, 0], p)) for p in (5, 10, 25, 50, 75, 90, 95)}
        for name, s in (("esci", scores), ("unseen", unseen_scores))
    }
    sweep = []
    for cutoff in CUTOFFS:
        shown = [[lab.get(int(r)) for r in rank(s, rr, bids, cutoff)] for s, rr, lab in zip(scores, rows, labels)]
        unseen_shown = [len(rank(s, rr, bids, cutoff)) for s, rr in zip(unseen_scores, unseen_rows)]
        counts = Counter(x for f in shown for x in f)
        judged = sum(n for label, n in counts.items() if label)
        sweep.append({
            "cutoff": cutoff,
            "ndcg@10": mean(ndcg(f, l) for f, l in zip(shown, label_lists)),
            "exact_share_of_labelled": counts["E"] / judged,
            "irrelevant_share_of_labelled": counts["I"] / judged,
            "labelled_share": judged / sum(counts.values()),
            "queries_with_no_ads": mean(float(not f) for f in shown),
            "queries_showing_an_exact": mean(float("E" in f) for f in shown),
            "mean_ads_shown": mean(len(f) for f in shown),
            "unseen_queries_with_no_ads": mean(float(n == 0) for n in unseen_shown),
            # Of all Exact ads, how many clear the cutoff.
            "exact_ads_kept": float((np.array(pair_scores["E"]) >= cutoff).mean()),
            "irrelevant_ads_kept": float((np.array(pair_scores["I"]) >= cutoff).mean()),
        })
    report["cutoffs"] = sweep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cutoffs"}, indent=2))
    columns = list(sweep[0])
    print("\n" + "\n".join(f"{i}: {c}" for i, c in enumerate(columns)))
    for row in sweep:
        print("  ".join(f"{row[c]:6.3f}" for c in columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
