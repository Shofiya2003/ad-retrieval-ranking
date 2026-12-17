#!/usr/bin/env python3
"""Turn Amazon's ESCI shopping dataset into ads, plus queries with real relevance labels.

    uv run --extra data python scripts/import_esci.py --products 50000

ESCI pairs real shopping queries with real products. Each pair was labelled by
a person: Exact, Substitute, Complement or Irrelevant. Product listings are
close to what shopping ads show, and the labels say whether retrieval found the
RIGHT product, which category labels never could.

It isn't an ads corpus, so bids and ad ages are made up (seeded), and there is
no category. The brand stands in for the advertiser.

Products are sampled by QUERY, not one by one: a query is taken with every
product labelled for it. Sampling products directly would leave most queries
with most of their right answers missing from the corpus.

Only US queries from the test split are used, from ESCI's reduced version,
which leaves out queries judged easy. The train split stays untouched in case
we ever fine-tune a model on it.

The download (1.2GB) goes to a temporary directory and is deleted at the end.

Outputs:
  data/raw/ads_esci.jsonl      ads in our raw format
  data/eval/esci_queries.json  {"queries": [...], "unseen": [...]}. "unseen" are
                               real queries with none of their labelled products
                               in the corpus: what we return when we most likely
                               have nothing right.

Source: https://github.com/amazon-science/esci-data (Apache 2.0)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion import clean, schema  # noqa: E402
from ingestion.embed import compose_text, count_all_token_lengths  # noqa: E402
from ingestion.embedder import Embedder, load_embedder  # noqa: E402
from scripts.generate_raw_ads import synthetic_bid, synthetic_created_at  # noqa: E402

REPO = "milistu/amazon-esci-data"
REVISION = "385abcc98a42982605a5785943eacbb1b43c1cfa"
QUERIES_FILE = "queries/test-00000-of-00001.parquet"
# All of them: a product in both splits is stored only under train, and that is
# 22% of the products the test queries are labelled with.
PRODUCT_FILES = [f"products/test-0000{i}-of-00002.parquet" for i in range(2)] + [
    f"products/train-0000{i}-of-00004.parquet" for i in range(4)
]

# Bullet points run to thousands of characters, and the model reads 256 tokens.
# This fits nearly every ad; fit_to_model() handles the rest.
DESCRIPTION_LEN = 500

LABEL_ORDER = "ESCI"  # best first


def download(dest: Path) -> None:
    for name in [QUERIES_FILE, *PRODUCT_FILES]:
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}")
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url) as response, target.open("wb") as out:
            shutil.copyfileobj(response, out)


def shorten(text: str, limit: int) -> str:
    """Cut at a word boundary, without leaving a dangling comma or dash."""
    if len(text) <= limit:
        return text
    cut = text[: limit + 1]
    head, space, _ = cut.rpartition(" ")
    return (head if space else text[:limit]).rstrip(" ,;:-–—|/&(")


def advertiser_from_brand(brand: str | None) -> str:
    text = clean.clean_text(brand or "")[0].casefold()
    slug = re.sub(r"[^\w]+", "-", text).strip("-_")
    return f"brand_{slug}" if slug else "brand_unknown"


def product_to_ad(product: dict, rng: random.Random) -> dict | None:
    """None if the title is too short to advertise anything."""
    headline = shorten(clean.clean_text(product["product_title"] or "")[0], schema.HEADLINE_MAX_LEN)
    if len(headline) < schema.HEADLINE_MIN_LEN:
        return None
    description = clean.clean_text(product["product_description"] or "")[0]
    if not description:
        description = clean.clean_text(product["product_bullet_point"] or "")[0]
    return {
        "ad_id": f"esci_{product['product_id']}",
        "headline": headline,
        "description": shorten(description, DESCRIPTION_LEN),
        "advertiser_id": advertiser_from_brand(product["product_brand"]),
        "bid_cpm_usd": synthetic_bid(rng),
        "created_at": synthetic_created_at(rng),
    }


def pick_queries(judgements: list[dict], target: int, unseen: int, rng: random.Random):
    """Whole queries until their products reach `target`, then queries that share
    no labelled product with those. Returns ({query_id: {product_id: label}}, same)."""
    by_query: dict[int, dict[str, str]] = defaultdict(dict)
    for row in judgements:
        by_query[row["query_id"]][row["product_id"]] = row["esci_label"]
    order = sorted(by_query)
    rng.shuffle(order)

    picked, products = {}, set()
    rest = iter(order)
    for query_id in rest:
        picked[query_id] = by_query[query_id]
        products.update(by_query[query_id])
        if len(products) >= target:
            break
    left_out = {}
    for query_id in rest:
        if len(left_out) >= unseen:
            break
        if products.isdisjoint(by_query[query_id]):
            left_out[query_id] = by_query[query_id]
    return picked, left_out


def build_ads(products: list[dict], rng: random.Random) -> tuple[list[dict], dict[str, str]]:
    """Ads, and which ad each product became.

    Sellers list one item several times with identical text. The validator
    rejects repeats, and a label on a rejected ad is a right answer nobody can
    find, so repeats are merged here and their labels move to the ad we keep."""
    ads, ad_of, by_text = [], {}, {}
    for product in sorted(products, key=lambda p: p["product_id"]):
        ad = product_to_ad(product, rng)
        if ad is None:
            continue
        text = clean.content_hash(ad["headline"], ad["description"])
        if text not in by_text:
            by_text[text] = ad["ad_id"]
            ads.append(ad)
        ad_of[product["product_id"]] = by_text[text]
    return ads, ad_of


def fit_to_model(ads: list[dict], embedder: Embedder) -> int:
    """Shorten descriptions, in place, until every ad fits the model's token limit.

    Text full of symbols or non-English words can take a token per character,
    so a character limit alone can't promise a fit, and the embed stage refuses
    ads that don't. Returns how many ads were shortened."""
    shortened = set()
    todo = ads
    while todo:
        counts = count_all_token_lengths(embedder, [compose_text(ad) for ad in todo])
        todo = [ad for ad, n in zip(todo, counts) if n > embedder.max_tokens]
        for ad in todo:
            if not ad["description"]:
                raise RuntimeError(f"{ad['ad_id']}: the headline alone is over the token limit")
            shortened.add(ad["ad_id"])
            ad["description"] = shorten(ad["description"], len(ad["description"]) * 4 // 5)
    return len(shortened)


def label_ads(labels: dict[str, str], ad_of: dict[str, str]) -> dict[str, str]:
    """Labels by ad. Where merged products disagree, the better label wins."""
    out: dict[str, str] = {}
    for product_id, label in sorted(labels.items()):
        ad_id = ad_of.get(product_id)
        if ad_id is None:
            continue
        if ad_id not in out or LABEL_ORDER.index(label) < LABEL_ORDER.index(out[ad_id]):
            out[ad_id] = label
    return out


def read_source(source: Path, args, rng: random.Random):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(
        source / QUERIES_FILE,
        columns=["query_id", "query", "product_id", "product_locale", "esci_label", "small_version"],
    )
    table = table.filter(pc.and_(pc.equal(table["product_locale"], "us"), pc.equal(table["small_version"], 1)))
    judgements = table.to_pylist()
    text = {row["query_id"]: row["query"] for row in judgements}
    picked, unseen = pick_queries(judgements, args.products, args.unseen_queries, rng)

    wanted = {p for labels in picked.values() for p in labels}
    columns = ["product_id", "product_locale", "product_title", "product_description",
               "product_bullet_point", "product_brand"]
    products: dict[str, dict] = {}
    for name in PRODUCT_FILES:
        for batch in pq.ParquetFile(source / name).iter_batches(columns=columns):
            ids, locales = batch["product_id"].to_pylist(), batch["product_locale"].to_pylist()
            rows = [i for i, (p, l) in enumerate(zip(ids, locales)) if l == "us" and p in wanted]
            if not rows:
                continue
            for product in batch.take(rows).to_pylist():
                products[product["product_id"]] = product
    missing = wanted - products.keys()
    if missing:
        raise RuntimeError(f"{len(missing)} labelled products are not in the product files")
    return text, picked, unseen, list(products.values())


def run(source: Path, args) -> None:
    rng = random.Random(args.seed)
    text, picked, unseen, products = read_source(source, args, rng)
    ads, ad_of = build_ads(products, rng)
    shortened = fit_to_model(ads, load_embedder(device="cpu"))
    queries = [{"query_id": q, "query": text[q], "labels": label_ads(picked[q], ad_of)} for q in picked]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for ad in ads:
            handle.write(json.dumps(ad, ensure_ascii=False) + "\n")
    args.queries_out.parent.mkdir(parents=True, exist_ok=True)
    args.queries_out.write_text(
        json.dumps(
            {
                "source": f"{REPO}@{REVISION}",
                "seed": args.seed,
                "queries": queries,
                "unseen": [{"query_id": q, "query": text[q]} for q in unseen],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    labels = [label for q in queries for label in q["labels"].values()]
    print(f"products  {len(products):,} -> {len(ads):,} ads "
          f"({len(ad_of) - len(ads):,} repeats merged, {len(products) - len(ad_of):,} titles too short, "
          f"{shortened:,} descriptions cut to fit the model)")
    print(f"queries   {len(queries):,} with {len(labels):,} labels "
          f"({', '.join(f'{l}={labels.count(l):,}' for l in LABEL_ORDER)}), {len(unseen):,} unseen")
    print(f"wrote     {args.out}, {args.queries_out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--products", type=int, default=50_000, help="stop adding queries at this many products")
    parser.add_argument("--unseen-queries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw/ads_esci.jsonl"))
    parser.add_argument("--queries-out", type=Path, default=Path("data/eval/esci_queries.json"))
    parser.add_argument("--source-dir", type=Path, help="use files already downloaded here, and keep them")
    args = parser.parse_args()

    if args.source_dir:
        run(args.source_dir, args)
        return 0
    with tempfile.TemporaryDirectory(prefix="esci-") as tmp:
        download(Path(tmp))
        run(Path(tmp), args)
    print("deleted the downloaded ESCI files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
