"""The scripts that build the raw corpus: generated ads, ESCI import, the mix."""

import random

from ingestion import rules, schema, validate
from scripts import generate_raw_ads as gen
from scripts import import_esci as esci
from scripts.mix_raw_ads import interleave


def test_generated_ad_is_about_one_product():
    """The generator once picked the headline's product and the description's
    separately, so 87% of ads advertised two different things."""
    rng = random.Random(1)
    seen = set()
    for i in range(500):
        ad = gen.build_base_record(rng, i, seen)
        products = gen.CATALOG[ad["category"]]["products"]
        in_headline = {p for p in products if p in ad["headline"]}
        in_description = {p for p in products if f" {p} for people who " in ad["description"]}
        assert len(in_description) == 1
        assert in_description <= in_headline


def test_every_product_has_enough_features_for_an_ad():
    for parts in gen.CATALOG.values():
        for features in parts["products"].values():
            assert len(set(features)) >= 3


def product(pid="B1", **overrides):
    return {
        "product_id": pid,
        "product_title": "Columbia Men's Fleece Jacket",
        "product_description": "<b>Warm</b> fleece.",
        "product_bullet_point": "Bullet one\nBullet two",
        "product_brand": "Columbia",
        **overrides,
    }


def test_product_becomes_an_ad_the_validator_accepts():
    ad = esci.product_to_ad(product(), random.Random(1))
    assert ad["headline"] == "Columbia Men's Fleece Jacket"
    assert ad["description"] == "Warm fleece."
    assert ad["advertiser_id"] == "brand_columbia"
    record, _ = validate.validate_record(ad, rules.Deduplicator())
    assert record is not None and record.category == ""


def test_bullets_stand_in_for_a_missing_description():
    ad = esci.product_to_ad(product(product_description=None), random.Random(1))
    assert ad["description"] == "Bullet one Bullet two"


def test_long_titles_are_cut_at_a_word():
    ad = esci.product_to_ad(product(product_title="waterproof jacket, " * 20), random.Random(1))
    assert len(ad["headline"]) <= schema.HEADLINE_MAX_LEN
    assert ad["headline"].endswith(("waterproof", "jacket"))


def test_repeated_listings_merge_and_keep_the_best_label():
    ads, ad_of = esci.build_ads([product("B1"), product("B2"), product("B3", product_title="Nope")], random.Random(1))
    assert [ad["ad_id"] for ad in ads] == ["esci_B1"]
    assert ad_of == {"B1": "esci_B1", "B2": "esci_B1"}
    assert esci.label_ads({"B1": "I", "B2": "E", "B3": "E"}, ad_of) == {"esci_B1": "E"}


def test_descriptions_are_cut_until_the_ad_fits(fake_embedder):
    # The fake model counts words and allows 16 tokens.
    ads = [
        {"ad_id": "a", "headline": "Warm fleece jacket", "description": "word " * 40},
        {"ad_id": "b", "headline": "Warm fleece jacket", "description": "short"},
    ]
    assert esci.fit_to_model(ads, fake_embedder) == 1
    assert max(fake_embedder.count_tokens([f"{ad['headline']}. {ad['description']}" for ad in ads])) <= 16
    assert ads[0]["description"] and ads[1]["description"] == "short"


def test_queries_are_sampled_whole_and_unseen_ones_share_nothing():
    rows = [{"query_id": q, "product_id": f"p{q}-{i}", "esci_label": "E"} for q in range(50) for i in range(10)]
    rows += [{"query_id": q, "product_id": "shared", "esci_label": "I"} for q in range(0, 50, 2)]
    picked, unseen = esci.pick_queries(rows, 100, 10, random.Random(1))
    products = {p for labels in picked.values() for p in labels}
    assert len(products) >= 100
    assert all(len(labels) >= 10 for labels in picked.values())
    assert unseen and all(products.isdisjoint(labels) for labels in unseen.values())


def test_mix_keeps_each_source_in_order():
    a, b = [f"a{i}" for i in range(100)], [f"b{i}" for i in range(300)]
    mixed = interleave([a, b], random.Random(1))
    assert [x for x in mixed if x[0] == "a"] == a
    assert [x for x in mixed if x[0] == "b"] == b
    assert mixed != a + b
