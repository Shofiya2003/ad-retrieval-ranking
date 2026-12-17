#!/usr/bin/env python3
"""Generate a synthetic raw ad corpus with DELIBERATELY seeded defects.

Why this exists: without dirty data the validator has nothing to catch and the
report is a wall of zeros. You cannot demonstrate -- or trust -- a data-quality
check you have never seen fire.

Two properties make this useful rather than just noisy:

  1. Every fatal rule in ingestion/rules.py gets representation, at a known rate.
  2. Exactly ONE defect is injected per record, so attribution is unambiguous:
     if a record was seeded as E008, the validator must report E008 for it and
     nothing else.

That second property turns the generator into a TEST ORACLE. It writes
`expected_defects.json` next to the corpus; the validator's report should match
it code for code. If the numbers disagree, either a rule is wrong or the
generator is -- and either way you want to know.

    python scripts/generate_raw_ads.py --count 50000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion import rules  # noqa: E402
from ingestion import schema  # noqa: E402
from ingestion.schema import CATEGORIES  # noqa: E402


# --- Ad copy building blocks ---------------------------------------------

# Every product carries its own features, and an ad takes all its copy from one
# product. Brands belong to a category; features never do, or a USB-C hub would
# be sold on its 40-hour battery.
CATALOG: dict[str, dict] = {
    "apparel": {
        "brands": ["Northloom", "Verda", "Atlas Thread", "Kestrel", "Maren", "Bly", "Ondra", "Halcyon"],
        "products": {
            "merino sweater": ["warm merino wool", "soft enough for bare skin", "naturally odour resistant", "fine knit for layering"],
            "linen shirt": ["breathable linen for hot days", "relaxed summer fit", "gets softer with every wash", "light enough for the beach"],
            "rain shell": ["fully waterproof with taped seams", "adjustable storm hood", "windproof and breathable", "keeps you dry in heavy rain"],
            "chino trousers": ["slim fit stretch cotton", "smart enough for the office", "wrinkle-resistant finish", "sits comfortably all day"],
            "wool coat": ["heavy wool for cold winters", "fully lined for warmth", "classic long cut", "deep inside pockets"],
            "denim jacket": ["classic rigid denim", "button front with chest pockets", "easy layer for spring", "breaks in with wear"],
            "thermal base layer": ["keeps you warm on the ski slopes", "moisture-wicking fabric", "snug fit under any jacket", "brushed inner lining"],
            "packable parka": ["insulated for freezing winters", "waterproof outer shell", "folds into its own pocket", "warm down-alternative fill"],
            "oxford shirt": ["button-down collar", "crisp cotton for work", "no-iron finish", "fits under a blazer"],
            "knit cardigan": ["cosy chunky knit", "open front with pockets", "easy layer for chilly evenings", "soft cotton blend"],
        },
    },
    "footwear": {
        "brands": ["Strider", "Panafoot", "Oakstep", "Lumen", "Trailhead", "Cobble & Co", "Rivet", "Solace"],
        "products": {
            "running shoes": ["cushioned for daily road miles", "breathable mesh upper", "wide fit available", "springy foam midsole"],
            "hiking boots": ["waterproof leather upper", "ankle support on rough ground", "grip that holds on wet rock", "built for multi-day hikes"],
            "leather loafers": ["full-grain leather", "slip-on style for the office", "cushioned insole", "resoleable construction"],
            "trail runners": ["deep lugs for muddy trails", "rock plate underfoot", "drains fast after a stream", "grippy outsole for steep hills"],
            "court sneakers": ["non-marking sole", "side support for quick turns", "made for tennis and pickleball", "reinforced toe"],
            "waterproof boots": ["sealed against rain and snow", "warm fleece lining", "rubber sole for icy pavements", "pull-on heel tab"],
            "recovery slides": ["thick soft foam", "easy on tired feet", "contoured arch support", "made for after the run"],
            "walking shoes": ["all-day comfort on your feet", "arch support for standing shifts", "lightweight and flexible", "padded heel collar"],
            "cycling shoes": ["stiff sole for power transfer", "works with clip-in pedals", "ventilated upper", "dial closure"],
            "canvas sneakers": ["classic low-top canvas", "goes with everything", "machine washable", "vulcanised rubber sole"],
        },
    },
    "electronics": {
        "brands": ["Corvid", "Nimbus Labs", "Byteform", "Aperture One", "Helix", "Quanta", "Ориго", "Pulsewave"],
        "products": {
            "noise-cancelling headphones": ["blocks out aeroplane noise", "40-hour battery", "folds flat for travel", "soft over-ear cushions"],
            "portable SSD": ["fast external backups", "up to 2 TB in your pocket", "survives a two-metre drop", "works over USB-C"],
            "mechanical keyboard": ["tactile switches for typing", "hot-swappable keys", "solid aluminium frame", "wired or wireless"],
            "4K monitor": ["27-inch ultra HD screen", "accurate colour for photo editing", "height-adjustable stand", "one cable to your laptop"],
            "wireless earbuds": ["all-day battery with the case", "secure fit for workouts", "clear calls in noisy places", "sweat resistant"],
            "USB-C hub": ["adds HDMI and card reader ports", "charges your laptop while you work", "seven ports in one", "slim aluminium body"],
            "e-reader": ["glare-free screen for reading outside", "weeks of battery life", "holds thousands of books", "warm light for night reading"],
            "smart display": ["video calls from the kitchen", "voice controlled timers and music", "shows your calendar", "doubles as a photo frame"],
            "action camera": ["mounts on a helmet or handlebars", "waterproof to 10 metres", "steady 4K video", "made to film bike rides"],
            "power bank": ["charges a phone four times", "fast charging on the go", "airline approved size", "two devices at once"],
        },
    },
    "home_kitchen": {
        "brands": ["Hearthline", "Copperfield", "Sage & Iron", "Bramble", "Tildon", "Kettleworks", "Oro", "Fennwick"],
        "products": {
            "cast iron skillet": ["pre-seasoned and naturally non-stick", "goes from stove to oven", "sears steak evenly", "lasts for generations"],
            "espresso machine": ["cafe-style espresso at home", "built-in milk frother", "heats up in 30 seconds", "15-bar pump"],
            "chef's knife": ["razor-sharp steel blade", "balanced for chopping", "lifetime sharpening included", "full tang handle"],
            "stand mixer": ["kneads bread dough for you", "large bowl for baking", "ten speeds", "tilt head for easy access"],
            "air purifier": ["removes pollen and dust", "HEPA filter for allergies", "quiet enough for a bedroom", "clears a large room"],
            "cookware set": ["non-stick pots and pans", "oven safe to 260 degrees", "works on induction", "ten pieces with lids"],
            "electric kettle": ["boils water in three minutes", "exact temperatures for tea", "shuts off automatically", "cordless pouring"],
            "food processor": ["chops vegetables in seconds", "slicing and grating discs", "makes dough and dips", "dishwasher safe bowl"],
            "dutch oven": ["enamelled cast iron", "slow cooks stews and bread", "holds heat evenly", "easy-clean interior"],
            "compost bin": ["charcoal filter stops smells", "fits on the counter", "for kitchen food scraps", "easy to empty"],
        },
    },
    "beauty": {
        "brands": ["Lumière Co", "Saltwater", "Vellum", "Orris", "Bloomkind", "Aster & Ash", "Petrichor", "Nuvella"],
        "products": {
            "vitamin C serum": ["brightens dull skin", "fades dark spots", "lightweight and fast absorbing", "antioxidant formula"],
            "daily sunscreen": ["SPF 50 with no white cast", "works under makeup", "water resistant", "fragrance free"],
            "repair shampoo": ["strengthens damaged hair", "sulphate free", "safe for coloured hair", "mends split ends"],
            "clay mask": ["draws out excess oil", "clears clogged pores", "gentle weekly face treatment", "rinses off easily"],
            "lip balm set": ["heals dry cracked lips", "beeswax and shea butter", "four natural flavours", "pocket sized"],
            "retinol cream": ["reduces fine lines and wrinkles", "anti-ageing night treatment", "gentle for beginners", "dermatologist tested"],
            "cleansing oil": ["melts away makeup", "leaves skin soft", "no residue", "gentle on eyes"],
            "beard kit": ["trimming scissors and comb", "softening beard oil included", "shapes and conditions", "gift boxed"],
            "hand cream": ["heals cracked hands", "non-greasy", "shea butter formula", "absorbs in seconds"],
            "hair treatment oil": ["tames frizz", "adds shine to dry hair", "argan oil blend", "protects from heat"],
        },
    },
    "fitness": {
        "brands": ["Ironvale", "Repset", "Cadence", "Basecamp", "Vaulter", "Grit House", "Momentum", "Kinetik"],
        "products": {
            "adjustable dumbbells": ["replaces fifteen pairs of weights", "saves space in small apartments", "changes weight with a dial", "5 to 52 lbs each"],
            "rowing machine": ["full-body cardio at home", "folds away for storage", "quiet magnetic resistance", "tracks distance and pace"],
            "yoga mat": ["non-slip surface", "extra thick for knees", "easy to wipe clean", "carry strap included"],
            "resistance band set": ["five strengths for home workouts", "fits in a drawer", "door anchor included", "gentle on joints"],
            "heart rate monitor": ["tracks your pulse while training", "accurate chest strap", "syncs to your phone", "waterproof for swimming"],
            "kettlebell pair": ["solid cast iron", "wide grip handle", "for swings and squats", "flat base"],
            "foam roller": ["eases sore muscles", "firm textured surface", "for recovery after training", "lightweight and hollow"],
            "exercise bike": ["quiet indoor cycling", "adjustable seat and bars", "magnetic resistance", "screen shows speed and calories"],
            "pull-up bar": ["fits in a doorway", "no screws needed", "padded grips", "holds 300 lbs"],
            "weight vest": ["adds load to walks and runs", "spreads weight evenly", "adjustable straps", "removable weights"],
        },
    },
    "travel": {
        "brands": ["Waypoint", "Longitude", "Carryall", "Meridian", "Roambook", "Portage", "Tessellate", "Farside"],
        "products": {
            "carry-on suitcase": ["fits overhead airline bins", "smooth spinner wheels", "hard shell", "built-in lock"],
            "travel backpack": ["opens flat like a suitcase", "40 litres for long trips", "padded laptop sleeve", "comfortable hip belt"],
            "packing cubes": ["keeps clothes organised in your bag", "set of six sizes", "mesh tops", "lightweight nylon"],
            "neck pillow": ["sleep upright on long flights", "memory foam support", "washable cover", "packs down small"],
            "universal adapter": ["plugs into sockets in 150 countries", "works in Europe, the UK and Asia", "four USB ports", "built-in fuse"],
            "weekender bag": ["right size for two nights away", "separate shoe compartment", "waxed canvas", "carry or sling it"],
            "compression sacks": ["halves the space clothes take", "no pump needed", "reusable", "waterproof seal"],
            "toiletry kit": ["hangs from any hook", "leakproof lining", "pockets for every bottle", "fits airline liquid rules"],
            "day pack": ["folds into its own pocket", "for city walks and short hikes", "water bottle pockets", "weighs under a pound"],
            "luggage scale": ["avoids overweight bag fees", "digital display", "weighs up to 50 kg", "pocket sized"],
        },
    },
    "finance": {
        "brands": ["Ledgerly", "Northbank", "Tallyhouse", "Seedplan", "Fairmark", "Abacus Row", "Vaultly", "Onward"],
        "products": {
            "high-yield savings account": ["earn more interest on savings", "no monthly fee", "no minimum balance", "open online in minutes"],
            "budgeting app": ["see where your money goes", "links to all your accounts", "set monthly spending limits", "bill reminders"],
            "tax filing service": ["find every deduction you are owed", "lower your tax bill", "file online in an hour", "expert review included"],
            "credit monitoring": ["check your credit score free", "alerts for new accounts", "identity theft protection", "monthly credit report"],
            "index fund portfolio": ["low-cost diversified investing", "automatic rebalancing", "start with $50", "built for the long term"],
            "business checking": ["free transfers for small businesses", "no minimum balance", "cards for your team", "connects to accounting software"],
            "expense tracker": ["snap a photo of any receipt", "sorts spending automatically", "exports for your accountant", "mileage logging"],
            "retirement planner": ["see when you can retire", "compares pension and savings options", "advice from real planners", "updates as you save"],
            "invoice tool": ["send invoices to clients in a minute", "get paid online", "automatic late reminders", "free templates"],
            "cash-back card": ["2% cash back on everything", "no annual fee", "rewards never expire", "instant virtual card"],
        },
    },
    "gaming": {
        "brands": ["Hexbound", "Null Signal", "Ardent Play", "Tactile", "Redshift", "Coldstart", "Overclock", "Mythos"],
        "products": {
            "wireless controller": ["works with console and PC", "drift-proof sticks", "30-hour battery", "textured grips"],
            "gaming headset": ["clear boom microphone", "surround sound for shooters", "memory foam ear cups", "works on every platform"],
            "capture card": ["records gameplay in 4K", "stream with no lag", "plugs in over USB", "works with any console"],
            "racing wheel": ["force feedback for sim racing", "pedals included", "clamps to a desk", "realistic 900-degree turn"],
            "streaming microphone": ["studio sound for live streams", "one-tap mute", "plugs in over USB", "cuts keyboard noise"],
            "gaming chair": ["adjustable lumbar support", "reclines nearly flat", "comfortable for long sessions", "padded armrests"],
            "handheld console": ["play your library anywhere", "bright 7-inch screen", "eight-hour battery", "docks to your TV"],
            "keypad": ["programmable macro keys", "one-handed layout", "wrist rest included", "per-key lighting"],
            "mousepad": ["extra large desk size", "smooth low-friction surface", "stitched edges", "rubber base stays put"],
            "gaming mouse": ["programmable side buttons", "very light at 60 grams", "accurate high-speed sensor", "braided cable"],
        },
    },
    "pet_supplies": {
        "brands": ["Barkwell", "Thistle & Paw", "Hound House", "Mewtide", "Gentle Leash", "Fernclaw", "Pawline", "Rookery"],
        "products": {
            "orthopedic dog bed": ["memory foam for older dogs", "eases stiff joints", "washable cover", "sized for large breeds"],
            "grain-free cat food": ["real chicken first ingredient", "no wheat or corn", "for sensitive stomachs", "vet formulated"],
            "automatic feeder": ["feeds your pet on a schedule", "portion control from your phone", "battery backup", "for cats and small dogs"],
            "no-pull harness": ["stops dogs pulling on the lead", "front clip", "padded chest", "reflective stitching"],
            "litter box enclosure": ["hides the litter box", "traps smells", "looks like furniture", "easy to clean inside"],
            "chew toy bundle": ["tough rubber for strong chewers", "soothes teething puppies", "six toys", "no plastic smell"],
            "pet water fountain": ["fresh running water all day", "quiet pump", "carbon filter", "encourages cats to drink"],
            "grooming kit": ["quiet clippers for nervous dogs", "brush and nail trimmer", "removes loose fur", "rechargeable"],
            "training treats": ["small soft treats", "rewards good behaviour", "only five calories each", "real beef"],
            "travel carrier": ["airline approved for cats", "mesh sides for air", "folds flat", "soft washable pad"],
        },
    },
    "food_delivery": {
        "brands": ["Sprig Box", "Marketrun", "Thyme Table", "Pantry Line", "Fork & Ferry", "Grainhouse", "Bitewise", "Cellar Door"],
        "products": {
            "weekly meal kit": ["fresh ingredients and easy recipes", "cook healthy dinners in 30 minutes", "skip any week", "vegetarian options"],
            "grocery delivery": ["fresh groceries in under an hour", "free delivery over $35", "shop your local stores", "swap items live"],
            "ready-made dinners": ["just heat and eat", "chef-cooked meals", "no prep or washing up", "high-protein choices"],
            "coffee subscription": ["freshly roasted beans every month", "pick your roast", "single-origin coffee", "pause any time"],
            "produce box": ["seasonal fruit and vegetables", "from local organic farms", "delivered weekly", "less packaging"],
            "bakery bundle": ["fresh bread and pastries", "baked that morning", "sourdough and croissants", "order by midnight"],
            "family meal plan": ["dinners for four or more", "recipes children eat", "one weekly shopping list", "save on takeaways"],
            "lunch delivery": ["hot lunches to your office", "order for the whole team", "salads and sandwiches", "arrives by noon"],
            "specialty pantry crate": ["olive oil, spices and sauces", "small-batch producers", "new flavours monthly", "great as a gift"],
            "smoothie kit": ["frozen fruit ready to blend", "vegan and dairy free", "no added sugar", "breakfast in a minute"],
        },
    },
    "education": {
        "brands": ["Cortex Academy", "Brightpath", "Studyhall", "Lumen Learn", "Foundry", "Keystone", "Parsed", "Elevate"],
        "products": {
            "data science course": ["learn Python and statistics", "analyse real datasets", "no experience needed", "portfolio project included"],
            "language program": ["speak Spanish, French or German", "live lessons with native speakers", "ten minutes a day", "for complete beginners"],
            "coding bootcamp": ["become a web developer", "twelve-week full-time program", "job support for six months", "learn JavaScript and Python"],
            "exam prep bundle": ["SAT and ACT practice tests", "raise your score", "video explanations", "study plan included"],
            "design certificate": ["learn UX and graphic design", "build a portfolio", "feedback from working designers", "part-time online"],
            "math tutoring": ["one-to-one help for your child", "algebra to calculus", "certified tutors", "homework support"],
            "public speaking workshop": ["speak with confidence", "practise presentations live", "small groups", "personal coaching"],
            "SQL intensive": ["learn to query databases", "write joins and reports", "practise on real data", "finish in two weeks"],
            "photography class": ["master your camera settings", "portrait and landscape lessons", "photo editing included", "weekly assignments"],
            "writing seminar": ["improve your essays and stories", "feedback from published authors", "weekly writing exercises", "small cohorts only"],
        },
    },
}

ADJECTIVES = ["Premium", "Everyday", "Award-winning", "Lightweight", "Handmade", "Best-selling",
              "Professional-grade", "Compact", "All-season", "Refined"]

OFFERS = ["40% Off Today", "Free Shipping This Week", "Buy One Get One", "Save $25 on Your First Order",
          "Limited Spring Release", "New Lower Price", "Try It Free for 30 Days", "Member Pricing Now Live"]

TEMPLATES = [
    "{adj} {product} from {brand} — {offer}",
    "{brand} {product}: {offer}",
    "{offer} on {adj} {product}",
    "Meet the {adj} {brand} {product}",
    "{brand} {product} — {feature}",
    "{adj} {product}, {feature}",
]


# --- Defect mix -----------------------------------------------------------
#
# Fractions of the corpus. One defect per record, so these sum to the overall
# rejection rate (~11.6%) and the validator's report should reproduce them.
DEFECT_RATES: dict[str, float] = {
    rules.E_MALFORMED_JSON: 0.003,
    rules.E_MISSING_FIELD: 0.015,
    rules.E_WRONG_TYPE: 0.008,
    rules.E_EMPTY_TEXT: 0.005,
    rules.E_HEADLINE_TOO_SHORT: 0.010,
    rules.E_TEXT_TOO_LONG: 0.008,
    rules.E_BID_NOT_NUMERIC: 0.006,
    rules.E_BID_OUT_OF_RANGE: 0.020,
    rules.E_UNKNOWN_CATEGORY: 0.010,
    rules.E_DUPLICATE_AD_ID: 0.015,
    rules.E_DUPLICATE_CONTENT: 0.010,
    rules.E_BAD_TIMESTAMP: 0.006,
}

# Cosmetic damage that the cleaner FIXES. These records are still accepted --
# they exist to prove the clean-vs-reject split is real and not theoretical.
NOISE_RATE = 0.15

# Duplicate defects need a valid earlier record to copy from, so they are never
# placed in the first few lines of the file.
MIN_DUP_INDEX = 100

# Ad ages count back from here rather than from today, so a seed always produces
# the same bytes.
AS_OF = datetime(2026, 12, 1, tzinfo=timezone.utc)


def synthetic_bid(rng: random.Random) -> float:
    """Bids cluster low with a long right tail, like real CPMs."""
    return round(min(max(rng.lognormvariate(0.9, 0.6), 0.01), 45.0), 2)


def synthetic_created_at(rng: random.Random) -> str:
    age_days = rng.random() ** 2 * 180  # skewed towards recent
    return (AS_OF - timedelta(days=age_days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def sentence(text: str) -> str:
    """Capitalise the first letter only: str.capitalize() would turn "SPF 50" into "Spf 50"."""
    return text[0].upper() + text[1:]


def build_base_record(rng: random.Random, index: int, seen_headlines: set[str]) -> dict:
    """One ad for one product: its headline and description name the same brand
    and product, and only describe features that product has."""
    category = rng.choice(sorted(CATEGORIES))
    parts = CATALOG[category]

    for _ in range(50):
        brand = rng.choice(parts["brands"])
        product = rng.choice(list(parts["products"]))
        headline_feature, *features = rng.sample(parts["products"][product], 3)
        headline = rng.choice(TEMPLATES).format(
            adj=rng.choice(ADJECTIVES),
            product=product,
            brand=brand,
            offer=rng.choice(OFFERS),
            feature=sentence(headline_feature),
        )
        if len(headline) <= schema.HEADLINE_MAX_LEN and headline not in seen_headlines:
            break
    else:  # pragma: no cover - astronomically unlikely with this catalog size
        headline = f"{brand} {product} — offer #{index}"
    seen_headlines.add(headline)

    description = (
        f"{sentence(features[0])}. "
        f"{brand} {product} for people who "
        f"{rng.choice(['shop carefully', 'hate replacing things', 'read the small print', 'want it to just work'])}. "
        f"{sentence(features[1])}. {rng.choice(OFFERS)}."
    )

    return {
        "ad_id": f"ad_{index:07d}",
        "headline": headline,
        "description": description,
        "category": category,
        "advertiser_id": f"adv_{rng.randint(1, 400):04d}",
        "bid_cpm_usd": synthetic_bid(rng),
        "created_at": synthetic_created_at(rng),
    }


# --- Defect injectors -----------------------------------------------------
# Each mutates one record in place so that exactly one rule fires.


def _repeat_past(text: str, limit: int) -> str:
    """Repeat `text` until it is comfortably past `limit` characters.

    A fixed multiplier is not good enough, and the corpus proved it: the
    shortest generated description repeated 12x lands at ~912 characters,
    under the 1000 limit, so one seeded defect was silently accepted and the
    oracle came up one short. Size the repetition from the limit instead.
    """
    unit = text + " "
    return unit * (limit // len(unit) + 2)


def inject(code: str, record: dict, rng: random.Random, source: dict | None) -> None:
    if code == rules.E_MALFORMED_JSON:
        # Written verbatim instead of being serialised -- a truncated line, the
        # classic result of a writer process dying mid-flush.
        record["__raw_line__"] = json.dumps(record)[: rng.randint(20, 60)]

    elif code == rules.E_MISSING_FIELD:
        field = rng.choice(["headline", "bid_cpm_usd", "advertiser_id", "created_at"])
        if rng.random() < 0.5:
            record.pop(field)
        else:
            record[field] = None  # present but null is just as unusable

    elif code == rules.E_WRONG_TYPE:
        field, value = rng.choice(
            [
                ("headline", ["Premium", "running", "shoes"]),
                ("category", 7),
                ("advertiser_id", {"id": 42}),
                ("created_at", 1789000000),
            ]
        )
        record[field] = value

    elif code == rules.E_EMPTY_TEXT:
        record["headline"] = rng.choice(["   ", "\t\n ", "<b></b>", "&nbsp;"])

    elif code == rules.E_HEADLINE_TOO_SHORT:
        record["headline"] = rng.choice(["Sale!", "Buy now", "50% off", "New", "Shop", "Deal"])

    elif code == rules.E_TEXT_TOO_LONG:
        if rng.random() < 0.5:
            record["headline"] = _repeat_past(record["headline"], schema.HEADLINE_MAX_LEN)
        else:
            record["description"] = _repeat_past(record["description"], schema.DESCRIPTION_MAX_LEN)

    elif code == rules.E_BID_NOT_NUMERIC:
        record["bid_cpm_usd"] = rng.choice(["N/A", "not set", "TBD", "--", "auto", ["4.25"]])

    elif code == rules.E_BID_OUT_OF_RANGE:
        record["bid_cpm_usd"] = rng.choice(
            [
                -round(rng.uniform(0.5, 9.0), 2),          # negative
                0.0,                                        # zero
                round(rng.uniform(100, 900), 0),            # cents sent as dollars
                round(rng.uniform(60, 5000), 2),            # fat-fingered
            ]
        )

    elif code == rules.E_UNKNOWN_CATEGORY:
        record["category"] = rng.choice(
            ["misc", "other", "uncategorized", "general", "sports", "toys", "automotive", ""]
        )

    elif code == rules.E_DUPLICATE_AD_ID:
        assert source is not None
        record["ad_id"] = source["ad_id"]  # own copy keeps its distinct text

    elif code == rules.E_DUPLICATE_CONTENT:
        assert source is not None
        record["headline"] = source["headline"]
        record["description"] = source["description"]

    elif code == rules.E_BAD_TIMESTAMP:
        record["created_at"] = rng.choice(
            ["14/03/2026", "yesterday", "2026-13-45T00:00:00Z", "March 14 2026", ""]
        )

    else:  # pragma: no cover
        raise ValueError(f"no injector for {code}")


def apply_noise(record: dict, rng: random.Random) -> None:
    """Damage that the cleaner repairs. The record must still be ACCEPTED."""
    choice = rng.randrange(5)
    if choice == 0:
        record["headline"] = f"<b>{record['headline']}</b>"
    elif choice == 1:
        record["headline"] = f"   {record['headline']}  \n\t "
    elif choice == 2:
        record["headline"] = record["headline"].replace(" ", "​ ", 1)
    elif choice == 3:
        record["bid_cpm_usd"] = f"${record['bid_cpm_usd']:.2f}"
    else:
        record.pop("description")


def generate(count: int, seed: int, out_path: Path) -> dict:
    rng = random.Random(seed)
    seen_headlines: set[str] = set()
    records = [build_base_record(rng, i, seen_headlines) for i in range(count)]

    # --- plan which records get which defect ------------------------------
    slots = list(range(count))
    rng.shuffle(slots)

    dup_codes = (rules.E_DUPLICATE_AD_ID, rules.E_DUPLICATE_CONTENT)
    assignment: dict[int, str] = {}

    # Duplicates are placed first because they are the only defect with a
    # position constraint (they need an earlier clean record to copy).
    for code in dup_codes:
        needed = int(count * DEFECT_RATES[code])
        taken = [i for i in slots if i >= MIN_DUP_INDEX and i not in assignment][:needed]
        for i in taken:
            assignment[i] = code

    for code, rate in DEFECT_RATES.items():
        if code in dup_codes:
            continue
        needed = int(count * rate)
        taken = [i for i in slots if i not in assignment][:needed]
        for i in taken:
            assignment[i] = code

    # Pristine records are the safe source for duplicate copying: they are
    # neither defective nor noised, so their text survives cleaning unchanged.
    noise_pool = [i for i in slots if i not in assignment]
    noise_count = int(count * NOISE_RATE)
    noised = set(noise_pool[:noise_count])
    pristine = sorted(i for i in noise_pool[noise_count:])

    # --- apply ------------------------------------------------------------
    for index, code in sorted(assignment.items()):
        source = None
        if code in dup_codes:
            cut = bisect_left(pristine, index)
            if cut == 0:
                continue  # no earlier pristine record; leave this one clean
            source = records[pristine[rng.randrange(cut)]]
        inject(code, records[index], rng, source)

    for index in noised:
        apply_noise(records[index], rng)

    # --- write ------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            raw_line = record.pop("__raw_line__", None)
            handle.write((raw_line if raw_line is not None else json.dumps(record, ensure_ascii=False)) + "\n")

    expected: dict[str, int] = {}
    for code in assignment.values():
        expected[code] = expected.get(code, 0) + 1

    return {
        "seed": seed,
        "count": count,
        "expected_rejections_by_code": dict(sorted(expected.items())),
        "expected_rejected_total": sum(expected.values()),
        "expected_accepted_total": count - sum(expected.values()),
        "noised_records": len(noised),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic raw ad corpus.")
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/raw/ads_raw.jsonl"))
    args = parser.parse_args()

    summary = generate(args.count, args.seed, args.out)

    oracle_path = args.out.parent / "expected_defects.json"
    oracle_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {summary['count']:,} raw ads -> {args.out}")
    print(f"seeded {summary['expected_rejected_total']:,} defective records "
          f"({summary['expected_rejected_total'] / summary['count']:.2%}) "
          f"and {summary['noised_records']:,} cleanable-but-valid records")
    print(f"oracle -> {oracle_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
