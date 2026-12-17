#!/usr/bin/env python3
"""Mix the generated ads and the imported ESCI ads into one raw file.

    python scripts/mix_raw_ads.py

The two sources are interleaved at random, so neither sits in one block of the
index. Each source keeps its own order, because a seeded duplicate only counts
as one if it comes after the ad it copies.

The oracle moves with the data. The generator knows how many of its ads are
defective; the importer promises that none of its ads are. So the mix must be
rejected exactly as often as the generated part alone, and any extra rejection
is a bug in the importer that check_oracle.py will catch.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def interleave(sources: list[list[str]], rng: random.Random) -> list[str]:
    turns = [i for i, lines in enumerate(sources) for _ in lines]
    rng.shuffle(turns)
    readers = [iter(lines) for lines in sources]
    return [next(readers[i]) for i in turns]


def read_lines(path: Path) -> list[str]:
    # Not splitlines(): it also splits on characters like U+2028 inside ad text.
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generated", type=Path, default=Path("data/raw/ads_generated.jsonl"))
    parser.add_argument("--esci", type=Path, default=Path("data/raw/ads_esci.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/ads_raw.jsonl"))
    parser.add_argument("--oracle", type=Path, default=Path("data/raw/expected_defects.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    generated, esci = read_lines(args.generated), read_lines(args.esci)
    oracle = json.loads(args.oracle.read_text())
    if oracle.get("sources") is not None or oracle["count"] != len(generated):
        parser.error(f"{args.oracle} does not describe {args.generated}: run the generator again")

    lines = interleave([generated, esci], random.Random(args.seed))
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    oracle["count"] += len(esci)
    oracle["expected_accepted_total"] += len(esci)
    oracle["sources"] = {"generated": len(generated), "esci": len(esci)}
    args.oracle.write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
    print(f"mixed {len(generated):,} generated + {len(esci):,} ESCI = {len(lines):,} raw ads -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
