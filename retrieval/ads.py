"""What the ranker needs to know about each ad, looked up by vector row.

Retrieval finds ads by meaning; ranking then needs each candidate's bid,
category and advertiser. Those come back with every hit, so the serving layer
never needs its own copy of the catalogue and can't hold one that disagrees
with the vectors.

`AdStore` is the lookup. The first implementation, `BundleAdStore`, holds the
details read from the bundle's ads.jsonl at startup: they are part of the
verified bundle, so they always match the vectors. Details that change during
the day (bids, budgets) will later come from Redis, through another `AdStore`
that falls back to the bundle for anything Redis doesn't have. The servicer
only sees the interface, so that swap doesn't touch it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence


class AdDetailsError(ValueError):
    """An ad's details can't be served: a missing field or an invalid bid."""


@dataclass(frozen=True)
class AdDetails:
    bid_cpm_usd: float
    category: str  # "" when the source had none
    advertiser_id: str


@dataclass(frozen=True)
class AdText:
    """What a person reads: never used for ranking, only for showing results."""

    headline: str
    description: str  # "" when the ad has none


class AdStore(Protocol):
    def details(self, rows: Sequence[int]) -> list[AdDetails]:
        """Details for each row, in the same order."""


class BundleAdStore:
    """Details for every ad in the bundle, indexed by vector row.

    Plain lists, so a lookup is one index per field. 44k ads take a few MB."""

    def __init__(self, details: Sequence[AdDetails]) -> None:
        self._details = tuple(details)

    @classmethod
    def from_records(cls, records: Sequence[dict]) -> BundleAdStore:
        return cls([parse_details(record, row) for row, record in enumerate(records)])

    def __len__(self) -> int:
        return len(self._details)

    def details(self, rows: Sequence[int]) -> list[AdDetails]:
        return [self._details[row] for row in rows]


def parse_details(record: dict, row: int) -> AdDetails:
    """Check one ads.jsonl record has what ranking needs.

    Ingestion already validated these, but the store trusts nothing it reads,
    like the rest of the bundle loader: a missing bid would otherwise reach the
    ranker as 0 and silently bury the ad, and a negative or NaN one would break
    the sort."""
    try:
        bid = record["bid_cpm_usd"]
        category = record["category"]
        advertiser = record["advertiser_id"]
    except KeyError as err:
        raise AdDetailsError(f"row {row}: missing {err}") from err
    if isinstance(bid, bool) or not isinstance(bid, (int, float)) or not math.isfinite(bid) or bid <= 0:
        raise AdDetailsError(f"row {row}: bid_cpm_usd {bid!r}, want a positive number")
    if not isinstance(category, str):
        raise AdDetailsError(f"row {row}: category {category!r}, want a string")
    if not isinstance(advertiser, str) or not advertiser:
        raise AdDetailsError(f"row {row}: advertiser_id {advertiser!r}, want a non-empty string")
    return AdDetails(bid_cpm_usd=float(bid), category=category, advertiser_id=advertiser)


def parse_text(record: dict, row: int) -> AdText:
    """The ad's headline and description, for GetAds."""
    headline = record.get("headline")
    description = record.get("description", "")
    if not isinstance(headline, str) or not headline:
        raise AdDetailsError(f"row {row}: headline {headline!r}, want a non-empty string")
    if not isinstance(description, str):
        raise AdDetailsError(f"row {row}: description {description!r}, want a string")
    return AdText(headline=headline, description=description)
