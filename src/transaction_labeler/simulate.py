"""Seeded transaction generator with a hidden true category.

Given the category, the merchant name, MCC code, amount and timing are drawn independently, so
rules that read different fields are conditionally independent. The exceptions are planted on
purpose: a pair of keyword rules that share most of a list, and a biased amount rule.

Only the standard library's `random.Random` is used, so a seed gives the same data on every
platform and numpy version.
"""

from __future__ import annotations

import bisect
import calendar
import datetime as dt
import itertools
import math
import random

import pandas as pd

from transaction_labeler import vocab
from transaction_labeler.schema import CATEGORIES

YEAR = 2025
DEFAULT_N = 20_000
DEFAULT_BUSINESSES = 400

_DAYS = [dt.date(YEAR, 1, 1) + dt.timedelta(days=i) for i in range(365)]
_WEEKEND = [d for d in _DAYS if d.weekday() >= 5]
_WEEKDAY = [d for d in _DAYS if d.weekday() < 5]


def last_business_day(year: int, month: int) -> dt.date:
    day = dt.date(year, month, calendar.monthrange(year, month)[1])
    while day.weekday() >= 5:
        day -= dt.timedelta(days=1)
    return day


class _Weighted:
    """Weighted choice from a fixed list by bisecting cumulative weights."""

    def __init__(self, items: list, weights: list[float]) -> None:
        self.items = items
        self.cum = list(itertools.accumulate(weights))

    def draw(self, rng: random.Random):
        return self.items[bisect.bisect(self.cum, rng.random() * self.cum[-1])]


def _split_counts(total: int, shares: list[float]) -> list[int]:
    """Largest-remainder rounding so the category counts add up to exactly `total`."""
    raw = [s * total for s in shares]
    counts = [math.floor(r) for r in raw]
    order = sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


class _Sampler:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self._head = {
            c: _Weighted([n for n, _ in vocab.HEAD[c]], [w for _, w in vocab.HEAD[c]])
            for c in CATEGORIES
        }
        self._mcc = {
            c: _Weighted([m for m, _ in vocab.MCC[c]], [w for _, w in vocab.MCC[c]])
            for c in CATEGORIES
        }
        self._prefix = {
            c: _Weighted(list(vocab.PREFIXES), list(vocab.P_PREFIX[c])) for c in CATEGORIES
        }

    def favourites(self, category: str) -> list[str]:
        """Up to three distinct head merchants this business keeps coming back to."""
        chosen: list[str] = []
        for _ in range(20):
            name = self._head[category].draw(self.rng)
            if name not in chosen:
                chosen.append(name)
            if len(chosen) == 3:
                break
        return chosen

    def merchant(self, category: str, favourites: list[str]) -> str:
        rng = self.rng
        u = rng.random()
        if u < vocab.P_TAIL[category]:
            name = f"{rng.choice(vocab.SURNAMES)} {rng.choice(vocab.TAIL[category])}"
        elif u < vocab.P_TAIL[category] + vocab.P_GENERIC:
            name = rng.choice(vocab.GENERIC_NAMES)
        elif rng.random() < vocab.P_FAVOURITE:
            name = rng.choice(favourites)
        else:
            name = self._head[category].draw(rng)
        if rng.random() < vocab.P_TYPO and len(name) > 4:
            cut = rng.randrange(1, len(name) - 1)
            name = name[:cut] + name[cut + 1 :]
        v = rng.random()
        if v < 0.25:
            name += f" #{rng.randrange(100, 9999)}"
        elif v < 0.40:
            name += f" {rng.choice(vocab.CITIES)}"
        return self._prefix[category].draw(rng) + name

    def mcc(self, category: str) -> int:
        if self.rng.random() < vocab.P_MCC_UNLISTED:
            return self.rng.choice(vocab.UNLISTED_MCC)
        return self._mcc[category].draw(self.rng)

    def amount(self, category: str) -> float:
        median, sigma = vocab.AMOUNT[category]
        if category == "software" and self.rng.random() < vocab.APP_SUBSCRIPTION[0]:
            median, sigma = vocab.APP_SUBSCRIPTION[1]
        return round(self.rng.lognormvariate(math.log(median), sigma), 2)

    def date(self, category: str) -> dt.date:
        rng = self.rng
        if category == "payroll":
            month = rng.randrange(1, 13)
            return (
                dt.date(YEAR, month, 15) if rng.random() < 0.5 else last_business_day(YEAR, month)
            )
        pool = _WEEKEND if rng.random() < vocab.P_WEEKEND[category] else _WEEKDAY
        return rng.choice(pool)

    def series_day(self, category: str) -> int:
        days, weights = vocab.DAY_CHOICES[category]
        if weights is None:
            return self.rng.choice(days)
        return _Weighted(days, weights).draw(self.rng)


def _rows_for(sampler: _Sampler, category: str, n: int, favourites: list[str]) -> list[tuple]:
    rng = sampler.rng
    rows: list[tuple] = []  # (date, merchant, mcc, amount)
    remaining = n
    p_rec = vocab.P_RECURRING.get(category, 0.0)
    while remaining > 0:
        if remaining >= 3 and rng.random() < p_rec:
            length = min(remaining, rng.randrange(3, 7))
            merchant = sampler.merchant(category, favourites)
            mcc = sampler.mcc(category)
            amount = sampler.amount(category)
            day = sampler.series_day(category)
            start = rng.randrange(1, 12 - length + 2)
            for k in range(length):
                rows.append((dt.date(YEAR, start + k, day), merchant, mcc, amount))
            remaining -= length
        else:
            rows.append(
                (
                    sampler.date(category),
                    sampler.merchant(category, favourites),
                    sampler.mcc(category),
                    sampler.amount(category),
                )
            )
            remaining -= 1
    return rows


def simulate(
    seed: int = 7, n_transactions: int = DEFAULT_N, n_businesses: int = DEFAULT_BUSINESSES
) -> pd.DataFrame:
    """Simulate `n_transactions` rows for `n_businesses` businesses over calendar year 2025."""
    rng = random.Random(seed)
    sampler = _Sampler(rng)
    totals = _split_counts(n_transactions, [vocab.SHARES[c] for c in CATEGORIES])
    business = _Weighted(
        list(range(n_businesses)), [rng.lognormvariate(0.0, 0.5) for _ in range(n_businesses)]
    )

    favourites = [{c: sampler.favourites(c) for c in CATEGORIES} for _ in range(n_businesses)]
    per_business = [[0] * len(CATEGORIES) for _ in range(n_businesses)]
    for ci, total in enumerate(totals):
        for _ in range(total):
            per_business[business.draw(rng)][ci] += 1

    records: list[tuple] = []
    for b in range(n_businesses):
        for ci, category in enumerate(CATEGORIES):
            n = per_business[b][ci]
            if n == 0:
                continue
            for date, merchant, mcc, amount in _rows_for(
                sampler, category, n, favourites[b][category]
            ):
                records.append((date, b + 1, merchant, mcc, amount, category))

    # Stable, total order: date, business, then generation order.
    order = sorted(range(len(records)), key=lambda i: (records[i][0], records[i][1], i))
    return pd.DataFrame(
        {
            "txn_id": range(1, len(records) + 1),
            "business_id": [records[i][1] for i in order],
            "date": [records[i][0].isoformat() for i in order],
            "merchant": [records[i][2] for i in order],
            "mcc": [records[i][3] for i in order],
            "amount": [records[i][4] for i in order],
            "category": [records[i][5] for i in order],
        }
    )
