"""Labelling functions: registry, the shipped rules and the label matrix builder.

A rule maps a transaction plus its merchant history to a category index or ABSTAIN. Rules that
read the same field (merchant text, MCC, amount, date) use disjoint value sets, so two of them
never fire on the same row, except the planted `kw_vendors_legacy`, a copy of `kw_vendors_core`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from transaction_labeler.schema import CATEGORY_INDEX, Transaction
from transaction_labeler.simulate import last_business_day

ABSTAIN = -1

SOFTWARE = CATEGORY_INDEX["software"]
TRAVEL = CATEGORY_INDEX["travel"]
MEALS = CATEGORY_INDEX["meals"]
UTILITIES = CATEGORY_INDEX["utilities"]
PAYROLL = CATEGORY_INDEX["payroll"]
RENT = CATEGORY_INDEX["rent"]
OFFICE = CATEGORY_INDEX["office_supplies"]
OTHER = CATEGORY_INDEX["other"]

_PREFIX_RE = re.compile(r"^(SQ \*|POS |PAYPAL \*)")
_STORE_NO_RE = re.compile(r"\s+#\d+$")


def normalise_merchant(merchant: str) -> str:
    """Merchant key for history lookups: no processor prefix, no trailing store number."""
    return _STORE_NO_RE.sub("", _PREFIX_RE.sub("", merchant.upper())).strip()


class History:
    """Per-business merchant history, built once over all transactions."""

    def __init__(self, recurring_ids: frozenset[int]) -> None:
        self._recurring = recurring_ids

    @classmethod
    def build(cls, txns: Iterable[Transaction]) -> History:
        """Find monthly recurring payments: the same merchant and amount, three or more times,
        each 27-34 days after the previous one."""
        groups: dict[tuple[int, str, float], list[Transaction]] = defaultdict(list)
        for t in txns:
            groups[(t.business_id, normalise_merchant(t.merchant), t.amount)].append(t)
        recurring: set[int] = set()
        for members in groups.values():
            if len(members) < 3:
                continue
            members.sort(key=lambda t: (t.date, t.txn_id))
            run = [members[0]]
            for prev, cur in zip(members, members[1:], strict=False):
                if 27 <= (cur.date - prev.date).days <= 34:
                    run.append(cur)
                else:
                    if len(run) >= 3:
                        recurring.update(t.txn_id for t in run)
                    run = [cur]
            if len(run) >= 3:
                recurring.update(t.txn_id for t in run)
        return cls(frozenset(recurring))

    def is_recurring(self, txn: Transaction) -> bool:
        return txn.txn_id in self._recurring


def series_clusters(txns: Sequence[Transaction], history: History) -> np.ndarray:
    """Cluster id per transaction: rows of one recurring series share an id (they repeat the same
    merchant, MCC and amount, so they are not independent evidence); every other row is alone."""
    ids: dict[tuple[int, str, float], int] = {}
    out = np.empty(len(txns), dtype=np.int64)
    for i, t in enumerate(txns):
        if history.is_recurring(t):
            key = (t.business_id, normalise_merchant(t.merchant), t.amount)
            out[i] = ids.setdefault(key, len(txns) + len(ids))
        else:
            out[i] = i
    return out


RuleFn = Callable[[Transaction, History], int]


@dataclass(frozen=True)
class Rule:
    name: str
    fn: RuleFn
    doc: str

    def __call__(self, txn: Transaction, history: History) -> int:
        return self.fn(txn, history)


_REGISTRY: list[Rule] = []


def rule(fn: RuleFn) -> RuleFn:
    """Register a labelling function under its own name, in definition order."""
    name = fn.__name__
    if any(r.name == name for r in _REGISTRY):
        raise ValueError(f"duplicate rule name: {name}")
    _REGISTRY.append(Rule(name, fn, (fn.__doc__ or "").strip().splitlines()[0]))
    return fn


def registry() -> list[Rule]:
    return list(_REGISTRY)


def rule_names() -> list[str]:
    return [r.name for r in _REGISTRY]


def _keywords(table: dict[int, Sequence[str]]) -> Callable[[str], int]:
    """Whole-word, longest-first keyword matcher returning a class index or ABSTAIN."""
    lookup = {kw: cls for cls, kws in table.items() for kw in kws}
    alternatives = "|".join(re.escape(k) for k in sorted(lookup, key=lambda k: (-len(k), k)))
    pattern = re.compile(rf"(?<![A-Z0-9])({alternatives})(?![A-Z0-9])")

    def match(text: str) -> int:
        m = pattern.search(text.upper())
        return lookup[m.group(1)] if m else ABSTAIN

    return match


# --- merchant keyword rules -------------------------------------------------------------------
# Every vendor table maps keywords to several categories, so its votes carry information that
# the label model can use. The tables hold disjoint keywords, so at most one of them fires on a
# merchant, apart from a few deliberate collisions and the planted duplicate.

_CORE: dict[int, tuple[str, ...]] = {
    SOFTWARE: ("GITHUB", "SLACK", "ZOOM", "NOTION", "FIGMA", "DROPBOX", "GOOGLE"),
    TRAVEL: ("DELTA", "UNITED", "UBER"),
    MEALS: ("STARBUCKS", "CHIPOTLE", "DOORDASH"),
    UTILITIES: ("COMCAST", "VERIZON", "PG&E"),
    PAYROLL: ("GUSTO", "ADP"),
    OFFICE: ("STAPLES", "AMAZON"),
    OTHER: ("GOOGLE ADS",),
}
# The planted duplicate: the same list with two entries dropped and two added.
_LEGACY: dict[int, tuple[str, ...]] = {
    SOFTWARE: tuple(k for k in _CORE[SOFTWARE] if k != "FIGMA") + ("ZAPIER",),
    TRAVEL: tuple(k for k in _CORE[TRAVEL] if k != "UBER") + ("HYATT",),
    MEALS: _CORE[MEALS],
    UTILITIES: _CORE[UTILITIES],
    PAYROLL: _CORE[PAYROLL],
    OFFICE: _CORE[OFFICE],
    OTHER: _CORE[OTHER],
}
_VENDORS_B: dict[int, tuple[str, ...]] = {
    SOFTWARE: ("ATLASSIAN", "ADOBE", "TWILIO"),
    TRAVEL: ("SOUTHWEST", "MARRIOTT", "AMTRAK"),
    MEALS: ("MCDONALDS", "PANERA", "SUBWAY"),
    UTILITIES: ("AT&T", "CON EDISON", "SPECTRUM"),
    PAYROLL: ("PAYCHEX", "RIPPLING"),
    OFFICE: ("OFFICE DEPOT", "ULINE"),
    OTHER: ("USPS", "FEDEX"),
}
_VENDORS_C: dict[int, tuple[str, ...]] = {
    SOFTWARE: ("MICROSOFT", "QUICKBOOKS", "AWS"),
    TRAVEL: ("LYFT", "HILTON", "EXPEDIA"),
    MEALS: ("GRUBHUB", "DUNKIN"),
    UTILITIES: ("T-MOBILE", "WASTE"),
    PAYROLL: ("TRINET", "JUSTWORKS", "DEEL"),
    RENT: ("MGMT",),
    OFFICE: ("IKEA", "BEST BUY", "COSTCO"),
    OTHER: ("INSURANCE", "LEGAL"),
}
_VENDORS_D: dict[int, tuple[str, ...]] = {
    SOFTWARE: ("MAILCHIMP", "DIGITALOCEAN", "CLOUDFLARE", "LINEAR"),
    TRAVEL: ("AIRBNB", "HERTZ", "ENTERPRISE"),
    MEALS: ("SUSHI",),
    RENT: ("REALTY", "WEWORK"),
    OTHER: ("UPS STORE", "LINKEDIN"),
}
_VENDORS_E: dict[int, tuple[str, ...]] = {
    SOFTWARE: ("DATADOG", "1PASSWORD", "HEROKU", "APPLE.COM"),
    MEALS: ("BLUE BOTTLE", "PEETS"),
    PAYROLL: ("OYSTER",),
    RENT: ("REGUS",),
    OFFICE: ("TARGET", "WB MASON"),
    OTHER: ("DMV", "BANK FEE", "FACEBK"),
}
_NAME_WORDS: dict[int, tuple[str, ...]] = {
    MEALS: ("CAFE", "GRILL", "PIZZA"),
    UTILITIES: ("WATER", "ELECTRIC", "GAS CO"),
    RENT: ("PROPERTIES", "LEASING"),
}

_MATCHERS: dict[str, Callable[[str], int]] = {
    "core": _keywords(_CORE),
    "legacy": _keywords(_LEGACY),
    "b": _keywords(_VENDORS_B),
    "c": _keywords(_VENDORS_C),
    "d": _keywords(_VENDORS_D),
    "e": _keywords(_VENDORS_E),
    "words": _keywords(_NAME_WORDS),
}


@rule
def kw_vendors_core(txn: Transaction, history: History) -> int:
    """Well-known vendor names across seven categories (GOOGLE, UBER and AMAZON are ambiguous)."""
    return _MATCHERS["core"](txn.merchant)


@rule
def kw_vendors_legacy(txn: Transaction, history: History) -> int:
    """Older copy of the core vendor list: the same keywords with four edits."""
    return _MATCHERS["legacy"](txn.merchant)


@rule
def kw_vendors_b(txn: Transaction, history: History) -> int:
    """Second vendor list: SaaS, airlines, fast food, telecom, payroll and office suppliers."""
    return _MATCHERS["b"](txn.merchant)


@rule
def kw_vendors_c(txn: Transaction, history: History) -> int:
    """Third vendor list, with broad words (INSURANCE, COSTCO, AWS) that cross categories."""
    return _MATCHERS["c"](txn.merchant)


@rule
def kw_vendors_d(txn: Transaction, history: History) -> int:
    """Fourth vendor list: developer tools, rentals, coworking and postal services."""
    return _MATCHERS["d"](txn.merchant)


@rule
def kw_vendors_e(txn: Transaction, history: History) -> int:
    """Fifth vendor list: monitoring tools, coffee shops, retail, government and ad networks."""
    return _MATCHERS["e"](txn.merchant)


@rule
def kw_name_words(txn: Transaction, history: History) -> int:
    """Generic words in a name: CAFE, GRILL, PIZZA, WATER, ELECTRIC, GAS CO, PROPERTIES, LEASING."""
    return _MATCHERS["words"](txn.merchant)


@rule
def prefix_processor(txn: Transaction, history: History) -> int:
    """Payment processor prefix: SQ * to meals, POS to office supplies, PAYPAL * to software."""
    m = txn.merchant
    if m.startswith("SQ *"):
        return MEALS
    if m.startswith("POS "):
        return OFFICE
    if m.startswith("PAYPAL *"):
        return SOFTWARE
    return ABSTAIN


# --- MCC rules --------------------------------------------------------------------------------
# Five tables over disjoint MCC codes. The last two include the codes that mislead: software sold
# under electronics and network-services codes, delivery meals under the taxi code.


def _mcc_rule(table: dict[int, Sequence[int]]) -> Callable[[int], int]:
    lookup = {code: cls for cls, codes in table.items() for code in codes}

    def match(mcc: int) -> int:
        return lookup.get(mcc, ABSTAIN)

    return match


_MCC_TABLES: dict[str, Callable[[int], int]] = {
    "primary": _mcc_rule(
        {
            SOFTWARE: (7372,),
            TRAVEL: (4511,),
            MEALS: (5812,),
            UTILITIES: (4900,),
            PAYROLL: (7361,),
            RENT: (6513,),
            OFFICE: (5111,),
            OTHER: (7392,),
        }
    ),
    "secondary": _mcc_rule(
        {
            SOFTWARE: (5734,),
            TRAVEL: (3501,),
            MEALS: (5814,),
            UTILITIES: (4814,),
            PAYROLL: (8999,),
            RENT: (6552,),
            OFFICE: (5943,),
            OTHER: (7299,),
        }
    ),
    "tertiary": _mcc_rule(
        {
            SOFTWARE: (7371,),
            TRAVEL: (3007, 3058),
            MEALS: (5811,),
            UTILITIES: (4899,),
            PAYROLL: (6012,),
            OFFICE: (5712,),
            OTHER: (8111,),
        }
    ),
    "quaternary": _mcc_rule(
        {
            TRAVEL: (4121, 4722, 7011),
            MEALS: (5462,),
            UTILITIES: (4816,),
            PAYROLL: (7399,),
            OFFICE: (5732,),
            OTHER: (6300, 4215),
        }
    ),
    "quinary": _mcc_rule(
        {
            TRAVEL: (3503, 7512, 5541),
            MEALS: (5813, 5499),
            UTILITIES: (7389, 9399),
            OFFICE: (5310, 5411, 5399),
            OTHER: (5999, 7311),
            PAYROLL: (6051,),
            SOFTWARE: (4111,),
        }
    ),
}


@rule
def mcc_primary(txn: Transaction, history: History) -> int:
    """The most common MCC of each category (7372, 4511, 5812, 4900, 7361, 6513, 5111, 7392)."""
    return _MCC_TABLES["primary"](txn.mcc)


@rule
def mcc_secondary(txn: Transaction, history: History) -> int:
    """The second most common MCC of each category."""
    return _MCC_TABLES["secondary"](txn.mcc)


@rule
def mcc_tertiary(txn: Transaction, history: History) -> int:
    """Less common MCCs: software 7371, airlines, bakeries-to-restaurants, financial, legal."""
    return _MCC_TABLES["tertiary"](txn.mcc)


@rule
def mcc_quaternary(txn: Transaction, history: History) -> int:
    """Taxi, hotel, electronics and network-services MCCs, which several categories share."""
    return _MCC_TABLES["quaternary"](txn.mcc)


@rule
def mcc_quinary(txn: Transaction, history: History) -> int:
    """Catch-all MCCs: fuel, government, misc retail and advertising."""
    return _MCC_TABLES["quinary"](txn.mcc)


# --- amount, timing and history rules ---------------------------------------------------------


@rule
def amount_tiny_meals(txn: Transaction, history: History) -> int:
    """Amounts under 15 to meals (biased: app subscriptions are small too)."""
    return MEALS if txn.amount < 15 else ABSTAIN


@rule
def amount_bands(txn: Transaction, history: History) -> int:
    """400-1,200 to travel, 1,200-5,000 to rent, 5,000 and over to payroll."""
    a = txn.amount
    if a >= 5000:
        return PAYROLL
    if a >= 1200:
        return RENT
    if a >= 400:
        return TRAVEL
    return ABSTAIN


@rule
def recurring_cadence(txn: Transaction, history: History) -> int:
    """Monthly recurring payment: day 1-3 to rent, day 4-12 to software, later to utilities."""
    if not history.is_recurring(txn):
        return ABSTAIN
    day = txn.date.day
    if day <= 3:
        return RENT
    if day <= 12:
        return SOFTWARE
    return UTILITIES


@rule
def weekend_meals(txn: Transaction, history: History) -> int:
    """Saturday or Sunday to meals."""
    return MEALS if txn.date.weekday() >= 5 else ABSTAIN


@rule
def payroll_day(txn: Transaction, history: History) -> int:
    """The 15th or the last business day of the month to payroll."""
    d = txn.date
    return PAYROLL if d.day == 15 or d == last_business_day(d.year, d.month) else ABSTAIN


# --- label matrix -----------------------------------------------------------------------------


def apply_rules(
    txns: Sequence[Transaction],
    history: History | None = None,
    rules: Sequence[Rule] | None = None,
) -> np.ndarray:
    """Label matrix of shape (n, n_rules), dtype int8, -1 where a rule abstains."""
    rules = list(rules) if rules is not None else registry()
    history = history if history is not None else History.build(txns)
    matrix = np.full((len(txns), len(rules)), ABSTAIN, dtype=np.int8)
    for i, txn in enumerate(txns):
        for j, r in enumerate(rules):
            matrix[i, j] = r(txn, history)
    return matrix


def rule_stats(L: np.ndarray, names: Sequence[str] | None = None) -> pd.DataFrame:
    """Coverage, overlap and conflict per rule.

    coverage: share of rows where the rule votes.
    overlap:  share of rows where the rule votes and at least one other rule votes.
    conflict: share of rows where the rule votes and another rule votes a different class.
    """
    n, n_rules = L.shape
    names = list(names) if names is not None else rule_names()
    votes = L >= 0
    n_votes = votes.sum(axis=1)
    out = []
    for j in range(n_rules):
        mine = votes[:, j]
        others = n_votes - mine
        same = np.zeros(n, dtype=np.int64)
        for k in range(n_rules):
            if k != j:
                same += votes[:, k] & (L[:, k] == L[:, j]) & mine
        out.append(
            {
                "rule": names[j],
                "coverage": mine.mean(),
                "overlap": (mine & (others > 0)).mean(),
                "conflict": (mine & (others - same > 0)).mean(),
            }
        )
    return pd.DataFrame(out)
