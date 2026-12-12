import datetime as dt

import numpy as np

from transaction_labeler import rules as R
from transaction_labeler.rules import ABSTAIN, History, apply_rules, rule_names, rule_stats
from transaction_labeler.schema import CATEGORY_INDEX, Transaction, to_transactions

D = dt.date
MEALS, OFFICE = CATEGORY_INDEX["meals"], CATEGORY_INDEX["office_supplies"]


def txn(i, merchant, mcc, amount, date, business=1):
    return Transaction(i, business, date, merchant, mcc, amount)


FIXTURE = [
    txn(1, "SQ *BLUE BOTTLE", 5814, 4.75, D(2025, 3, 1)),  # Saturday
    txn(2, "GITHUB INC", 7372, 21.00, D(2025, 3, 4)),
    txn(3, "DELTA AIR LINES", 4511, 412.30, D(2025, 3, 10)),
    txn(4, "COMCAST BUSINESS", 4900, 129.99, D(2025, 3, 15)),  # Saturday, the 15th
    txn(5, "STAPLES #1204", 5111, 58.20, D(2025, 3, 17)),
    txn(6, "MAIN ST REALTY", 6513, 2400.00, D(2025, 3, 3)),
    txn(7, "GUSTO", 7361, 8123.45, D(2025, 3, 31)),  # last business day
    txn(8, "SMITH CONSULTING", 7299, 96.10, D(2025, 3, 22)),  # Saturday
    txn(9, "ACME TRADING", 5200, 33.00, D(2025, 3, 12)),  # nothing fires
    txn(10, "POS OFFICE DEPOT", 5943, 76.00, D(2025, 3, 18)),
]


def label_matrix():
    return apply_rules(FIXTURE, History.build(FIXTURE))


def column(name):
    return label_matrix()[:, rule_names().index(name)]


def test_there_are_eighteen_uniquely_named_rules():
    names = rule_names()
    assert len(names) == 18
    assert len(set(names)) == 18


def test_label_matrix_shape_dtype_and_abstain_value(frame):
    txns = to_transactions(frame.head(300))
    L = apply_rules(txns)
    assert L.shape == (300, 18)
    assert L.dtype == np.int8
    assert L.min() == ABSTAIN == -1
    assert L.max() < len(CATEGORY_INDEX)


def test_blue_bottle_fixture_triggers_the_meals_keyword_rule():
    row = apply_rules(FIXTURE[:1], History.build(FIXTURE[:1]))[0]
    names = rule_names()
    assert row[names.index("kw_vendors_e")] == MEALS
    assert row[names.index("prefix_processor")] == MEALS
    assert row[names.index("amount_tiny_meals")] == MEALS


def test_per_rule_coverage_on_ten_row_fixture_matches_hand_counts():
    L = label_matrix()
    coverage = dict(zip(rule_names(), (L >= 0).sum(axis=0), strict=True))
    # hand counts: see FIXTURE
    assert coverage["kw_vendors_core"] == 5  # GITHUB, DELTA, COMCAST, STAPLES, GUSTO
    assert coverage["kw_vendors_legacy"] == 5
    assert coverage["kw_vendors_b"] == 1  # OFFICE DEPOT
    assert coverage["kw_vendors_c"] == 0
    assert coverage["kw_vendors_d"] == 1  # REALTY
    assert coverage["kw_vendors_e"] == 1  # BLUE BOTTLE
    assert coverage["kw_name_words"] == 0
    assert coverage["prefix_processor"] == 2  # SQ *, POS
    assert coverage["mcc_primary"] == 6
    assert coverage["mcc_secondary"] == 3
    assert coverage["mcc_tertiary"] == 0
    assert coverage["amount_tiny_meals"] == 1
    assert coverage["amount_bands"] == 3  # 412.30, 2400.00, 8123.45
    assert coverage["recurring_cadence"] == 0
    assert coverage["weekend_meals"] == 3
    assert coverage["payroll_day"] == 2  # the 15th and the last business day
    assert not (L[8] >= 0).any()  # ACME TRADING: every rule abstains


def test_rule_stats_coverage_overlap_conflict_by_hand():
    L = np.array([[0, 0, -1], [0, 1, -1], [-1, -1, -1], [2, -1, -1]], dtype=np.int8)
    stats = rule_stats(L, ["a", "b", "c"]).set_index("rule")
    assert stats.loc["a", "coverage"] == 0.75
    assert stats.loc["a", "overlap"] == 0.5  # rows 0 and 1 have another voter
    assert stats.loc["a", "conflict"] == 0.25  # only row 1 disagrees
    assert stats.loc["b", "coverage"] == 0.5
    assert stats.loc["b", "conflict"] == 0.25
    assert stats.loc["c", "coverage"] == 0.0


def test_recurring_detector_needs_three_monthly_same_amount_payments():
    monthly = [
        txn(i, "ADOBE CREATIVE", 7372, 52.99, D(2025, m, 9)) for i, m in enumerate(range(1, 5))
    ]
    other_amount = txn(10, "ADOBE CREATIVE", 7372, 60.00, D(2025, 5, 9))
    two_only = [
        txn(20, "SLACK", 7372, 8.0, D(2025, 1, 5)),
        txn(21, "SLACK", 7372, 8.0, D(2025, 2, 5)),
    ]
    weekly = [
        txn(30 + i, "ZOOM.US", 7372, 15.0, D(2025, 1, 1) + dt.timedelta(days=7 * i))
        for i in range(4)
    ]
    other_business = txn(40, "ADOBE CREATIVE", 7372, 52.99, D(2025, 6, 9), business=2)
    allt = monthly + [other_amount, other_business] + two_only + weekly
    h = History.build(allt)
    assert all(h.is_recurring(t) for t in monthly)
    assert not h.is_recurring(other_amount)
    assert not h.is_recurring(other_business)
    assert not any(h.is_recurring(t) for t in two_only)
    assert not any(h.is_recurring(t) for t in weekly)


def test_recurring_cadence_votes_by_day_of_month():
    def series(day, business):
        return [
            txn(business * 10 + m, "VENDOR X", 5200, 99.0, D(2025, m, day), business=business)
            for m in (1, 2, 3)
        ]

    allt = series(2, 1) + series(9, 2) + series(20, 3)
    h = History.build(allt)
    votes = {t.date.day: R.recurring_cadence(t, h) for t in allt}
    assert votes[2] == CATEGORY_INDEX["rent"]
    assert votes[9] == CATEGORY_INDEX["software"]
    assert votes[20] == CATEGORY_INDEX["utilities"]


def test_payroll_day_is_the_fifteenth_or_last_business_day():
    h = History.build([])

    def vote(y, m, d):
        return R.payroll_day(txn(1, "X", 5200, 1.0, D(y, m, d)), h)

    payroll = CATEGORY_INDEX["payroll"]
    assert vote(2025, 3, 15) == payroll
    assert vote(2025, 3, 31) == payroll  # Monday
    assert vote(2025, 5, 30) == payroll  # May 31 is a Saturday
    assert vote(2025, 5, 31) == ABSTAIN
    assert vote(2025, 6, 13) == ABSTAIN


def test_keywords_match_whole_words_and_ambiguous_names_vote_wrong():
    h = History.build([])
    c = CATEGORY_INDEX

    def vote(rule, merchant):
        return rule(txn(1, merchant, 5200, 50.0, D(2025, 3, 5)), h)

    assert vote(R.kw_vendors_core, "GOOGLE WORKSPACE") == c["software"]
    assert vote(R.kw_vendors_core, "GOOGLE ADS") == c["other"]  # longest keyword wins
    assert vote(R.kw_vendors_core, "UBER EATS") == c["travel"]  # the planted ambiguity
    assert vote(R.kw_vendors_core, "SQ *DELTAFORCE") == ABSTAIN  # not a whole word
    assert vote(R.kw_vendors_core, "delta air lines") == c["travel"]  # case-insensitive


def test_mcc_tables_use_disjoint_codes():
    seen: dict[int, str] = {}
    for name, table in R._MCC_TABLES.items():
        for code in range(10_000):
            if table(code) != ABSTAIN:
                assert code not in seen, f"MCC {code} is in {seen[code]} and {name}"
                seen[code] = name


def test_vendor_tables_share_keywords_only_between_core_and_legacy():
    tables = {
        "core": R._CORE,
        "legacy": R._LEGACY,
        "b": R._VENDORS_B,
        "c": R._VENDORS_C,
        "d": R._VENDORS_D,
        "e": R._VENDORS_E,
        "words": R._NAME_WORDS,
    }
    owner: dict[str, str] = {}
    for name, table in tables.items():
        for keywords in table.values():
            for kw in keywords:
                if kw in owner:
                    assert {owner[kw], name} == {"core", "legacy"}, kw
                owner.setdefault(kw, name)
    shared = set(sum(R._CORE.values(), ())) & set(sum(R._LEGACY.values(), ()))
    assert len(shared) >= 0.8 * len(set(sum(R._CORE.values(), ())))
