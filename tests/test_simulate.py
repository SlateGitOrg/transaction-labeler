import numpy as np

from transaction_labeler.rules import PAYROLL
from transaction_labeler.schema import CATEGORIES, truth_labels
from transaction_labeler.simulate import last_business_day, simulate
from transaction_labeler.vocab import SHARES


def test_size_businesses_months_and_columns(frame):
    assert len(frame) == 20_000
    assert frame["business_id"].nunique() == 400
    assert list(frame.columns) == [
        "txn_id",
        "business_id",
        "date",
        "merchant",
        "mcc",
        "amount",
        "category",
    ]
    months = frame["date"].str[:7]
    assert months.nunique() == 12
    assert months.min() == "2025-01" and months.max() == "2025-12"
    assert frame["txn_id"].tolist() == list(range(1, 20_001))


def test_category_shares_are_exact(frame):
    for name in CATEGORIES:
        assert (frame["category"] == name).sum() == round(SHARES[name] * 20_000)
    assert abs(sum(SHARES.values()) - 1.0) < 1e-12


def test_same_seed_same_data_and_other_seed_differs():
    a, b, c = simulate(3, 800, 20), simulate(3, 800, 20), simulate(4, 800, 20)
    assert a.equals(b)
    assert not a.equals(c)


def test_rows_are_in_date_order(frame):
    assert frame["date"].is_monotonic_increasing


def test_payroll_lands_on_the_fifteenth_or_last_business_day(frame):
    rows = frame[frame["category"] == "payroll"]
    for d in rows["date"].unique():
        y, m, day = map(int, d.split("-"))
        assert day == 15 or last_business_day(y, m).day == day


def test_amounts_follow_category_medians(frame):
    med = frame.groupby("category")["amount"].median()
    assert 6000 < med["payroll"] < 12000
    assert 1800 < med["rent"] < 3200
    assert med["meals"] < 40 < med["utilities"]
    assert frame["amount"].min() > 0


def test_rule_coverage_and_accuracy_spread_matches_the_design(run):
    cover = (run.L >= 0).mean(axis=0)
    true = run.true_accuracy()
    assert cover.min() >= 0.02 and cover.max() <= 0.35
    assert 0.5 <= np.nanmin(true) <= 0.56
    assert np.nanmax(true) >= 0.97
    assert 0.08 <= 1 - run.covered.mean() <= 0.14  # rows no rule covers


def test_biased_amount_rule_catches_app_subscriptions(run):
    j = run.names.index("amount_tiny_meals")
    fires = run.L[:, j] >= 0
    truth = run.truth
    software = (truth == CATEGORIES.index("software")) & fires
    meals = (truth == CATEGORIES.index("meals")) & fires
    assert software.sum() > 0.2 * meals.sum()  # many cheap subscriptions get filed as meals
    assert 0.5 < (truth[fires] == CATEGORIES.index("meals")).mean() < 0.7


def test_merchant_mcc_and_amount_are_independent_given_category(run):
    # Rules on different fields fire independently within a category.
    names = run.names
    pairs = [("prefix_processor", "mcc_primary"), ("kw_vendors_b", "amount_bands")]
    for a, b in pairs:
        fa, fb = run.L[:, names.index(a)] >= 0, run.L[:, names.index(b)] >= 0
        for c in range(len(CATEGORIES)):
            rows = run.truth == c
            if (fa & rows).sum() < 40 or (fb & rows).sum() < 40:
                continue
            joint = (fa & fb & rows).sum() / rows.sum()
            product = (fa & rows).sum() * (fb & rows).sum() / rows.sum() ** 2
            assert abs(joint - product) < 0.02, (a, b, CATEGORIES[c])


def test_recurring_rows_only_belong_to_subscription_categories(run):
    recurring = np.array([run.history.is_recurring(t) for t in run.txns])
    assert recurring.sum() > 1000
    cats = {CATEGORIES[i] for i in np.unique(truth_labels(run.df)[recurring])}
    assert cats <= {"software", "utilities", "rent"}
    assert PAYROLL not in np.unique(truth_labels(run.df)[recurring])
