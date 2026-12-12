import numpy as np
import pytest
from synth import random_problem

from transaction_labeler.labelmodel import LabelModel, majority_vote, symmetric_confusion


def test_two_rule_symmetric_fixture_gives_six_sevenths():
    model = LabelModel.from_accuracies(np.array([0.5, 0.5]), np.array([0.9, 0.6]))
    post = model.predict_proba(np.array([[0, 1]]))
    assert post[0, 0] == pytest.approx(6 / 7, abs=1e-12)
    assert post[0, 1] == pytest.approx(1 / 7, abs=1e-12)


def test_symmetric_confusion_rows_sum_to_one():
    theta = symmetric_confusion(np.array([0.9, 0.6]), 4)
    assert theta.shape == (2, 4, 4)
    assert np.allclose(theta.sum(axis=2), 1.0)
    assert theta[0, 2, 2] == 0.9
    assert theta[0, 2, 1] == pytest.approx(0.1 / 3)


def test_full_confusion_posterior_matches_hand_computation():
    prior = np.array([0.6, 0.4])
    theta = np.array([[[0.8, 0.2], [0.3, 0.7]], [[0.9, 0.1], [0.4, 0.6]]])
    model = LabelModel.from_confusion(prior, theta)
    post = model.predict_proba(np.array([[0, 1]]))
    # class 0: .6 * .8 * .1 = .048; class 1: .4 * .3 * .6 = .072
    assert post[0, 0] == pytest.approx(0.048 / 0.120, abs=1e-12)


def test_plain_model_ignores_abstentions():
    prior = np.array([0.6, 0.4])
    theta = np.array([[[0.8, 0.2], [0.3, 0.7]]])
    model = LabelModel.from_confusion(prior, theta)
    one_vote = model.predict_proba(np.array([[0]]))
    assert one_vote[0, 0] == pytest.approx(0.48 / 0.60, abs=1e-12)
    no_vote = model.predict_proba(np.array([[-1]]))
    assert np.allclose(no_vote[0], prior)
    # a rule that abstains everywhere changes nothing
    padded = LabelModel.from_confusion(prior, np.concatenate([theta, theta]))
    assert np.allclose(padded.predict_proba(np.array([[0, -1]])), one_vote)


def test_majority_vote_ties_and_uncovered_rows():
    L = np.array([[0, 1, -1], [2, 2, 1], [-1, -1, -1], [1, 0, -1]], dtype=np.int8)
    assert majority_vote(L, 3).tolist() == [0, 2, -1, 0]  # ties go to the lower class


@pytest.mark.parametrize("coverage", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
def test_penalised_log_likelihood_never_decreases(coverage, symmetric):
    L, *_ = random_problem(seed=3)
    model = LabelModel(3, coverage=coverage, symmetric=symmetric, tol=0, max_iter=60).fit(L)
    history = np.array(model.objective_history_)
    assert len(history) >= 10
    assert (np.diff(history) >= -1e-8).all()
    assert history[-1] > history[0]


def test_log_likelihood_does_not_decrease_on_the_shipped_rules(frame):
    from transaction_labeler.rules import apply_rules
    from transaction_labeler.schema import N_CLASSES, to_transactions

    L = apply_rules(to_transactions(frame.head(4000)))
    model = LabelModel(N_CLASSES, tol=0, max_iter=40).fit(L)
    assert (np.diff(model.objective_history_) >= -1e-7).all()


@pytest.mark.parametrize("coverage", [True, False])
def test_rule_order_does_not_change_the_fit(coverage):
    L, *_ = random_problem(seed=5)
    perm = np.array([3, 0, 5, 1, 4, 2])
    a = LabelModel(3, coverage=coverage, tol=0, max_iter=40).fit(L)
    b = LabelModel(3, coverage=coverage, tol=0, max_iter=40).fit(L[:, perm])
    assert np.allclose(b.confusion_, a.confusion_[perm], atol=1e-9)
    assert np.allclose(b.predict_proba(L[:, perm]), a.predict_proba(L), atol=1e-9)


def test_em_recovers_confusion_matrices_and_accuracy_without_labels():
    L, y, prior, theta = random_problem(seed=11, n=30000)
    model = LabelModel(3).fit(L)
    assert np.allclose(model.prior_, prior, atol=0.02)
    assert np.abs(model.confusion_ - theta).max() < 0.05
    est = LabelModel.estimated_accuracy(L, model.predict_proba(L))
    true = np.array([(L[L[:, j] >= 0, j] == y[L[:, j] >= 0]).mean() for j in range(L.shape[1])])
    assert np.abs(est - true).max() < 0.02


def test_symmetric_variant_recovers_one_accuracy_per_rule():
    rng = np.random.default_rng(2)
    n, k = 30000, 4
    acc = np.array([0.95, 0.85, 0.75, 0.65, 0.9])
    y = rng.integers(0, k, n)
    L = np.full((n, len(acc)), -1, dtype=np.int8)
    for j, a in enumerate(acc):
        fires = rng.random(n) < 0.7
        wrong = (y + rng.integers(1, k, n)) % k
        L[fires, j] = np.where(rng.random(n) < a, y, wrong)[fires]
    model = LabelModel(k, symmetric=True, coverage=False).fit(L)
    assert np.abs(model.accuracy_ - acc).max() < 0.02


def test_label_model_beats_majority_vote_when_rules_differ_in_quality():
    L, y, *_ = random_problem(seed=21, n=20000, j=7)
    covered = (L >= 0).any(axis=1)
    mv = majority_vote(L, 3)
    lm = LabelModel(3).fit(L).predict(L)
    assert (lm[covered] == y[covered]).mean() > (mv[covered] == y[covered]).mean()


def test_coverage_term_makes_a_single_class_rule_informative():
    rng = np.random.default_rng(4)
    n = 15000
    y = rng.integers(0, 2, n)
    L = np.full((n, 3), -1, dtype=np.int8)
    for j in (0, 1):  # two ordinary two-class rules
        fires = rng.random(n) < 0.5
        L[fires, j] = np.where(rng.random(n) < 0.8, y, 1 - y)[fires]
    # a rule that only ever says class 0 but fires mostly on class 0
    L[rng.random(n) < np.where(y == 0, 0.6, 0.05), 2] = 0
    row = np.array([[-1, -1, 0]])
    plain = LabelModel(2, coverage=False, max_iter=150).fit(L).predict_proba(row)[0, 0]
    covered = LabelModel(2, coverage=True, max_iter=150).fit(L).predict_proba(row)[0, 0]
    truth = 0.6 / (0.6 + 0.05)  # P(class 0 | the single-class rule fired)
    assert covered > 0.9
    assert abs(covered - truth) < abs(plain - truth) - 0.1  # the plain model cannot use the vote


def test_rows_with_no_votes_are_labelled_abstain():
    L, *_ = random_problem(seed=1, n=500)
    L[:10] = -1
    model = LabelModel(3).fit(L)
    assert (model.predict(L)[:10] == -1).all()
    assert np.allclose(model.predict_proba(L).sum(axis=1), 1.0)


def test_plain_model_is_worse_than_the_coverage_model_on_the_shipped_rules(run):
    from transaction_labeler.schema import N_CLASSES

    covered, y = run.covered, run.truth
    plain = LabelModel(N_CLASSES, coverage=False).fit(run.L).predict(run.L)
    with_coverage = run.label_model.predict(run.L)
    assert (plain[covered] == y[covered]).mean() < (
        with_coverage[covered] == y[covered]
    ).mean() - 0.05
