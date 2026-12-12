import numpy as np
import pytest
from synth import DUPLICATE_PAIR

from transaction_labeler import evaluate as ev
from transaction_labeler.endmodel import EndModel
from transaction_labeler.pipeline import run_pipeline, score_table
from transaction_labeler.schema import N_CLASSES, read_csv, write_csv
from transaction_labeler.simulate import simulate


def test_estimated_accuracy_matches_true_accuracy_after_the_dependence_fix(run):
    est, true = run.estimated_accuracy(), run.true_accuracy()
    coverage = (run.L >= 0).mean(axis=0)
    checked = 0
    for j, name in enumerate(run.names):
        if coverage[j] >= 0.03:
            assert abs(est[j] - true[j]) < 0.05, (name, est[j], true[j])
            checked += 1
    assert checked >= 15


def test_label_model_without_the_fix_overestimates_the_duplicated_rules(run):
    j = run.names.index(DUPLICATE_PAIR[0])
    plain = run.label_model.estimated_accuracy(run.L, run.posterior)[j]
    fixed = run.estimated_accuracy()[j]
    true = run.true_accuracy()[j]
    assert plain - true > 0.05
    assert abs(fixed - true) < 0.05


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_label_model_beats_majority_vote_by_two_points(seed_runs, seed):
    r = seed_runs[seed]
    c, y = r.covered, r.truth
    mv = ev.accuracy(r.majority[c], y[c])
    plain = ev.accuracy(r.posterior.argmax(axis=1)[c], y[c])
    fixed = ev.accuracy(r.posterior_fixed.argmax(axis=1)[c], y[c])
    assert fixed >= mv + 0.02
    assert fixed >= plain + 0.02
    # before the fix the model is ahead of majority vote, but by less than the 2-point bar
    assert plain >= mv + 0.01


def test_end_model_labels_every_row_and_covers_the_uncovered_ones(run):
    uncovered = ~run.covered
    assert uncovered.sum() > 1500
    assert ev.accuracy(run.end_pred[uncovered], run.truth[uncovered]) >= 0.6
    assert run.labels.shape == (len(run.df),)
    assert run.labels.min() >= 0 and run.labels.max() < N_CLASSES
    # covered rows keep the label model's answer
    fixed = run.posterior_fixed.argmax(axis=1)
    assert (run.labels[run.covered] == fixed[run.covered]).all()


def test_end_model_trains_on_posterior_weighted_rows(run):
    n_covered = int(run.covered.sum())
    assert n_covered > 15000
    # one row per (row, class with posterior >= 0.01): more rows than the covered set, far
    # fewer than rows x classes
    kept = int((run.posterior_fixed[run.covered] >= 0.01).sum())
    assert n_covered < kept < 2 * n_covered
    assert EndModel(N_CLASSES).n_classes == N_CLASSES


def test_audit_interval_covers_the_label_models_true_accuracy(run):
    pred = run.posterior_fixed.argmax(axis=1)
    rows = np.flatnonzero(run.covered)
    truth_acc = ev.accuracy(pred[rows], run.truth[rows])
    audit = ev.audit_estimate(pred, run.truth, rows, seed=7)
    assert audit.n == 300
    assert audit.low <= truth_acc <= audit.high
    assert audit.low < audit.estimate < audit.high


def test_wilson_interval_known_values():
    low, high = ev.wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3)
    assert high == pytest.approx(0.9433, abs=1e-3)
    assert ev.wilson_interval(0, 0) == (0.0, 1.0)
    low, high = ev.wilson_interval(300, 300)
    assert high == pytest.approx(1.0, abs=1e-12) and low > 0.98


def test_audit_sample_is_seeded_and_sampled_without_replacement(run):
    pred = run.posterior_fixed.argmax(axis=1)
    rows = np.flatnonzero(run.covered)
    a = ev.audit_estimate(pred, run.truth, rows, seed=1)
    assert a == ev.audit_estimate(pred, run.truth, rows, seed=1)
    assert a != ev.audit_estimate(pred, run.truth, rows, seed=2)


def test_score_table_orders_the_strategies(run):
    table = score_table(run)
    assert len(table) == 6
    mv, lm, fixed, end_cov, end_unc, final = table
    assert mv.rows == lm.rows == fixed.rows == end_cov.rows == int(run.covered.sum())
    assert end_unc.rows == int((~run.covered).sum())
    assert final.rows == len(run.df)
    assert fixed.accuracy > lm.accuracy > mv.accuracy
    assert fixed.macro_f1 > mv.macro_f1
    assert final.accuracy > 0.85


def test_same_seed_gives_identical_posteriors():
    a = run_pipeline(simulate(5, 1500, 50), train_end_model=False)
    b = run_pipeline(simulate(5, 1500, 50), train_end_model=False)
    assert np.array_equal(a.L, b.L)
    assert np.array_equal(a.posterior_fixed, b.posterior_fixed)
    assert np.array_equal(a.posterior, b.posterior)


def test_pipeline_runs_without_hidden_labels():
    df = simulate(5, 2000, 60).drop(columns=["category"])
    r = run_pipeline(df)
    assert r.truth is None and r.true_accuracy() is None
    assert r.labels.shape == (2000,)
    with pytest.raises(ValueError):
        score_table(r)


def test_csv_round_trip_keeps_the_labels(tmp_path):
    df = simulate(6, 1500, 40)
    write_csv(df, tmp_path / "t.csv")
    back = read_csv(tmp_path / "t.csv")
    a = run_pipeline(df, train_end_model=False)
    b = run_pipeline(back, train_end_model=False)
    assert np.array_equal(a.L, b.L)


def test_read_csv_rejects_missing_columns(tmp_path):
    (tmp_path / "bad.csv").write_text("txn_id,merchant\n1,X\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_csv(tmp_path / "bad.csv")
