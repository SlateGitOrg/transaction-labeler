import numpy as np
from synth import DUPLICATE_PAIR, random_problem

from transaction_labeler.dependence import (
    collapse_rules,
    echo_score,
    fit_with_dependence_fix,
    flag_pairs,
    pairwise_dependence,
)
from transaction_labeler.labelmodel import LabelModel


def with_duplicate(seed=7, n=6000):
    L, y, *_ = random_problem(seed=seed, n=n, j=5, coverage=(0.5, 0.9))
    rng = np.random.default_rng(seed)
    copy = np.where(rng.random(n) < 0.9, L[:, 0], rng.integers(0, 3, n)).astype(np.int8)
    copy[L[:, 0] < 0] = -1  # column 5 copies column 0 on 90% of its votes
    return np.concatenate([L, copy[:, None]], axis=1), y


def test_copied_rule_is_flagged_and_stands_out_from_its_echoes():
    L, _ = with_duplicate()
    model = LabelModel(3).fit(L)
    flagged = flag_pairs(pairwise_dependence(L, model))
    pairs = [(s.a, s.b) for s in flagged]
    assert (0, 5) in pairs
    scores = {(s.a, s.b): echo_score(L, model, s.a, s.b) for s in flagged}
    assert max(scores, key=scores.get) == (0, 5)
    assert scores[(0, 5)] > 2 * sorted(scores.values())[-2]


def test_iterative_fix_collapses_only_the_copy():
    L, y = with_duplicate()
    fit = fit_with_dependence_fix(L, 3)
    assert [(s.a, s.b) for s in fit.flagged] == [(0, 5)]
    assert fit.groups == [[0, 5], [1], [2], [3], [4]]
    assert fit.collapsed.shape == (L.shape[0], 5)
    covered = (L >= 0).any(axis=1)
    before = (fit.initial.predict(L)[covered] == y[covered]).mean()
    after = (fit.posterior.argmax(axis=1)[covered] == y[covered]).mean()
    assert after >= before


def test_no_flags_when_rules_are_conditionally_independent():
    L, *_ = random_problem(seed=9, n=8000, j=6, coverage=(0.5, 0.9))
    fit = fit_with_dependence_fix(L, 3)
    assert fit.flagged == []
    assert fit.groups == [[j] for j in range(6)]
    assert fit.n_rounds == 0


def test_pairs_with_little_overlap_are_skipped():
    L = np.full((200, 2), -1, dtype=np.int8)
    L[:20, 0] = 0
    L[10:30, 1] = 0
    model = LabelModel.from_confusion(np.array([0.5, 0.5]), np.full((2, 2, 2), 0.5))
    assert pairwise_dependence(L, model, min_overlap=30) == []
    assert len(pairwise_dependence(L, model, min_overlap=5)) == 1


def test_collapse_takes_the_first_vote_in_group_order():
    L = np.array([[-1, 2, 0], [1, 1, -1], [-1, -1, -1], [0, -1, 2]], dtype=np.int8)
    out = collapse_rules(L, [[0, 1], [2]])
    assert out.tolist() == [[2, 0], [1, -1], [-1, -1], [0, 2]]


def test_series_clusters_shrink_the_z_score_of_repeated_rows():
    rng = np.random.default_rng(0)
    base, repeats = 700, 5
    y = rng.integers(0, 3, base)

    def noisy(acc):
        return np.where(rng.random(base) < acc, y, rng.integers(0, 3, base))

    first = noisy(0.7)
    twin = np.where(rng.random(base) < 0.6, first, noisy(0.7))  # shares 60% of its votes
    cols = np.stack([first, noisy(0.7), twin, noisy(0.7), noisy(0.8)], axis=1)
    L = np.repeat(cols, repeats, axis=0).astype(np.int8)
    clusters = np.repeat(np.arange(base), repeats)
    model = LabelModel(3, coverage=False).fit(L)
    z = {(s.a, s.b): s.z for s in pairwise_dependence(L, model)}
    robust = {(s.a, s.b): s.z for s in pairwise_dependence(L, model, clusters=clusters)}
    assert z[(0, 2)] > 4
    assert robust[(0, 2)] < z[(0, 2)] / 1.8  # about z / sqrt(5)


def test_planted_duplicate_is_flagged_on_the_shipped_rules(run):
    names = run.names
    pairs = [(names[s.a], names[s.b]) for s in run.dependence.flagged]
    assert DUPLICATE_PAIR in pairs
    assert len(pairs) <= 2  # the duplicate plus at most one other pair
    top = max(run.dependence.initial_stats, key=lambda s: s.z)
    assert (names[top.a], names[top.b]) == DUPLICATE_PAIR


def test_collapsing_the_duplicate_helps_where_it_conflicts_with_the_strongest_rule(run):
    names = run.names
    a, b = (names.index(n) for n in DUPLICATE_PAIR)
    est = run.estimated_accuracy()
    pair = run.L[:, a] >= 0
    overlap = ((run.L >= 0) & pair[:, None]).sum(axis=0)
    strongest = max(
        (j for j in range(len(names)) if j not in (a, b) and overlap[j] >= 300),
        key=lambda j: est[j],
    )
    L, y = run.L, run.truth
    pair_votes = (L[:, a] >= 0) & (L[:, a] == L[:, b])
    conflict = pair_votes & (L[:, strongest] >= 0) & (L[:, strongest] != L[:, a])
    assert conflict.sum() > 40
    before = (run.posterior.argmax(axis=1)[conflict] == y[conflict]).mean()
    after = (run.posterior_fixed.argmax(axis=1)[conflict] == y[conflict]).mean()
    assert after > before + 0.05
    covered = run.covered
    assert (run.posterior_fixed.argmax(axis=1)[covered] == y[covered]).mean() > (
        run.posterior.argmax(axis=1)[covered] == y[covered]
    ).mean() + 0.05
