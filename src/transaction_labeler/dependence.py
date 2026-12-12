"""Conditional-dependence check between rule pairs, and the refit that collapses flagged pairs.

Under the label model's assumption, two rules are independent given the true class. For a pair
that both vote on n rows we compare

    observed agreement   sum_i [vote_i(a) == vote_i(b)]
    expected agreement   sum_i sum_c post_i(c) * sum_l theta_a[c, l] * theta_b[c, l]

where post_i is the class posterior from every other rule, and a z-score from the Bernoulli
variance of each row's expected agreement.
A rule that copies another one agrees far more often than independence allows, so its z is large.
Only positive excess (more agreement than expected) is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from transaction_labeler.labelmodel import LabelModel, _logsumexp

Z_THRESHOLD = 3.0
MIN_OVERLAP = 30


@dataclass(frozen=True)
class PairStat:
    a: int
    b: int
    n_overlap: int
    observed: float  # observed agreement rate on the overlap
    expected: float  # agreement rate expected under conditional independence
    z: float


def pairwise_dependence(
    L: np.ndarray,
    model: LabelModel,
    *,
    min_overlap: int = MIN_OVERLAP,
    clusters: np.ndarray | None = None,
) -> list[PairStat]:
    """z-score of excess agreement for every rule pair with at least `min_overlap` shared rows.

    The class posterior of each overlap row is computed without the two rules' votes (their
    firing still counts when the model models coverage), so the expected agreement does not
    depend on the votes it is compared with. Rows that share a cluster id (a recurring series)
    repeat the same evidence, so the variance is the larger of the Bernoulli variance and the
    variance of residuals summed within clusters.
    """
    assert model.confusion_ is not None
    theta = model.confusion_
    log_theta = np.log(theta)
    joint = model.log_joint(L)
    votes = L >= 0
    stats: list[PairStat] = []
    for a in range(L.shape[1]):
        for b in range(a + 1, L.shape[1]):
            rows = np.flatnonzero(votes[:, a] & votes[:, b])
            if rows.size < min_overlap:
                continue
            agree = L[rows, a] == L[rows, b]
            reduced = joint[rows] - log_theta[a][:, L[rows, a]].T - log_theta[b][:, L[rows, b]].T
            post = np.exp(reduced - _logsumexp(reduced))
            q = (theta[a] * theta[b]).sum(axis=1)  # P(agree | class), per class
            p = post @ q  # P(agree | the other rules), per row
            variance = float((p * (1.0 - p)).sum())
            if clusters is not None:
                _, inverse = np.unique(clusters[rows], return_inverse=True)
                residual = np.bincount(inverse, weights=agree - p)
                variance = max(variance, float((residual**2).sum()))
            z = float((agree.sum() - p.sum()) / np.sqrt(variance)) if variance > 0 else 0.0
            stats.append(PairStat(a, b, int(rows.size), float(agree.mean()), float(p.mean()), z))
    return stats


def echo_score(
    L: np.ndarray,
    model: LabelModel,
    a: int,
    b: int,
    *,
    clusters: np.ndarray | None = None,
) -> float:
    """How far rules a and b agree beyond what their own accuracy allows, with each rule's
    confusion matrix re-estimated from posteriors that use neither rule.

    The fitted matrices of a rule that has a twin are inflated (the twin vouches for it), and
    that inflation makes every other pair look dependent too. Re-estimating without the pair
    removes the echo, so the true pair stands out. The estimates are attenuated by posterior
    uncertainty, which makes this score too large in absolute terms: it ranks flagged pairs but
    is not compared with the z threshold.
    """
    assert model.confusion_ is not None
    k, alpha = model.n_classes, model.alpha
    log_theta = np.log(model.confusion_)
    votes = L >= 0
    rows = np.flatnonzero(votes[:, a] | votes[:, b])
    reduced = model.log_joint(L[rows])
    for rule in (a, b):
        has = votes[rows, rule]
        reduced[has] -= log_theta[rule][:, L[rows[has], rule]].T
    post = np.exp(reduced - _logsumexp(reduced))
    theta = []
    for rule in (a, b):
        counts = np.full((k, k), alpha)
        for label in range(k):
            counts[:, label] += post[votes[rows, rule] & (L[rows, rule] == label)].sum(axis=0)
        theta.append(counts / counts.sum(axis=1, keepdims=True))
    q = (theta[0] * theta[1]).sum(axis=1)
    both = np.flatnonzero(votes[rows, a] & votes[rows, b])
    agree = L[rows[both], a] == L[rows[both], b]
    p = post[both] @ q
    variance = float((p * (1.0 - p)).sum())
    if clusters is not None:
        _, inverse = np.unique(clusters[rows[both]], return_inverse=True)
        variance = max(variance, float((np.bincount(inverse, weights=agree - p) ** 2).sum()))
    return float((agree.sum() - p.sum()) / np.sqrt(variance)) if variance > 0 else 0.0


def flag_pairs(stats: list[PairStat], z_threshold: float = Z_THRESHOLD) -> list[PairStat]:
    """Pairs whose agreement exceeds independence by more than `z_threshold` standard errors,
    most dependent first."""
    flagged = [s for s in stats if s.z > z_threshold]
    return sorted(flagged, key=lambda s: (-s.z, s.a, s.b))


def collapse_rules(L: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """One column per group: the first non-abstaining vote among the group's rules, in order."""
    out = np.full((L.shape[0], len(groups)), -1, dtype=L.dtype)
    for g, members in enumerate(groups):
        for j in members:
            fill = (out[:, g] < 0) & (L[:, j] >= 0)
            out[fill, g] = L[fill, j]
    return out


@dataclass
class DependenceFit:
    """Result of the iterative dependence fix."""

    initial: LabelModel  # fitted on the original matrix
    initial_stats: list[PairStat]  # pairwise statistics of the original fit
    flagged: list[PairStat]  # pairs collapsed, in order, indexed by original rule
    groups: list[list[int]]  # original rule indices behind each column of `collapsed`
    collapsed: np.ndarray
    model: LabelModel  # the refit model on the collapsed matrix
    posterior: np.ndarray  # posteriors from the refit model (what the pipeline uses)
    n_rounds: int


def fit_with_dependence_fix(
    L: np.ndarray,
    n_classes: int,
    *,
    z_threshold: float = Z_THRESHOLD,
    min_overlap: int = MIN_OVERLAP,
    max_rounds: int = 10,
    clusters: np.ndarray | None = None,
    **model_kwargs: float | bool,
) -> DependenceFit:
    """Fit, then repeatedly collapse the most dependent flagged pair into one rule and refit.

    One pair per round: a duplicated rule inflates the apparent quality of its twin and distorts
    every other rule's estimate, so most of the pairs flagged on the first fit are echoes of the
    duplicate and disappear once it is collapsed. The pair collapsed is the one with the largest
    `echo_score` among those above the threshold.
    """
    groups = [[j] for j in range(L.shape[1])]
    initial = LabelModel(n_classes, **model_kwargs).fit(L)
    initial_stats = pairwise_dependence(L, initial, min_overlap=min_overlap, clusters=clusters)
    model, stats, collapsed = initial, initial_stats, L
    flagged: list[PairStat] = []
    rounds = 0
    while rounds < max_rounds:
        flagged_now = flag_pairs(stats, z_threshold)
        if not flagged_now:
            break
        top = max(
            flagged_now,
            key=lambda s: (echo_score(collapsed, model, s.a, s.b, clusters=clusters), -s.a, -s.b),
        )
        flagged.append(
            PairStat(
                groups[top.a][0], groups[top.b][0], top.n_overlap, top.observed, top.expected, top.z
            )
        )
        groups[top.a] = sorted(groups[top.a] + groups[top.b])
        del groups[top.b]
        collapsed = collapse_rules(L, groups)
        model = LabelModel(n_classes, **model_kwargs).fit(collapsed)
        stats = pairwise_dependence(collapsed, model, min_overlap=min_overlap, clusters=clusters)
        rounds += 1
    return DependenceFit(
        initial,
        initial_stats,
        flagged,
        groups,
        collapsed,
        model,
        model.predict_proba(collapsed),
        rounds,
    )
