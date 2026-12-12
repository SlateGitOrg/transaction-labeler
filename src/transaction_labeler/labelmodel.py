"""Dawid-Skene label model fitted by expectation-maximisation.

Each rule j has a class-conditional confusion matrix theta[j, c, l] = P(rule votes l | class c,
rule votes). Abstentions do not enter the confusion matrices: they are estimated from the rows
where the rule votes. The class prior is estimated from rows that at least one rule covers.

With `coverage=True` (the default) the model also fits, per rule and class, the probability that
the rule votes at all. Without it a rule that always votes one class (weekend -> meals) has a
confusion matrix that is the same for every class, so it carries no information and its accuracy
cannot be estimated. `coverage=False` is the plain model: abstentions contribute no factor.

Fitting maximises a penalised log-likelihood (a Dirichlet prior with pseudo-count `alpha`, i.e.
add-alpha smoothing), which EM never decreases. `objective_history_` records it per iteration.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

ABSTAIN = -1


def majority_vote(L: np.ndarray, n_classes: int) -> np.ndarray:
    """Plurality vote per row; ties go to the lowest class index; -1 where every rule abstains."""
    counts = np.zeros((L.shape[0], n_classes), dtype=np.int64)
    for c in range(n_classes):
        counts[:, c] = (L == c).sum(axis=1)
    out = counts.argmax(axis=1).astype(np.int64)
    out[counts.sum(axis=1) == 0] = ABSTAIN
    return out


def majority_posterior(L: np.ndarray, n_classes: int) -> np.ndarray:
    """One-hot majority-vote posterior; uniform on rows no rule covers."""
    mv = majority_vote(L, n_classes)
    post = np.full((L.shape[0], n_classes), 1.0 / n_classes)
    covered = mv >= 0
    post[covered] = np.eye(n_classes)[mv[covered]]
    return post


def symmetric_confusion(accuracy: np.ndarray, n_classes: int) -> np.ndarray:
    """Confusion matrices for one accuracy per rule: a on the diagonal, the rest spread evenly."""
    acc = np.asarray(accuracy, dtype=float)
    off = (1.0 - acc) / (n_classes - 1)
    theta = np.broadcast_to(off[:, None, None], (len(acc), n_classes, n_classes)).copy()
    idx = np.arange(n_classes)
    theta[:, idx, idx] = acc[:, None]
    return theta


def _logsumexp(x: np.ndarray) -> np.ndarray:
    """Row-wise log-sum-exp, shape (n, 1)."""
    m = x.max(axis=1, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def _design(L: np.ndarray, n_classes: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """One-hot (row, rule*K + vote) matrix and the (row, rule) fired indicator."""
    rows, rules = np.nonzero(L >= 0)
    ones = np.ones(len(rows))
    votes = sparse.csr_matrix(
        (ones, (rows, rules * n_classes + L[rows, rules])),
        shape=(L.shape[0], L.shape[1] * n_classes),
    )
    fired = sparse.csr_matrix((ones, (rows, rules)), shape=L.shape)
    return votes, fired


class LabelModel:
    """Dawid-Skene EM. `symmetric=True` fits one accuracy per rule instead of a full matrix."""

    def __init__(
        self,
        n_classes: int,
        *,
        symmetric: bool = False,
        coverage: bool = True,
        alpha: float = 0.1,
        max_iter: int = 500,
        tol: float = 1e-7,
    ) -> None:
        if n_classes < 2:
            raise ValueError("need at least two classes")
        self.n_classes = n_classes
        self.symmetric = symmetric
        self.coverage = coverage
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.prior_: np.ndarray | None = None
        self.confusion_: np.ndarray | None = None  # (rules, class, vote)
        self.firing_: np.ndarray | None = None  # (rules, class): P(rule votes | class)
        self.accuracy_: np.ndarray | None = None  # symmetric model only
        self.objective_history_: list[float] = []
        self.log_likelihood_: float = float("nan")
        self.n_iter_: int = 0

    # -- construction from known parameters ---------------------------------------------------

    @classmethod
    def from_confusion(
        cls, prior: np.ndarray, confusion: np.ndarray, firing: np.ndarray | None = None
    ) -> LabelModel:
        model = cls(len(prior), coverage=firing is not None)
        model.prior_ = np.asarray(prior, dtype=float)
        model.confusion_ = np.asarray(confusion, dtype=float)
        model.firing_ = None if firing is None else np.asarray(firing, dtype=float)
        return model

    @classmethod
    def from_accuracies(
        cls, prior: np.ndarray, accuracies: np.ndarray, *, n_classes: int | None = None
    ) -> LabelModel:
        """A symmetric model with known accuracies and no coverage term."""
        k = n_classes if n_classes is not None else len(prior)
        model = cls.from_confusion(prior, symmetric_confusion(np.asarray(accuracies), k))
        model.symmetric = True
        model.accuracy_ = np.asarray(accuracies, dtype=float)
        return model

    # -- inference ----------------------------------------------------------------------------

    def log_joint(
        self,
        L: np.ndarray,
        design: tuple[sparse.csr_matrix, sparse.csr_matrix] | None = None,
    ) -> np.ndarray:
        """log P(class, votes) per row and class, up to terms that do not depend on the class."""
        assert self.prior_ is not None and self.confusion_ is not None, "model is not fitted"
        k = self.n_classes
        votes, fired = design if design is not None else _design(np.asarray(L), k)
        flat = np.log(self.confusion_).transpose(0, 2, 1).reshape(-1, k)
        joint = np.log(self.prior_) + votes @ flat
        if self.coverage:
            assert self.firing_ is not None
            joint = joint + np.log1p(-self.firing_).sum(axis=0)
            joint = joint + fired @ (np.log(self.firing_) - np.log1p(-self.firing_))
        return np.asarray(joint)

    def predict_proba(self, L: np.ndarray) -> np.ndarray:
        """Posterior over classes per row; rows no rule covers get the class prior (or, with
        coverage, the prior reweighted by how likely it is that every rule abstains)."""
        joint = self.log_joint(L)
        return np.exp(joint - _logsumexp(joint))

    def predict(self, L: np.ndarray) -> np.ndarray:
        """Most probable class per row; -1 where every rule abstains."""
        labels = self.predict_proba(L).argmax(axis=1).astype(np.int64)
        labels[(np.asarray(L) >= 0).sum(axis=1) == 0] = ABSTAIN
        return labels

    @staticmethod
    def estimated_accuracy(L: np.ndarray, posterior: np.ndarray) -> np.ndarray:
        """Per rule, the mean posterior probability of the class it voted for, over the rows where
        it votes (NaN for a rule that never votes). Needs no labels."""
        out = np.full(L.shape[1], np.nan)
        for j in range(L.shape[1]):
            rows = np.flatnonzero(L[:, j] >= 0)
            if rows.size:
                out[j] = posterior[rows, L[rows, j]].mean()
        return out

    # -- fitting ------------------------------------------------------------------------------

    def _m_step(
        self,
        post: np.ndarray,
        votes: sparse.csr_matrix,
        fired: sparse.csr_matrix,
        covered: np.ndarray,
    ) -> None:
        k, a = self.n_classes, self.alpha
        n_rules = fired.shape[1]
        prior = post[covered].sum(axis=0) + a
        self.prior_ = prior / prior.sum()
        # counts[j, l, c]: posterior mass of class c on rows where rule j voted l
        counts = np.asarray(votes.T @ post).reshape(n_rules, k, k)
        if self.coverage:
            mass = post[covered].sum(axis=0)
            fires = np.asarray(fired.T @ post)
            self.firing_ = np.clip((fires + a) / (mass + 2 * a), 1e-6, 1 - 1e-6)
        if self.symmetric:
            n_vote = np.asarray(fired.sum(axis=0)).ravel()
            correct = np.einsum("jll->j", counts)
            acc = (correct + 0.7 * 2 * a) / (n_vote + 2 * a)
            self.accuracy_ = np.clip(acc, 1e-6, 1 - 1e-6)
            self.confusion_ = symmetric_confusion(self.accuracy_, k)
            return
        by_class = counts.transpose(0, 2, 1) + a  # (j, c, l)
        self.confusion_ = by_class / by_class.sum(axis=2, keepdims=True)

    def _penalty(self) -> float:
        a = self.alpha
        assert self.prior_ is not None and self.confusion_ is not None
        if self.symmetric:
            assert self.accuracy_ is not None
            acc = self.accuracy_
            penalty = float((0.7 * 2 * a * np.log(acc) + 0.3 * 2 * a * np.log(1 - acc)).sum())
        else:
            penalty = float(a * np.log(self.confusion_).sum())
        penalty += float(a * np.log(self.prior_).sum())
        if self.coverage:
            assert self.firing_ is not None
            penalty += float(a * (np.log(self.firing_) + np.log1p(-self.firing_)).sum())
        return penalty

    def fit(self, L: np.ndarray) -> LabelModel:
        """Fit by EM from a majority-vote initialisation."""
        L = np.asarray(L)
        k = self.n_classes
        votes, fired = _design(L, k)
        covered = np.asarray(fired.sum(axis=1)).ravel() > 0
        post = majority_posterior(L, k)
        self._m_step(post, votes, fired, covered)
        self.objective_history_ = []
        previous: float | None = None
        for it in range(1, self.max_iter + 1):
            joint = self.log_joint(L, (votes, fired))
            norm = _logsumexp(joint)
            post = np.exp(joint - norm)
            self.log_likelihood_ = float(norm[covered].sum())
            objective = self.log_likelihood_ + self._penalty()
            self.objective_history_.append(objective)
            self.n_iter_ = it
            if previous is not None and abs(objective - previous) <= self.tol * max(
                1.0, abs(previous)
            ):
                break
            previous = objective
            self._m_step(post, votes, fired, covered)
        return self
