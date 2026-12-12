"""End model: a classifier on merchant text, amount and recurrence, trained on soft labels.

The label model only labels rows that some rule covers. The end model sees features no single
rule reads as a whole (character n-grams of the merchant string), so it generalises to merchants
the keyword lists miss, including rows where every rule abstains.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from transaction_labeler.schema import Transaction

N_HASH_FEATURES = 2**13
AMOUNT_EDGES = np.log(np.array([5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]))
MIN_WEIGHT = 0.01  # posterior below this is not worth a training row

_DIGITS = re.compile(r"\d+")


def _text(merchant: str) -> str:
    return _DIGITS.sub("0", merchant.upper())


class EndModel:
    """Logistic regression on hashed character n-grams plus amount bins and a recurrence flag."""

    def __init__(self, n_classes: int, *, max_iter: int = 1000) -> None:
        self.n_classes = n_classes
        self._vectorizer = HashingVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            n_features=N_HASH_FEATURES,
            alternate_sign=False,
            norm="l2",
        )
        self._clf = LogisticRegression(max_iter=max_iter, tol=1e-3)

    def features(self, txns: Sequence[Transaction], recurring: np.ndarray) -> sparse.csr_matrix:
        text = self._vectorizer.transform([_text(t.merchant) for t in txns])
        bins = np.digitize(np.log([max(t.amount, 0.01) for t in txns]), AMOUNT_EDGES)
        amount = sparse.csr_matrix(np.eye(len(AMOUNT_EDGES) + 1)[bins])
        flag = sparse.csr_matrix(np.asarray(recurring, dtype=float).reshape(-1, 1))
        return sparse.hstack([text, amount, flag], format="csr")

    def fit(self, X: sparse.csr_matrix, posterior: np.ndarray, rows: np.ndarray) -> EndModel:
        """Train on `rows` with each row repeated once per class, weighted by its posterior."""
        sub = posterior[rows]
        r, c = np.nonzero(sub >= MIN_WEIGHT)
        self._clf.fit(X[rows][r], c, sample_weight=sub[r, c])
        return self

    def predict_proba(self, X: sparse.csr_matrix) -> np.ndarray:
        out = np.zeros((X.shape[0], self.n_classes))
        out[:, self._clf.classes_] = self._clf.predict_proba(X)
        return out

    def predict(self, X: sparse.csr_matrix) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1).astype(np.int64)
