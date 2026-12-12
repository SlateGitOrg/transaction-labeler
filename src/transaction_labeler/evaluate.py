"""Scoring against the hidden truth, and the audit-sample estimate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score

AUDIT_SIZE = 300
Z95 = 1.959963984540054


def accuracy(pred: np.ndarray, truth: np.ndarray) -> float:
    return float((pred == truth).mean()) if len(truth) else float("nan")


def macro_f1(pred: np.ndarray, truth: np.ndarray, n_classes: int) -> float:
    if not len(truth):
        return float("nan")
    return float(
        f1_score(truth, pred, labels=list(range(n_classes)), average="macro", zero_division=0)
    )


def wilson_interval(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class Audit:
    n: int
    correct: int
    estimate: float
    low: float
    high: float


def audit_estimate(
    pred: np.ndarray, truth: np.ndarray, rows: np.ndarray, *, seed: int, n: int = AUDIT_SIZE
) -> Audit:
    """An accountant checks `n` random rows from `rows`; return the accuracy estimate and its
    Wilson 95% interval."""
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
    correct = int((pred[pick] == truth[pick]).sum())
    low, high = wilson_interval(correct, len(pick))
    return Audit(len(pick), correct, correct / len(pick), low, high)


def true_rule_accuracy(L: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per rule, the share of its votes that match the hidden category (NaN if it never votes)."""
    out = np.full(L.shape[1], np.nan)
    for j in range(L.shape[1]):
        rows = L[:, j] >= 0
        if rows.any():
            out[j] = float((L[rows, j] == truth[rows]).mean())
    return out
