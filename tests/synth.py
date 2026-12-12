"""Small synthetic weak-supervision problems with known parameters."""

import numpy as np

# The planted duplicate among the shipped rules (see rules.py); shipped-rule tests share it.
DUPLICATE_PAIR = ("kw_vendors_core", "kw_vendors_legacy")


def random_problem(seed=0, n=4000, k=3, j=6, coverage=(0.3, 0.8)):
    rng = np.random.default_rng(seed)
    prior = rng.dirichlet(np.full(k, 4.0))
    theta = np.empty((j, k, k))
    for r in range(j):
        for c in range(k):
            row = np.full(k, 0.04 + 0.06 * rng.random())
            row[c] = 0.6 + 0.3 * rng.random()
            theta[r, c] = row / row.sum()
    firing = rng.uniform(*coverage, size=j)
    y = rng.choice(k, size=n, p=prior)
    L = np.full((n, j), -1, dtype=np.int8)
    for r in range(j):
        fires = rng.random(n) < firing[r]
        for c in range(k):
            rows = np.flatnonzero(fires & (y == c))
            L[rows, r] = rng.choice(k, size=len(rows), p=theta[r, c])
    return L, y, prior, theta
