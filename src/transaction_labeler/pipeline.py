"""End-to-end run: simulate or load, apply rules, fit the label model, fix dependence, train the
end model and score everything against the hidden category when it is available."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from transaction_labeler import evaluate as ev
from transaction_labeler.dependence import DependenceFit, fit_with_dependence_fix
from transaction_labeler.endmodel import EndModel
from transaction_labeler.labelmodel import LabelModel, majority_vote
from transaction_labeler.rules import (
    History,
    apply_rules,
    registry,
    rule_names,
    rule_stats,
    series_clusters,
)
from transaction_labeler.schema import (
    N_CLASSES,
    Transaction,
    to_transactions,
    truth_labels,
)


@dataclass
class Run:
    df: pd.DataFrame
    txns: list[Transaction]
    history: History
    names: list[str]
    L: np.ndarray
    covered: np.ndarray
    truth: np.ndarray | None
    majority: np.ndarray
    label_model: LabelModel
    posterior: np.ndarray  # label model before the dependence fix
    dependence: DependenceFit
    posterior_fixed: np.ndarray  # label model after the dependence fix
    end_model: EndModel | None = None
    end_pred: np.ndarray | None = None
    labels: np.ndarray | None = None

    @property
    def stats(self) -> pd.DataFrame:
        return rule_stats(self.L, self.names)

    def estimated_accuracy(self) -> np.ndarray:
        """Per original rule, from the post-fix posterior (needs no labels)."""
        return LabelModel.estimated_accuracy(self.L, self.posterior_fixed)

    def true_accuracy(self) -> np.ndarray | None:
        return None if self.truth is None else ev.true_rule_accuracy(self.L, self.truth)


def run_pipeline(df: pd.DataFrame, *, train_end_model: bool = True) -> Run:
    txns = to_transactions(df)
    history = History.build(txns)
    L = apply_rules(txns, history, registry())
    covered = (L >= 0).any(axis=1)
    truth = truth_labels(df)
    dep = fit_with_dependence_fix(L, N_CLASSES, clusters=series_clusters(txns, history))
    label_model = dep.initial
    posterior = label_model.predict_proba(L)
    run = Run(
        df=df,
        txns=txns,
        history=history,
        names=rule_names(),
        L=L,
        covered=covered,
        truth=truth,
        majority=majority_vote(L, N_CLASSES),
        label_model=label_model,
        posterior=posterior,
        dependence=dep,
        posterior_fixed=dep.posterior,
    )
    if train_end_model:
        recurring = np.array([history.is_recurring(t) for t in txns])
        end = EndModel(N_CLASSES)
        X = end.features(txns, recurring)
        end.fit(X, dep.posterior, np.flatnonzero(covered))
        run.end_model = end
        run.end_pred = end.predict(X)
        labels = dep.posterior.argmax(axis=1).astype(np.int64)
        labels[~covered] = run.end_pred[~covered]
        run.labels = labels
    return run


@dataclass(frozen=True)
class Score:
    name: str
    rows: int
    accuracy: float
    macro_f1: float


def score_table(run: Run) -> list[Score]:
    """Accuracy and macro-F1 of every labelling strategy against the hidden category."""
    if run.truth is None or run.end_pred is None or run.labels is None:
        raise ValueError("scoring needs a category column and a trained end model")
    y, c, u = run.truth, run.covered, ~run.covered
    fixed = run.posterior_fixed.argmax(axis=1)
    rows = [
        ("majority vote (covered rows)", c, run.majority),
        ("label model (covered rows)", c, run.posterior.argmax(axis=1)),
        ("label model, dependence fixed (covered rows)", c, fixed),
        ("end model (covered rows)", c, run.end_pred),
        ("end model (rows no rule covers)", u, run.end_pred),
        ("final labels (every row)", np.ones_like(c), run.labels),
    ]
    return [
        Score(
            name,
            int(mask.sum()),
            ev.accuracy(pred[mask], y[mask]),
            ev.macro_f1(pred[mask], y[mask], N_CLASSES),
        )
        for name, mask, pred in rows
    ]
