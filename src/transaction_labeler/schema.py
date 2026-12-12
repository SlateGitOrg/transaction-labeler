"""Transaction schema, category list and CSV helpers."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES: tuple[str, ...] = (
    "software",
    "travel",
    "meals",
    "utilities",
    "payroll",
    "rent",
    "office_supplies",
    "other",
)
N_CLASSES = len(CATEGORIES)
CATEGORY_INDEX = {name: i for i, name in enumerate(CATEGORIES)}

COLUMNS = ("txn_id", "business_id", "date", "merchant", "mcc", "amount", "category")


@dataclass(frozen=True)
class Transaction:
    """One bank transaction as a rule sees it (no hidden category)."""

    txn_id: int
    business_id: int
    date: dt.date
    merchant: str
    mcc: int
    amount: float


def to_transactions(df: pd.DataFrame) -> list[Transaction]:
    """Convert a transactions frame into rule inputs."""
    dates = pd.to_datetime(df["date"]).dt.date
    return [
        Transaction(int(t), int(b), d, str(m), int(c), float(a))
        for t, b, d, m, c, a in zip(
            df["txn_id"],
            df["business_id"],
            dates,
            df["merchant"],
            df["mcc"],
            df["amount"],
            strict=True,
        )
    ]


def truth_labels(df: pd.DataFrame) -> np.ndarray | None:
    """Hidden category indices, or None when the frame carries no category column."""
    if "category" not in df.columns:
        return None
    return df["category"].map(CATEGORY_INDEX).to_numpy(dtype=np.int64)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def read_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"merchant": str, "date": str})
    missing = [c for c in COLUMNS[:-1] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df
