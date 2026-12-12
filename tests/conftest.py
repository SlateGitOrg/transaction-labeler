import re

import pytest

from transaction_labeler.pipeline import run_pipeline
from transaction_labeler.simulate import simulate

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    """Strip ANSI codes and collapse whitespace, as CLI assertions must on every platform."""
    return re.sub(r"\s+", " ", ANSI.sub("", text)).strip()


@pytest.fixture(scope="session")
def frame():
    return simulate(7)


@pytest.fixture(scope="session")
def run(frame):
    """The default 20,000-transaction run with the end model trained."""
    return run_pipeline(frame)


@pytest.fixture(scope="session")
def seed_runs():
    """Label-model-only runs on seeds 1-3 (12,000 rows each)."""
    return {s: run_pipeline(simulate(s, 12_000, 240), train_end_model=False) for s in (1, 2, 3)}
