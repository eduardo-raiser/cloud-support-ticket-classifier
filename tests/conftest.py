"""Shared fixtures: a small synthetic dataset and a baseline trained on it (built once)."""

from pathlib import Path

import pytest

from data.generate_synthetic_data import generate_drift_batch, generate_tickets, write_jsonl
from src import train_baseline
from src.data import load_tickets, split_dataset


@pytest.fixture(scope="session")
def synthetic_dir(tmp_path_factory) -> Path:
    """The full 2,000-ticket dataset + 200-row drift batch (same sizes as `make data`).

    Realistic sizes matter: PSI on a few dozen rows is dominated by sampling noise.
    """
    directory = tmp_path_factory.mktemp("synthetic")
    write_jsonl(directory / "raw" / "tickets.jsonl", generate_tickets())
    write_jsonl(directory / "drift_batch.jsonl", generate_drift_batch())
    return directory


@pytest.fixture(scope="session")
def tickets_path(synthetic_dir) -> Path:
    return synthetic_dir / "raw" / "tickets.jsonl"


@pytest.fixture(scope="session")
def drift_path(synthetic_dir) -> Path:
    return synthetic_dir / "drift_batch.jsonl"


@pytest.fixture(scope="session")
def holdout_path(tickets_path, tmp_path_factory) -> Path:
    """The test split written as a batch file: genuinely unseen, in-distribution traffic."""
    _, _, test = split_dataset(load_tickets(tickets_path))
    path = tmp_path_factory.mktemp("holdout") / "holdout.jsonl"
    write_jsonl(path, [{k: v for k, v in row.items() if k != "text"} for row in test])
    return path


@pytest.fixture(scope="session")
def baseline_artifacts(tickets_path, tmp_path_factory) -> Path:
    """Directory holding a baseline trained on the synthetic fixture."""
    out = tmp_path_factory.mktemp("artifacts")
    train_baseline.train(tickets_path, out)
    return out
