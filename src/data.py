"""Dataset loading and the deterministic train/val/test split shared by every script."""

from __future__ import annotations

import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.config import RAW_TICKETS_PATH, SEED
from src.preprocess import build_ticket_text


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return rows


def load_tickets(path: str | Path = RAW_TICKETS_PATH) -> list[dict]:
    """Load tickets and attach the sanitised model input under ``text``.

    The raw ``subject``/``body`` are kept (needed to time end-to-end latency including
    sanitisation); models only ever see ``text``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make data` first.")
    rows = read_jsonl(path)
    for row in rows:
        row["text"] = build_ticket_text(row["subject"], row["body"])
    return rows


def split_dataset(rows: list[dict], seed: int = SEED) -> tuple[list[dict], list[dict], list[dict]]:
    """70/15/15 split, stratified on severity x product area, deterministic for a seed."""
    strata = [f"{r['severity']}|{r['product_area']}" for r in rows]
    train, rest, _, rest_strata = train_test_split(
        rows, strata, test_size=0.30, random_state=seed, stratify=strata
    )
    val, test = train_test_split(rest, test_size=0.50, random_state=seed, stratify=rest_strata)
    return train, val, test
