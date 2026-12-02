"""Train the TF-IDF + logistic-regression baseline and save it with joblib.

Two heads are trained on the same features: ``severity`` (the routing decision, benchmarked
against DistilBERT) and ``product_area`` (always served by the baseline because it is
cheap and already near-perfect on this data; see docs/adr/001-baseline-vs-bert.md).

    python -m src.train_baseline [--tickets data/raw/tickets.jsonl] [--artifacts-dir artifacts]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from src.config import RAW_TICKETS_PATH, SEED, artifacts_dir
from src.data import load_tickets, split_dataset
from src.drift_monitor import build_reference, save_reference
from src.inference import BASELINE_FILENAME, BaselineBackend
from src.preprocess import TOKEN_PATTERN


def build_pipeline(seed: int = SEED, c: float = 10.0) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    token_pattern=TOKEN_PATTERN,  # keeps RESOURCE_EXHAUSTED, CrashLoopBackOff, ...
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    max_iter=2000,
                    class_weight="balanced",  # P1 is the minority class we must not miss
                    random_state=seed,
                ),
            ),
        ]
    )


def train(
    tickets_path: str | Path = RAW_TICKETS_PATH,
    out_dir: str | Path | None = None,
    seed: int = SEED,
) -> dict:
    """Fit both heads, persist the bundle + drift reference, return validation metrics."""
    out_dir = Path(out_dir) if out_dir else artifacts_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_tickets(tickets_path)
    train_rows, val_rows, _ = split_dataset(rows, seed)
    x_train = [r["text"] for r in train_rows]
    x_val = [r["text"] for r in val_rows]

    started = time.perf_counter()
    severity = build_pipeline(seed).fit(x_train, [r["severity"] for r in train_rows])
    area = build_pipeline(seed).fit(x_train, [r["product_area"] for r in train_rows])
    fit_seconds = time.perf_counter() - started

    bundle = {
        "severity": severity,
        "product_area": area,
        "version": "tfidf-logreg-v1",
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, out_dir / BASELINE_FILENAME, compress=3)

    backend = BaselineBackend(bundle)
    val_preds = backend.predict_batch(x_val)
    save_reference(build_reference("baseline", x_train, x_val, val_preds), out_dir)

    metrics = {
        "val_severity_macro_f1": f1_score(
            [r["severity"] for r in val_rows], [p.label for p in val_preds], average="macro"
        ),
        "val_product_area_macro_f1": f1_score(
            [r["product_area"] for r in val_rows], area.predict(x_val), average="macro"
        ),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "fit_seconds": round(fit_seconds, 2),
    }
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickets", type=Path, default=RAW_TICKETS_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=artifacts_dir())
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    metrics = train(args.tickets, args.artifacts_dir, args.seed)
    print(
        f"[baseline] trained on {metrics['n_train']} tickets in {metrics['fit_seconds']}s | "
        f"val macro-F1: severity={metrics['val_severity_macro_f1']:.3f} "
        f"product_area={metrics['val_product_area_macro_f1']:.3f} -> {args.artifacts_dir}"
    )


if __name__ == "__main__":
    main()
