"""Benchmark every available backend on the held-out test split.

Reports, per backend:

* **Macro-F1** across the three severity tiers,
* **P1 Outage Recall**: the share of real outages the model catches (the metric the business
  cares about most; a missed P1 is an unpaged outage),
* **P50 / P95 single-request latency (ms)**: batch size 1, end to end (sanitise + tokenise +
  inference), after warm-up, on whatever CPU this runs on,
* **Auto-route rate**: share of tickets clearing the confidence gate (the rest go to humans).

    python -m src.evaluate [--out docs/benchmarks.md]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score, recall_score

from src.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DOCS_DIR,
    P1_LABEL,
    RAW_TICKETS_PATH,
    SEED,
    SEVERITY_LABELS,
    artifacts_dir,
)
from src.data import load_tickets, split_dataset
from src.inference import Backend, load_backend
from src.preprocess import sanitize

DISPLAY_NAMES = {
    "baseline": "TF-IDF + LogReg (baseline)",
    "distilbert": "DistilBERT (fine-tuned)",
}


def measure_latency(
    backend: Backend, raw_texts: list[str], warmup: int = 10, n: int = 200
) -> dict[str, float]:
    """Single-request latency in ms, including sanitisation."""
    raw_texts = raw_texts[: max(n, 1)]
    for text in raw_texts[:warmup]:
        backend.predict(sanitize(text))
    samples = []
    for text in raw_texts:
        start = perf_counter()
        backend.predict(sanitize(text))
        samples.append((perf_counter() - start) * 1000.0)
    return {
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "n": len(samples),
    }


def evaluate_backend(
    backend: Backend,
    test_rows: list[dict],
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    latency_n: int = 200,
) -> dict:
    y_true = [r["severity"] for r in test_rows]
    preds = backend.predict_batch([r["text"] for r in test_rows])
    y_pred = [p.label for p in preds]
    confidences = np.array([p.confidence for p in preds])
    raw = [f"{r['subject']}\n{r['body']}" for r in test_rows]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=SEVERITY_LABELS, average="macro")),
        "p1_recall": float(
            recall_score(y_true, y_pred, labels=[P1_LABEL], average=None, zero_division=0)[0]
        ),
        "auto_route_rate": float((confidences >= threshold).mean()),
        "n_test": len(test_rows),
        **measure_latency(backend, raw, n=latency_n),
    }


def render_markdown(results: dict[str, dict], threshold: float, n_test: int) -> str:
    lines = [
        "| Model | Macro-F1 | P1 Outage Recall | P50 latency (ms) | P95 latency (ms) "
        f"| Auto-routed (conf >= {threshold:.2f}) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    notes: list[str] = []
    for name, res in results.items():
        label = DISPLAY_NAMES[name]
        if "error" in res:
            lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
            notes.append(f"{label}: not evaluated ({res['error']}).")
            continue
        if res.get("fast_dev_run"):
            label = "DistilBERT (fast-dev-run smoke model)"
            notes.append(
                "The DistilBERT row is a `--fast-dev-run` smoke model (tiny, random init, "
                "192 tickets): it proves the pipeline works, its accuracy is not meaningful. "
                "Run `make train` (no `FAST=1`) for the real fine-tune."
            )
        lines.append(
            f"| {label} | {res['macro_f1']:.3f} | {res['p1_recall']:.3f} | "
            f"{res['p50_ms']:.1f} | {res['p95_ms']:.1f} | {res['auto_route_rate']:.1%} |"
        )
    header = (
        f"_Held-out test split: {n_test} tickets (seed {SEED}). Latency: batch size 1, "
        f"end-to-end (sanitise + tokenise + inference), {results_latency_n(results)} requests "
        f"after warm-up, CPU `{platform.machine()}` x{os.cpu_count()}, "
        f"Python {platform.python_version()}. Generated {datetime.now(UTC):%Y-%m-%d}._\n"
    )
    return (
        header
        + "\n"
        + "\n".join(lines)
        + ("\n\n" + "\n".join(f"> {n}" for n in notes) if notes else "")
    )


def results_latency_n(results: dict[str, dict]) -> int:
    return next((r["n"] for r in results.values() if "n" in r), 0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickets", type=Path, default=RAW_TICKETS_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=artifacts_dir())
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--latency-n", type=int, default=200)
    parser.add_argument("--out", type=Path, default=DOCS_DIR / "benchmarks.md")
    args = parser.parse_args(argv)

    _, _, test_rows = split_dataset(load_tickets(args.tickets), SEED)

    results: dict[str, dict] = {}
    for name in ("baseline", "distilbert"):
        try:
            backend = load_backend(name, args.artifacts_dir)
        except FileNotFoundError:
            results[name] = {"error": "no trained artifacts; run `make train`"}
            continue
        except ImportError as exc:
            results[name] = {"error": f"torch/transformers not installed ({exc.name})"}
            continue
        res = evaluate_backend(backend, test_rows, args.threshold, args.latency_n)
        res["fast_dev_run"] = bool(getattr(backend, "fast_dev_run", False))
        results[name] = res

    table = render_markdown(results, args.threshold, len(test_rows))
    print(table)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("# Benchmark results\n\n" + table + "\n")
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "benchmark.json").write_text(json.dumps(results, indent=2))
    print(f"\nwritten to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
