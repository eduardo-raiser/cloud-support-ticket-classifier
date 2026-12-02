"""Data-drift monitoring: confidence PSI + out-of-vocabulary token rate.

Two cheap, label-free signals that work in production where ground truth arrives late:

1. **Population Stability Index (PSI)** between the model's confidence distribution on a
   held-out validation set (the *reference*, snapshotted at training time) and the
   confidence distribution on current traffic. When tickets stop looking like the training
   data, the model becomes less sure, and the confidence histogram shifts.
2. **OOV token rate**: the share of tokens that never appeared in the training vocabulary.
   It also reports the top unseen tokens, which is usually enough to tell *what* changed
   (a new product launch, a new error enum, ...).

PSI interpretation (industry convention): ``< 0.10`` stable, ``0.10 - 0.20`` moderate shift,
``> 0.20`` significant shift. A structured ``DATA_DRIFT_DETECTED`` alert is raised above 0.20.

CLI::

    python -m src.drift_monitor --batch data/drift_batch.jsonl [--fail-on-alert]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from src.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DRIFT_BATCH_PATH,
    PSI_ALERT_THRESHOLD,
    artifacts_dir,
)
from src.preprocess import tokenize

logger = logging.getLogger("drift_monitor")

PSI_BINS = 10
PSI_WARN_THRESHOLD = 0.10
OOV_WARN_DELTA = 0.10  # absolute increase in OOV rate that triggers a WARN
EPS = 1e-4  # floor for empty bins so the log-ratio stays finite
MIN_RELIABLE_SAMPLES = 200  # below this, PSI noise alone can approach the 0.20 alert threshold


def reference_path(directory: str | Path, backend: str) -> Path:
    return Path(directory) / f"reference_{backend}.json"


# ------------------------------------------------------------------------------ metrics
def psi(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = PSI_BINS,
    value_range: tuple[float, float] = (0.0, 1.0),
    eps: float = EPS,
) -> float:
    """Population Stability Index over fixed-width bins.

    ``PSI = sum((cur_i - ref_i) * ln(cur_i / ref_i))`` with proportions floored at ``eps``.
    Fixed-width bins on [0, 1] are used (rather than reference quantiles) because model
    confidences are heavily tied near 1.0, which makes quantile edges degenerate.
    """
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI needs at least one reference and one current value")
    edges = np.linspace(value_range[0], value_range[1], bins + 1)
    ref_hist, _ = np.histogram(np.clip(reference, *value_range), bins=edges)
    cur_hist, _ = np.histogram(np.clip(current, *value_range), bins=edges)
    ref_p = np.maximum(ref_hist / ref_hist.sum(), eps)
    cur_p = np.maximum(cur_hist / cur_hist.sum(), eps)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def oov_stats(texts: Sequence[str], vocab: set[str], top_k: int = 15) -> dict:
    """Token-level out-of-vocabulary rate plus the most frequent unseen tokens."""
    total = 0
    oov = 0
    unseen: Counter[str] = Counter()
    for text in texts:
        for token in tokenize(text):
            total += 1
            if token not in vocab:
                oov += 1
                unseen[token] += 1
    return {
        "rate": (oov / total) if total else 0.0,
        "n_tokens": total,
        "n_oov_tokens": oov,
        "top_oov_tokens": [{"token": t, "count": c} for t, c in unseen.most_common(top_k)],
    }


# ---------------------------------------------------------------------------- reference
def build_reference(
    backend: str,
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    val_predictions: Sequence,
) -> dict:
    """Snapshot of "what normal looks like", written at the end of each training run.

    Holds the training vocabulary, the validation-set confidence distribution and the
    validation OOV rate (the natural OOV floor of in-distribution traffic).
    """
    vocab = {tok for text in train_texts for tok in tokenize(text)}
    confidences = [round(float(p.confidence), 6) for p in val_predictions]
    return {
        "backend": backend,
        "created_at": datetime.now(UTC).isoformat(),
        "n_reference": len(confidences),
        "confidences": confidences,
        "oov_rate": oov_stats(val_texts, vocab)["rate"],
        "vocab": sorted(vocab),
    }


def save_reference(reference: dict, directory: str | Path) -> Path:
    path = reference_path(directory, reference["backend"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference))
    return path


def load_reference(directory: str | Path, backend: str) -> dict:
    path = reference_path(directory, backend)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `make train` first.")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------------- check
def check_drift(
    reference: dict,
    texts: Sequence[str],
    predictions: Sequence,
    psi_threshold: float = PSI_ALERT_THRESHOLD,
    confidence_gate: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[dict, dict | None]:
    """Compare current traffic with the training reference.

    Returns ``(report, alert)``; ``alert`` is ``None`` unless ``PSI > psi_threshold``.
    """
    if len(texts) != len(predictions):
        raise ValueError("texts and predictions must have the same length")
    vocab = set(reference["vocab"])
    ref_conf = np.asarray(reference["confidences"], dtype=float)
    cur_conf = np.asarray([p.confidence for p in predictions], dtype=float)

    psi_value = psi(ref_conf, cur_conf)
    current_oov = oov_stats(texts, vocab)
    reference_oov = reference.get("oov_rate")
    oov_delta = current_oov["rate"] - reference_oov if reference_oov is not None else None

    breached = psi_value > psi_threshold
    warn = psi_value > PSI_WARN_THRESHOLD or (oov_delta is not None and oov_delta > OOV_WARN_DELTA)
    status = "ALERT" if breached else "WARN" if warn else "OK"
    # PSI is biased upwards on small samples: even identical distributions score about
    # (bins - 1) * (1/n_ref + 1/n_cur). Report it so an alert can be judged against its floor.
    noise_floor = (PSI_BINS - 1) * (1 / len(ref_conf) + 1 / len(cur_conf))

    report = {
        "status": status,
        "backend": reference["backend"],
        "timestamp": datetime.now(UTC).isoformat(),
        "n_current": len(texts),
        "psi": {
            "value": round(psi_value, 4),
            "threshold": psi_threshold,
            "bins": PSI_BINS,
            "breached": breached,
            "expected_noise_floor": round(noise_floor, 4),
            "sample_size_ok": len(cur_conf) >= MIN_RELIABLE_SAMPLES,
        },
        "confidence": {
            "reference_mean": round(float(ref_conf.mean()), 4),
            "current_mean": round(float(cur_conf.mean()), 4),
            "reference_auto_route_rate": round(float((ref_conf >= confidence_gate).mean()), 4),
            "current_auto_route_rate": round(float((cur_conf >= confidence_gate).mean()), 4),
            "gate": confidence_gate,
        },
        "oov": {
            "reference_rate": None if reference_oov is None else round(reference_oov, 4),
            "current_rate": round(current_oov["rate"], 4),
            "delta": None if oov_delta is None else round(oov_delta, 4),
            "n_tokens": current_oov["n_tokens"],
            "top_oov_tokens": current_oov["top_oov_tokens"],
        },
    }
    alert = None
    if breached:
        alert = {
            "alert": "DATA_DRIFT_DETECTED",
            "level": "CRITICAL",
            "metric": "psi_confidence",
            "value": report["psi"]["value"],
            "threshold": psi_threshold,
            "backend": reference["backend"],
            "n_current": len(texts),
            "oov_rate": report["oov"]["current_rate"],
            "top_oov_tokens": [t["token"] for t in current_oov["top_oov_tokens"][:10]],
            "timestamp": report["timestamp"],
            "action": "Review recent tickets, then retrain or extend the labelled set.",
        }
        logger.warning(json.dumps(alert))
    return report, alert


# ------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    from src.data import load_tickets
    from src.inference import load_backend

    parser = argparse.ArgumentParser(description="PSI + OOV drift check against training baselines")
    parser.add_argument("--backend", choices=["baseline", "distilbert"], default="baseline")
    parser.add_argument("--batch", type=Path, default=DRIFT_BATCH_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=artifacts_dir())
    parser.add_argument("--threshold", type=float, default=PSI_ALERT_THRESHOLD)
    parser.add_argument("--json-out", type=Path, help="Also write the report to this file")
    parser.add_argument(
        "--fail-on-alert", action="store_true", help="Exit with status 2 when PSI > threshold"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)

    reference = load_reference(args.artifacts_dir, args.backend)
    rows = load_tickets(args.batch)
    texts = [r["text"] for r in rows]
    backend = load_backend(args.backend, args.artifacts_dir)
    report, alert = check_drift(reference, texts, backend.predict_batch(texts), args.threshold)

    print(json.dumps(report, indent=2))
    if alert:
        print(json.dumps(alert), file=sys.stderr)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"report": report, "alert": alert}, indent=2))
    return 2 if (alert and args.fail_on_alert) else 0


if __name__ == "__main__":
    sys.exit(main())
