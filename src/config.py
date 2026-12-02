"""Shared constants and runtime settings.

Everything that more than one module needs (label sets, paths, thresholds) lives
here so the training scripts, evaluation, drift monitor and API cannot disagree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SEED = 42

# Ordered: index == class id for the transformer head.
SEVERITY_LABELS: list[str] = [
    "P1_Critical_Outage",
    "P2_Degraded_Performance",
    "P3_General_Guidance",
]
P1_LABEL = SEVERITY_LABELS[0]

PRODUCT_AREAS: list[str] = [
    "BigQuery_Analytics",
    "GKE_Kubernetes",
    "IAM_Security",
    "Cloud_Networking",
    "Vertex_AI_ML",
]

MANUAL_TRIAGE_QUEUE = "MANUAL_TRIAGE_QUEUE"
SEVERITY_QUEUES: dict[str, str] = {
    "P1_Critical_Outage": "P1_ONCALL_QUEUE",
    "P2_Degraded_Performance": "P2_STANDARD_QUEUE",
    "P3_General_Guidance": "P3_SELF_SERVE_QUEUE",
}

DEFAULT_CONFIDENCE_THRESHOLD = 0.70
PSI_ALERT_THRESHOLD = 0.20

# Default locations (all overridable on the CLI / via env).
DATA_DIR = REPO_ROOT / "data"
RAW_TICKETS_PATH = DATA_DIR / "raw" / "tickets.jsonl"
DRIFT_BATCH_PATH = DATA_DIR / "drift_batch.jsonl"
SAMPLE_TICKETS_PATH = DATA_DIR / "sample_tickets.jsonl"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts"
DOCS_DIR = REPO_ROOT / "docs"


def artifacts_dir() -> Path:
    """Directory holding trained models; override with ``ARTIFACTS_DIR``."""
    return Path(os.environ.get("ARTIFACTS_DIR", DEFAULT_ARTIFACTS_DIR))


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the inference API."""

    artifacts_dir: Path
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    telemetry_path: Path | None = REPO_ROOT / "logs" / "telemetry.jsonl"
    load_distilbert: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        telemetry = os.environ.get("TELEMETRY_PATH", str(REPO_ROOT / "logs" / "telemetry.jsonl"))
        return cls(
            artifacts_dir=artifacts_dir(),
            confidence_threshold=float(
                os.environ.get("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)
            ),
            telemetry_path=Path(telemetry) if telemetry else None,
            load_distilbert=os.environ.get("LOAD_DISTILBERT", "true").lower()
            in {"1", "true", "yes"},
        )
