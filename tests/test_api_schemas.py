"""Pydantic contract tests (no FastAPI needed)."""

from typing import get_args

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    ModelBackend,
    PredictRequest,
    PredictResponse,
    ProductAreaLabel,
    SeverityLabel,
)
from src.config import PRODUCT_AREAS, SEVERITY_LABELS

VALID = "CrashLoopBackOff on every replica of checkout-api in prod."


def test_literals_stay_in_sync_with_config():
    assert list(get_args(SeverityLabel)) == SEVERITY_LABELS
    assert list(get_args(ProductAreaLabel)) == PRODUCT_AREAS
    assert set(get_args(ModelBackend)) == {"baseline", "distilbert"}


def test_defaults_and_whitespace_stripping():
    req = PredictRequest(text=f"   {VALID}  \n")
    assert req.text == VALID
    assert req.model_backend == "baseline"


@pytest.mark.parametrize(
    "payload",
    [
        {},  # missing text
        {"text": ""},
        {"text": "          "},  # whitespace only
        {"text": "too short"},  # < 10 chars after strip
        {"text": 12345},
        {"text": None},
        {"text": "x" * 20_001},
        {"text": VALID, "model_backend": "gpt-5"},
        {"text": VALID, "model_backend": None},
        {"text": VALID, "unexpected": "field"},
    ],
)
def test_malformed_requests_are_rejected(payload):
    with pytest.raises(ValidationError):
        PredictRequest(**payload)


def test_max_length_boundary_is_accepted():
    assert len(PredictRequest(text="x" * 20_000).text) == 20_000


def test_response_validates_confidence_range_and_labels():
    base = {
        "request_id": "abc",
        "model_backend": "baseline",
        "model_version": "v1",
        "severity": "P1_Critical_Outage",
        "confidence": 0.9,
        "routed_queue": "P1_ONCALL_QUEUE",
        "auto_routed": True,
        "confidence_threshold": 0.7,
        "probabilities": {"P1_Critical_Outage": 0.9},
        "input_tokens": 12,
        "latency_ms": 1.2,
    }
    assert PredictResponse(**base).product_area is None
    with pytest.raises(ValidationError):
        PredictResponse(**{**base, "confidence": 1.5})
    with pytest.raises(ValidationError):
        PredictResponse(**{**base, "severity": "P0_Apocalypse"})
