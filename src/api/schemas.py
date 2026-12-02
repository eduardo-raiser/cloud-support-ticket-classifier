"""Pydantic v2 request/response contracts for the inference API."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

SeverityLabel = Literal["P1_Critical_Outage", "P2_Degraded_Performance", "P3_General_Guidance"]
ProductAreaLabel = Literal[
    "BigQuery_Analytics", "GKE_Kubernetes", "IAM_Security", "Cloud_Networking", "Vertex_AI_ML"
]
ModelBackend = Literal["baseline", "distilbert"]

# Whitespace is stripped *before* length checks so "          " is rejected, not accepted.
TicketText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=10, max_length=20_000)
]


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "text": "CrashLoopBackOff on every replica of checkout-api in prod. "
                    "All customers affected, on-call paged.",
                    "model_backend": "baseline",
                }
            ]
        },
    )

    text: TicketText = Field(description="Raw ticket subject + body. PII is masked server-side.")
    model_backend: ModelBackend = Field(
        default="baseline", description="Which severity model to use."
    )


class PredictResponse(BaseModel):
    request_id: str
    model_backend: ModelBackend
    model_version: str
    severity: SeverityLabel = Field(description="Top predicted tier (kept even when triaged).")
    confidence: float = Field(ge=0.0, le=1.0)
    product_area: ProductAreaLabel | None = Field(
        default=None, description="Predicted by the baseline product-area head."
    )
    routed_queue: str = Field(
        description="MANUAL_TRIAGE_QUEUE when confidence < threshold, else the severity queue."
    )
    auto_routed: bool
    confidence_threshold: float
    probabilities: dict[str, float]
    input_tokens: int = Field(description="Token count as seen by the selected backend.")
    latency_ms: float


class BackendStatus(BaseModel):
    ready: bool
    version: str | None = None
    detail: str | None = None
    fast_dev_run: bool | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    confidence_threshold: float
    backends: dict[str, BackendStatus]
