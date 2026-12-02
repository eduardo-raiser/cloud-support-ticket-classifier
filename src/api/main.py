"""FastAPI inference service.

* Models are loaded **once** in the lifespan context manager, never per request.
* ``POST /predict`` runs sanitise -> model -> confidence gate (< threshold -> MANUAL_TRIAGE_QUEUE).
* ``GET /health`` reports per-backend readiness (503 if the required baseline is missing).
* Every prediction appends one line to a JSONL telemetry log: confidence, token length,
  routing, latency. **Raw ticket text is never logged** (it may contain PII).

Run: ``uvicorn src.api.main:app`` (see ``make serve``). Env: ``ARTIFACTS_DIR``,
``CONFIDENCE_THRESHOLD`` (default 0.70), ``TELEMETRY_PATH``, ``LOAD_DISTILBERT``.
"""

import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response

from src.api.schemas import BackendStatus, HealthResponse, PredictRequest, PredictResponse
from src.config import Settings
from src.inference import (
    DISTILBERT_DIRNAME,
    Backend,
    BaselineBackend,
    DistilBertBackend,
    route,
)
from src.preprocess import sanitize

logger = logging.getLogger("ticket_classifier")
BACKEND_NAMES = ("baseline", "distilbert")


class TelemetryLogger:
    """Thread-safe, append-only JSONL writer. Failures never break a prediction."""

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        if self.path is None:
            return
        line = json.dumps(record, separators=(",", ":"))
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.warning("telemetry write failed", exc_info=True)


def load_backends(settings: Settings, errors: dict[str, str]) -> dict[str, Backend]:
    """Load every backend that is available; record why the others are not."""
    loaded: dict[str, Backend] = {}
    try:
        loaded["baseline"] = BaselineBackend.load(settings.artifacts_dir)
    except Exception as exc:
        errors["baseline"] = str(exc)
        logger.error("baseline backend unavailable: %s", exc)

    if not settings.load_distilbert:
        errors["distilbert"] = "disabled (LOAD_DISTILBERT=false)"
        return loaded
    try:
        loaded["distilbert"] = DistilBertBackend.load(settings.artifacts_dir / DISTILBERT_DIRNAME)
    except FileNotFoundError:
        errors["distilbert"] = "no trained artifacts found; run `make train`"
    except ImportError as exc:
        errors["distilbert"] = f"torch/transformers not installed ({exc.name})"
    except Exception as exc:  # corrupt checkpoint etc.: degrade, do not crash the API
        errors["distilbert"] = f"failed to load: {exc}"
        logger.exception("distilbert backend failed to load")
    return loaded


def create_app(
    settings: Settings | None = None, backends: Mapping[str, Backend] | None = None
) -> FastAPI:
    """Application factory. ``backends`` lets tests inject stubs instead of loading from disk."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        errors: dict[str, str] = {}
        app.state.settings = settings
        app.state.backends = (
            dict(backends) if backends is not None else load_backends(settings, errors)
        )
        app.state.backend_errors = errors
        app.state.telemetry = TelemetryLogger(settings.telemetry_path)
        logger.info("loaded backends: %s", sorted(app.state.backends))
        yield
        app.state.backends.clear()

    app = FastAPI(
        title="Cloud Support Ticket Classifier",
        version="0.1.0",
        description="Severity routing for cloud support tickets with a confidence gate.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        state = request.app.state
        statuses: dict[str, BackendStatus] = {}
        for name in BACKEND_NAMES:
            backend = state.backends.get(name)
            if backend is not None:
                statuses[name] = BackendStatus(
                    ready=True,
                    version=backend.version,
                    fast_dev_run=getattr(backend, "fast_dev_run", None),
                )
            else:
                statuses[name] = BackendStatus(
                    ready=False, detail=state.backend_errors.get(name, "not loaded")
                )
        ok = statuses["baseline"].ready  # distilbert is optional
        if not ok:
            response.status_code = 503
        return HealthResponse(
            status="ok" if ok else "degraded",
            confidence_threshold=state.settings.confidence_threshold,
            backends=statuses,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        # Plain `def` on purpose: FastAPI runs it in a worker thread, so CPU-bound inference
        # does not block the event loop.
        state = request.app.state
        backend = state.backends.get(payload.model_backend)
        if backend is None:
            reason = state.backend_errors.get(payload.model_backend, "not loaded")
            raise HTTPException(
                status_code=503,
                detail=f"Backend '{payload.model_backend}' is unavailable: {reason}",
            )

        started = time.perf_counter()
        clean = sanitize(payload.text)
        prediction = backend.predict(clean)
        area_model = state.backends.get("baseline")
        product_area = (
            area_model.predict_product_area(clean)
            if hasattr(area_model, "predict_product_area")
            else None
        )
        latency_ms = (time.perf_counter() - started) * 1000.0

        threshold = state.settings.confidence_threshold
        queue, auto_routed = route(prediction.label, prediction.confidence, threshold)
        request_id = uuid.uuid4().hex

        state.telemetry.log(
            {
                "ts": datetime.now(UTC).isoformat(),
                "request_id": request_id,
                "backend": payload.model_backend,
                "model_version": backend.version,
                "predicted_severity": prediction.label,
                "confidence": round(prediction.confidence, 6),
                "input_tokens": prediction.input_tokens,
                "input_chars": len(payload.text),
                "routed_queue": queue,
                "auto_routed": auto_routed,
                "latency_ms": round(latency_ms, 3),
            }
        )
        return PredictResponse(
            request_id=request_id,
            model_backend=payload.model_backend,
            model_version=backend.version,
            severity=prediction.label,
            confidence=prediction.confidence,
            product_area=product_area,
            routed_queue=queue,
            auto_routed=auto_routed,
            confidence_threshold=threshold,
            probabilities=prediction.probabilities,
            input_tokens=prediction.input_tokens,
            latency_ms=round(latency_ms, 3),
        )

    return app


app = create_app()
