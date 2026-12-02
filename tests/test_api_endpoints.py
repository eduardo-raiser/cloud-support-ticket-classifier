"""Endpoint tests. Skipped automatically if fastapi/httpx are not installed."""

import json
from collections.abc import Sequence

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import create_app  # noqa: E402
from src.config import (  # noqa: E402
    MANUAL_TRIAGE_QUEUE,
    PRODUCT_AREAS,
    SEVERITY_LABELS,
    SEVERITY_QUEUES,
    Settings,
)
from src.inference import BaselineBackend, Prediction  # noqa: E402

TEXT = "CrashLoopBackOff on every replica of checkout-api in prod. All customers affected."


class StubBackend:
    """Fixed-confidence backend so routing logic is tested exactly, not statistically."""

    def __init__(self, name="baseline", label="P1_Critical_Outage", confidence=0.95):
        self.name = name
        self.version = f"stub-{name}"
        self.label = label
        self.confidence = confidence
        self.calls = 0

    def predict(self, text: str) -> Prediction:
        self.calls += 1
        rest = (1 - self.confidence) / 2
        probs = {lbl: rest for lbl in SEVERITY_LABELS}
        probs[self.label] = self.confidence
        return Prediction(self.label, self.confidence, probs, input_tokens=len(text.split()))

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        return [self.predict(t) for t in texts]

    def predict_product_area(self, text: str) -> str:
        return "GKE_Kubernetes"


def settings_for(tmp_path, threshold=0.70) -> Settings:
    return Settings(
        artifacts_dir=tmp_path,
        confidence_threshold=threshold,
        telemetry_path=tmp_path / "telemetry.jsonl",
        load_distilbert=False,
    )


@pytest.fixture
def client_for(tmp_path):
    """Factory: ``client_for(backends=..., threshold=...)`` -> context-managed TestClient."""
    clients = []

    def factory(backends=None, threshold=0.70, settings=None):
        app = create_app(settings or settings_for(tmp_path, threshold), backends=backends)
        client = TestClient(app)
        client.__enter__()  # runs the lifespan (model loading)
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


# ------------------------------------------------------------------------------- /health
def test_health_ok_with_baseline_and_optional_distilbert_missing(client_for):
    res = client_for(backends={"baseline": StubBackend()}).get("/health")
    body = res.json()
    assert res.status_code == 200 and body["status"] == "ok"
    assert body["confidence_threshold"] == 0.70
    assert body["backends"]["baseline"] == {
        "ready": True, "version": "stub-baseline", "detail": None, "fast_dev_run": None,
    }  # fmt: skip
    assert body["backends"]["distilbert"]["ready"] is False


def test_health_is_503_when_baseline_is_missing(client_for):
    res = client_for(backends={}).get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "degraded"


def test_health_reports_why_artifacts_are_missing(client_for, tmp_path):
    # No injected backends -> lifespan really tries to load from an empty artifacts dir.
    res = client_for(settings=settings_for(tmp_path)).get("/health")
    assert res.status_code == 503
    assert "make train" in res.json()["backends"]["baseline"]["detail"]
    assert "disabled" in res.json()["backends"]["distilbert"]["detail"]


# ------------------------------------------------------------------------------ /predict
def test_predict_with_real_trained_baseline(client_for, baseline_artifacts, tmp_path):
    settings = Settings(
        artifacts_dir=baseline_artifacts,
        telemetry_path=tmp_path / "t.jsonl",
        load_distilbert=False,
    )
    res = client_for(settings=settings).post("/predict", json={"text": TEXT})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["severity"] in SEVERITY_LABELS
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["product_area"] in PRODUCT_AREAS
    assert body["model_backend"] == "baseline"
    assert body["routed_queue"] in {MANUAL_TRIAGE_QUEUE, *SEVERITY_QUEUES.values()}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["input_tokens"] > 0 and body["latency_ms"] > 0


def test_confident_prediction_is_routed_to_its_severity_queue(client_for):
    client = client_for(backends={"baseline": StubBackend(confidence=0.95)})
    body = client.post("/predict", json={"text": TEXT}).json()
    assert body["routed_queue"] == "P1_ONCALL_QUEUE"
    assert body["auto_routed"] is True and body["severity"] == "P1_Critical_Outage"


def test_low_confidence_falls_back_to_manual_triage(client_for):
    client = client_for(backends={"baseline": StubBackend(confidence=0.55)})
    body = client.post("/predict", json={"text": TEXT}).json()
    assert body["routed_queue"] == "MANUAL_TRIAGE_QUEUE"
    assert body["auto_routed"] is False
    assert body["severity"] == "P1_Critical_Outage"  # the model's guess is still surfaced
    assert body["confidence_threshold"] == 0.70


@pytest.mark.parametrize(
    ("confidence", "queue"),
    [(0.6999, "MANUAL_TRIAGE_QUEUE"), (0.70, "P1_ONCALL_QUEUE"), (0.7001, "P1_ONCALL_QUEUE")],
)
def test_threshold_boundary_is_strictly_less_than(client_for, confidence, queue):
    client = client_for(backends={"baseline": StubBackend(confidence=confidence)})
    assert client.post("/predict", json={"text": TEXT}).json()["routed_queue"] == queue


def test_threshold_is_configurable(client_for):
    backends = {"baseline": StubBackend(confidence=0.8)}
    strict = client_for(backends=backends, threshold=0.9)
    assert (
        strict.post("/predict", json={"text": TEXT}).json()["routed_queue"] == MANUAL_TRIAGE_QUEUE
    )


def test_backend_selection(client_for):
    client = client_for(
        backends={
            "baseline": StubBackend("baseline", "P2_Degraded_Performance", 0.9),
            "distilbert": StubBackend("distilbert", "P1_Critical_Outage", 0.99),
        }
    )
    a = client.post("/predict", json={"text": TEXT, "model_backend": "baseline"}).json()
    b = client.post("/predict", json={"text": TEXT, "model_backend": "distilbert"}).json()
    assert (a["severity"], a["model_version"]) == ("P2_Degraded_Performance", "stub-baseline")
    assert (b["severity"], b["model_version"]) == ("P1_Critical_Outage", "stub-distilbert")
    # Product area always comes from the baseline head.
    assert b["product_area"] == "GKE_Kubernetes"


def test_unavailable_backend_is_a_503_with_a_reason(client_for):
    client = client_for(backends={"baseline": StubBackend()})
    res = client.post("/predict", json={"text": TEXT, "model_backend": "distilbert"})
    assert res.status_code == 503
    assert "distilbert" in res.json()["detail"]


def test_pii_is_masked_before_it_reaches_the_model(client_for):
    seen = []

    class Spy(StubBackend):
        def predict(self, text):
            seen.append(text)
            return super().predict(text)

    client = client_for(backends={"baseline": Spy()})
    client.post(
        "/predict",
        json={"text": "HTTP 429 from 10.1.2.3, contact maria@acme.com, projects/123456789012/x"},
    )
    assert seen == ["HTTP 429 from [IP_ADDRESS], contact [EMAIL], projects/[PROJECT_NUMBER]/x"]


def test_models_are_loaded_once_at_startup_not_per_request(
    client_for, baseline_artifacts, tmp_path, monkeypatch
):
    loads = []
    real_load = BaselineBackend.load.__func__

    def counting_load(cls, directory):
        loads.append(directory)
        return real_load(cls, directory)

    monkeypatch.setattr(BaselineBackend, "load", classmethod(counting_load))
    settings = Settings(
        artifacts_dir=baseline_artifacts, telemetry_path=tmp_path / "t.jsonl", load_distilbert=False
    )
    client = client_for(settings=settings)
    for _ in range(5):
        assert client.post("/predict", json={"text": TEXT}).status_code == 200
    assert len(loads) == 1


# ------------------------------------------------------------------- malformed input
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"text": ""},
        {"text": "            "},
        {"text": "short"},
        {"text": 42},
        {"text": None},
        {"text": ["a list", "of strings"]},
        {"text": "x" * 20_001},
        {"text": TEXT, "model_backend": "gpt-5"},
        {"text": TEXT, "model_backend": 7},
        {"text": TEXT, "extra_field": True},
    ],
)
def test_malformed_payloads_return_422_and_never_reach_a_model(client_for, payload):
    stub = StubBackend()
    res = client_for(backends={"baseline": stub}).post("/predict", json=payload)
    assert res.status_code == 422
    assert res.json()["detail"]  # structured validation errors
    assert stub.calls == 0


def test_non_json_body_is_rejected(client_for):
    client = client_for(backends={"baseline": StubBackend()})
    res = client.post(
        "/predict", content=b"this is not json", headers={"content-type": "application/json"}
    )
    assert res.status_code == 422


def test_wrong_method_and_unknown_route(client_for):
    client = client_for(backends={"baseline": StubBackend()})
    assert client.get("/predict").status_code == 405
    assert client.get("/nope").status_code == 404


# -------------------------------------------------------------------------- telemetry
def test_telemetry_logs_confidence_and_token_length_but_never_raw_text(client_for, tmp_path):
    client = client_for(backends={"baseline": StubBackend(confidence=0.55)})
    secret = "maria.garcia@acme-retail.com"
    client.post("/predict", json={"text": f"{TEXT} Contact {secret}"})
    client.post("/predict", json={"text": TEXT})

    raw = (tmp_path / "telemetry.jsonl").read_text()
    lines = [json.loads(line) for line in raw.splitlines()]
    assert len(lines) == 2
    first = lines[0]
    assert first["confidence"] == 0.55 and first["input_tokens"] > 0
    assert first["routed_queue"] == MANUAL_TRIAGE_QUEUE and first["auto_routed"] is False
    assert {"ts", "request_id", "backend", "model_version", "latency_ms", "input_chars"} <= set(
        first
    )
    assert secret not in raw and "CrashLoopBackOff" not in raw


def test_rejected_requests_are_not_logged(client_for, tmp_path):
    client = client_for(backends={"baseline": StubBackend()})
    client.post("/predict", json={"text": ""})
    assert not (tmp_path / "telemetry.jsonl").exists()


def test_telemetry_can_be_disabled(client_for, tmp_path):
    settings = Settings(artifacts_dir=tmp_path, telemetry_path=None, load_distilbert=False)
    client = client_for(backends={"baseline": StubBackend()}, settings=settings)
    assert client.post("/predict", json={"text": TEXT}).status_code == 200
    assert list(tmp_path.glob("*.jsonl")) == []
