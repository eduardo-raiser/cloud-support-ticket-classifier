"""End-to-end smoke test of the DistilBERT path via ``--fast-dev-run``.

Needs torch + transformers (installed in CI via the ``ml`` extra); skipped otherwise. Uses the
tiny offline model, so there is no network access and no GPU requirement.
"""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from src import train_transformer  # noqa: E402
from src.config import SEVERITY_LABELS  # noqa: E402
from src.drift_monitor import load_reference  # noqa: E402
from src.inference import DISTILBERT_DIRNAME, DistilBertBackend  # noqa: E402

TEXT = "RESOURCE_EXHAUSTED HTTP 429 on every online prediction request, production is down"


@pytest.fixture(scope="module")
def fast_model_dir(tickets_path, tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts") / DISTILBERT_DIRNAME
    train_transformer.train(tickets_path, out, fast_dev_run=True)
    return out


def test_fast_dev_run_finishes_within_budget_and_writes_artifacts(fast_model_dir):
    meta = json.loads((fast_model_dir / "meta.json").read_text())
    assert meta["fast_dev_run"] is True
    assert meta["epochs"] == 1 and meta["n_train"] == train_transformer.FAST_TRAIN_ROWS
    assert meta["train_seconds"] < 30  # the documented CPU-only CI budget
    assert (fast_model_dir / "config.json").exists()
    assert (fast_model_dir / "tokenizer.json").exists()
    assert (fast_model_dir.parent / "reference_distilbert.json").exists()


def test_saved_model_reloads_and_predicts(fast_model_dir):
    backend = DistilBertBackend.load(fast_model_dir)
    assert backend.fast_dev_run is True
    pred = backend.predict(TEXT)
    assert pred.label in SEVERITY_LABELS
    assert 0.0 < pred.confidence <= 1.0
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert 0 < pred.input_tokens <= backend.max_length


def test_batch_prediction_handles_padding_and_truncation(fast_model_dir):
    backend = DistilBertBackend.load(fast_model_dir)
    texts = ["short ticket about iam", "very long ticket " * 400, TEXT]
    preds = backend.predict_batch(texts, batch_size=2)
    assert len(preds) == 3
    assert preds[1].input_tokens == backend.max_length  # truncated, not crashed
    assert preds[0].input_tokens < preds[1].input_tokens


def test_drift_reference_is_written_for_the_transformer(fast_model_dir):
    ref = load_reference(fast_model_dir.parent, "distilbert")
    assert ref["backend"] == "distilbert" and ref["n_reference"] > 0


def test_fast_dev_run_refuses_to_clobber_a_fully_trained_model(tickets_path, tmp_path):
    out = tmp_path / DISTILBERT_DIRNAME
    out.mkdir()
    (out / "meta.json").write_text(json.dumps({"fast_dev_run": False}))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        train_transformer.train(tickets_path, out, fast_dev_run=True)


def test_api_can_serve_the_distilbert_backend(fast_model_dir, baseline_artifacts, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    import shutil

    from fastapi.testclient import TestClient

    from src.api.main import create_app
    from src.config import Settings

    shutil.copytree(fast_model_dir, baseline_artifacts / DISTILBERT_DIRNAME, dirs_exist_ok=True)
    settings = Settings(artifacts_dir=baseline_artifacts, telemetry_path=tmp_path / "t.jsonl")
    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
        assert health["backends"]["distilbert"]["ready"] is True
        assert health["backends"]["distilbert"]["fast_dev_run"] is True
        res = client.post("/predict", json={"text": TEXT, "model_backend": "distilbert"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["model_backend"] == "distilbert"
        assert body["severity"] in SEVERITY_LABELS
        # A random-init smoke model is never confident: the gate must catch it.
        assert body["routed_queue"] == "MANUAL_TRIAGE_QUEUE"
