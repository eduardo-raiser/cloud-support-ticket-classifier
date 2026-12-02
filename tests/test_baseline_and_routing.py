import json

import pytest
from sklearn.metrics import f1_score

from src.config import (
    MANUAL_TRIAGE_QUEUE,
    PRODUCT_AREAS,
    SEVERITY_LABELS,
    SEVERITY_QUEUES,
)
from src.data import load_tickets, split_dataset
from src.inference import BaselineBackend, route


@pytest.fixture(scope="module")
def backend(baseline_artifacts):
    return BaselineBackend.load(baseline_artifacts)


def test_training_writes_bundle_and_drift_reference(baseline_artifacts):
    assert (baseline_artifacts / "baseline.joblib").exists()
    reference = json.loads((baseline_artifacts / "reference_baseline.json").read_text())
    assert reference["backend"] == "baseline"
    assert reference["n_reference"] > 50 and len(reference["vocab"]) > 100
    assert 0.0 <= reference["oov_rate"] < 0.05


def test_baseline_beats_chance_by_a_wide_margin(backend, tickets_path):
    _, _, test = split_dataset(load_tickets(tickets_path))
    preds = backend.predict_batch([r["text"] for r in test])
    macro_f1 = f1_score([r["severity"] for r in test], [p.label for p in preds], average="macro")
    assert macro_f1 > 0.85


def test_error_enums_survive_into_the_model_vocabulary(baseline_artifacts):
    import joblib

    vocab = joblib.load(baseline_artifacts / "baseline.joblib")["severity"]["tfidf"].vocabulary_
    for token in ("resource_exhausted", "crashloopbackoff", "permission_denied"):
        assert token in vocab


def test_prediction_is_a_valid_distribution(backend):
    pred = backend.predict("CrashLoopBackOff on every replica of checkout-api, production down")
    assert pred.label in SEVERITY_LABELS
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.confidence == max(pred.probabilities.values())
    assert sum(pred.probabilities.values()) == pytest.approx(1.0)
    assert pred.input_tokens > 0


def test_product_area_head(backend, tickets_path):
    _, _, test = split_dataset(load_tickets(tickets_path))
    hits = sum(backend.predict_product_area(r["text"]) == r["product_area"] for r in test)
    assert hits / len(test) > 0.9
    assert backend.predict_product_area("anything at all") in PRODUCT_AREAS


def test_predict_batch_matches_single_predict(backend):
    texts = ["HTTP 429 RESOURCE_EXHAUSTED on queries", "How do I partition a table?"]
    batch = backend.predict_batch(texts)
    single = [backend.predict(t) for t in texts]
    assert [p.label for p in batch] == [p.label for p in single]
    assert backend.predict_batch([]) == []


def test_missing_artifacts_raise_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make train"):
        BaselineBackend.load(tmp_path)


class TestConfidenceGate:
    def test_below_threshold_goes_to_manual_triage(self):
        assert route("P1_Critical_Outage", 0.6999, 0.70) == (MANUAL_TRIAGE_QUEUE, False)

    def test_exactly_at_threshold_is_trusted(self):
        assert route("P1_Critical_Outage", 0.70, 0.70) == (
            SEVERITY_QUEUES["P1_Critical_Outage"],
            True,
        )

    @pytest.mark.parametrize("label", SEVERITY_LABELS)
    def test_confident_predictions_use_severity_queue(self, label):
        assert route(label, 0.95, 0.70) == (SEVERITY_QUEUES[label], True)

    def test_even_a_p1_prediction_is_triaged_when_unsure(self):
        queue, auto = route("P1_Critical_Outage", 0.40, 0.70)
        assert queue == MANUAL_TRIAGE_QUEUE and auto is False
