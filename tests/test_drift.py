import json

import numpy as np
import pytest

from src.data import load_tickets, split_dataset
from src.drift_monitor import (
    build_reference,
    check_drift,
    load_reference,
    main,
    oov_stats,
    psi,
)
from src.inference import BaselineBackend, Prediction


def _preds(confidences):
    return [Prediction("P2_Degraded_Performance", float(c), {}, 10) for c in confidences]


class TestPsi:
    def test_identical_distributions_score_zero(self):
        x = np.random.default_rng(0).beta(8, 1.5, 2000)
        assert psi(x, x) == pytest.approx(0.0, abs=1e-9)

    def test_resampling_the_same_distribution_is_stable(self):
        rng = np.random.default_rng(1)
        assert psi(rng.beta(8, 1.5, 3000), rng.beta(8, 1.5, 3000)) < 0.10

    def test_large_shift_exceeds_alert_threshold(self):
        rng = np.random.default_rng(2)
        assert psi(rng.beta(8, 1.5, 2000), rng.beta(2, 2, 2000)) > 0.20

    def test_empty_bins_do_not_blow_up(self):
        value = psi([0.95] * 100, [0.35] * 100)
        assert np.isfinite(value) and value > 0.20

    def test_confidence_of_exactly_one_is_counted(self):
        assert psi([1.0, 1.0, 0.9], [1.0, 0.95, 0.9]) < 0.5

    def test_empty_input_is_an_error(self):
        with pytest.raises(ValueError):
            psi([], [0.5])
        with pytest.raises(ValueError):
            psi([0.5], [])


class TestOov:
    def test_rate_and_top_tokens(self):
        stats = oov_stats(
            ["the cluster is down", "tpu_slice_preempted tpu_slice_preempted again"],
            vocab={"the", "cluster", "is", "down", "again"},
        )
        assert stats["n_tokens"] == 7 and stats["n_oov_tokens"] == 2
        assert stats["rate"] == pytest.approx(2 / 7)
        assert stats["top_oov_tokens"] == [{"token": "tpu_slice_preempted", "count": 2}]

    def test_numbers_and_empty_text_do_not_count(self):
        assert oov_stats(["429 12345"], {"x"})["rate"] == 0.0
        assert oov_stats([], {"x"})["rate"] == 0.0


class TestCheckDrift:
    @pytest.fixture
    def reference(self):
        rng = np.random.default_rng(3)
        texts = ["cluster node pool down"] * 50
        return build_reference("baseline", texts, texts, _preds(rng.beta(8, 1.5, 500)))

    def test_alert_is_structured_and_raised_above_threshold(self, reference, caplog):
        texts = ["agentic copilot meltdown"] * 40
        with caplog.at_level("WARNING", logger="drift_monitor"):
            report, alert = check_drift(reference, texts, _preds([0.4] * 40))
        assert report["status"] == "ALERT" and report["psi"]["breached"] is True
        assert alert["alert"] == "DATA_DRIFT_DETECTED"
        assert alert["level"] == "CRITICAL" and alert["metric"] == "psi_confidence"
        assert alert["value"] > alert["threshold"] == 0.20
        assert "agentic" in alert["top_oov_tokens"]
        assert any("DATA_DRIFT_DETECTED" in rec.message for rec in caplog.records)
        json.dumps(alert)  # must be JSON-serialisable for log pipelines

    def test_no_alert_on_matching_traffic(self, reference):
        rng = np.random.default_rng(4)
        report, alert = check_drift(
            reference, ["cluster node down"] * 300, _preds(rng.beta(8, 1.5, 300))
        )
        assert alert is None and report["status"] == "OK"

    def test_threshold_is_exclusive_and_configurable(self, reference):
        texts = ["cluster node"] * 40
        _, alert = check_drift(reference, texts, _preds([0.4] * 40), psi_threshold=1e9)
        assert alert is None

    def test_oov_surge_alone_downgrades_to_warn_not_alert(self, reference):
        rng = np.random.default_rng(5)
        report, alert = check_drift(
            reference, ["brand new terminology everywhere"] * 300, _preds(rng.beta(8, 1.5, 300))
        )
        assert alert is None
        assert report["status"] == "WARN" and report["oov"]["delta"] > 0.10

    def test_length_mismatch_is_rejected(self, reference):
        with pytest.raises(ValueError):
            check_drift(reference, ["a"], _preds([0.5, 0.6]))


def test_in_distribution_holdout_does_not_alert(baseline_artifacts, tickets_path):
    _, _, test = split_dataset(load_tickets(tickets_path))
    texts = [r["text"] for r in test]
    backend = BaselineBackend.load(baseline_artifacts)
    report, alert = check_drift(
        load_reference(baseline_artifacts, "baseline"), texts, backend.predict_batch(texts)
    )
    assert alert is None, report
    assert report["psi"]["value"] < 0.20
    assert report["oov"]["current_rate"] < 0.05


def test_drift_batch_raises_alert(baseline_artifacts, drift_path):
    texts = [r["text"] for r in load_tickets(drift_path)]
    backend = BaselineBackend.load(baseline_artifacts)
    report, alert = check_drift(
        load_reference(baseline_artifacts, "baseline"), texts, backend.predict_batch(texts)
    )
    assert alert is not None and alert["alert"] == "DATA_DRIFT_DETECTED"
    assert report["psi"]["value"] > 0.20
    assert report["oov"]["current_rate"] > 10 * report["oov"]["reference_rate"]
    assert (
        report["confidence"]["current_auto_route_rate"]
        < report["confidence"]["reference_auto_route_rate"]
    )


def test_report_exposes_noise_floor_and_sample_size_flag(baseline_artifacts, drift_path):
    texts = [r["text"] for r in load_tickets(drift_path)]
    backend = BaselineBackend.load(baseline_artifacts)
    reference = load_reference(baseline_artifacts, "baseline")
    report, _ = check_drift(reference, texts, backend.predict_batch(texts))
    expected = 9 * (1 / reference["n_reference"] + 1 / len(texts))
    assert report["psi"]["expected_noise_floor"] == pytest.approx(expected, abs=1e-4)
    assert report["psi"]["sample_size_ok"] is True  # 200 rows
    small, _ = check_drift(reference, texts[:20], backend.predict_batch(texts[:20]))
    assert small["psi"]["sample_size_ok"] is False


def test_cli_exit_codes_and_output(baseline_artifacts, drift_path, holdout_path, capsys):
    args = ["--artifacts-dir", str(baseline_artifacts), "--fail-on-alert"]
    assert main([*args, "--batch", str(drift_path)]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "ALERT"
    assert json.loads(captured.err.strip().splitlines()[-1])["alert"] == "DATA_DRIFT_DETECTED"

    # Without --fail-on-alert the same batch exits 0 (alert is still printed).
    assert main(["--artifacts-dir", str(baseline_artifacts), "--batch", str(drift_path)]) == 0
    capsys.readouterr()

    # Unseen but in-distribution data: clean exit even with --fail-on-alert.
    assert main([*args, "--batch", str(holdout_path)]) == 0
