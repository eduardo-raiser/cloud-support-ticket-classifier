import json

from src.data import load_tickets, split_dataset
from src.evaluate import evaluate_backend, main, render_markdown
from src.inference import BaselineBackend


def test_evaluate_backend_metrics_are_sane(baseline_artifacts, tickets_path):
    _, _, test = split_dataset(load_tickets(tickets_path))
    res = evaluate_backend(BaselineBackend.load(baseline_artifacts), test, latency_n=30)
    assert 0.85 < res["macro_f1"] <= 1.0
    assert 0.0 <= res["p1_recall"] <= 1.0
    assert 0.0 < res["p50_ms"] <= res["p95_ms"]
    assert res["n"] == 30 and res["n_test"] == len(test)
    assert 0.0 <= res["auto_route_rate"] <= 1.0


def test_markdown_table_has_required_columns_and_handles_missing_backend():
    results = {
        "baseline": {
            "macro_f1": 0.95,
            "p1_recall": 0.98,
            "p50_ms": 0.5,
            "p95_ms": 0.9,
            "auto_route_rate": 0.94,
            "n": 200,
        },
        "distilbert": {"error": "no trained artifacts; run `make train`"},
    }
    md = render_markdown(results, 0.70, 300)
    for column in ("Macro-F1", "P1 Outage Recall", "P50 latency (ms)", "P95 latency (ms)"):
        assert column in md
    assert "| TF-IDF + LogReg (baseline) | 0.950 | 0.980 | 0.5 | 0.9 | 94.0% |" in md
    assert "| DistilBERT (fine-tuned) | n/a |" in md
    assert "no trained artifacts" in md


def test_fast_dev_model_is_labelled_as_a_smoke_test():
    results = {
        "distilbert": {
            "macro_f1": 0.2,
            "p1_recall": 0.0,
            "p50_ms": 5.0,
            "p95_ms": 7.0,
            "auto_route_rate": 0.0,
            "n": 10,
            "fast_dev_run": True,
        }
    }
    md = render_markdown(results, 0.70, 300)
    assert "smoke model" in md and "not meaningful" in md


def test_cli_writes_markdown_and_json(baseline_artifacts, tickets_path, tmp_path, capsys):
    out = tmp_path / "bench.md"
    main(
        [
            "--tickets", str(tickets_path),
            "--artifacts-dir", str(baseline_artifacts),
            "--latency-n", "20",
            "--out", str(out),
        ]
    )  # fmt: skip
    text = out.read_text()
    assert text.startswith("# Benchmark results") and "TF-IDF + LogReg" in text
    saved = json.loads((baseline_artifacts / "benchmark.json").read_text())
    assert "baseline" in saved
    capsys.readouterr()
