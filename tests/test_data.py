import json
import re
from collections import Counter

from data.generate_synthetic_data import (
    AREAS,
    SEVERITIES,
    generate_drift_batch,
    generate_tickets,
    main,
    select_sample,
)
from src.config import PRODUCT_AREAS, SAMPLE_TICKETS_PATH, SEVERITY_LABELS
from src.data import load_tickets, split_dataset

FIELDS = {"ticket_id", "created_at", "product_area", "severity", "subject", "body"}


def test_label_sets_match_shared_config():
    assert AREAS == PRODUCT_AREAS
    assert SEVERITIES == SEVERITY_LABELS


def test_generator_is_deterministic():
    assert generate_tickets(300, seed=42) == generate_tickets(300, seed=42)
    assert generate_drift_batch(50) == generate_drift_batch(50)


def test_different_seed_changes_output():
    assert generate_tickets(100, seed=42) != generate_tickets(100, seed=7)


def test_default_volume_and_balance():
    rows = generate_tickets()
    assert len(rows) == 2000
    assert set(Counter(r["product_area"] for r in rows).values()) == {400}
    sev = Counter(r["severity"] for r in rows)
    assert sev == {
        "P1_Critical_Outage": 400,
        "P2_Degraded_Performance": 800,
        "P3_General_Guidance": 800,
    }
    assert len({r["ticket_id"] for r in rows}) == 2000


def test_schema():
    for row in generate_tickets(100) + generate_drift_batch(20):
        assert set(row) == FIELDS
        assert row["product_area"] in AREAS and row["severity"] in SEVERITIES
        assert row["subject"].strip() and row["body"].strip()


def test_tickets_embed_realistic_gcp_noise():
    blob = "\n".join(r["body"] for r in generate_tickets())
    assert re.search(r"\b10\.\d+\.\d+\.\d+\b", blob), "no IPv4 addresses"
    assert re.search(r"projects/\d{12}/", blob), "no project numbers"
    assert re.search(r"bquxjob_[0-9a-f]{8}_[0-9a-f]{11}", blob), "no BigQuery job ids"
    assert re.search(r"customJobs/\d{19}", blob), "no Vertex job ids"
    assert "Traceback (most recent call last)" in blob and "goroutine 1 [running]" in blob
    assert "HTTP 429" in blob and "CrashLoopBackOff" in blob and "RESOURCE_EXHAUSTED" in blob
    assert re.search(r"[\w.]+@[\w-]+\.com", blob), "no e-mail PII"


def test_error_strings_are_shared_across_severity_tiers():
    """Otherwise the task is trivially separable and benchmark numbers are meaningless."""
    tiers_with_crashloop = {
        r["severity"] for r in generate_tickets() if "CrashLoopBackOff" in r["body"]
    }
    assert len(tiers_with_crashloop) >= 2


def test_drift_batch_uses_unseen_terminology():
    train_vocab = set(
        re.findall(r"[a-z][a-z0-9_]+", " ".join(r["body"] for r in generate_tickets()).lower())
    )
    drift_text = " ".join(r["body"] for r in generate_drift_batch()).lower()
    drift_tokens = re.findall(r"[a-z][a-z0-9_]+", drift_text)
    oov = sum(t not in train_vocab for t in drift_tokens) / len(drift_tokens)
    assert len(generate_drift_batch()) == 200
    assert oov > 0.25
    for term in ("model_armor_policy_violation", "tpu_slice_preempted", "agentic"):
        assert term in drift_text


def test_sample_is_stratified():
    sample = select_sample(generate_tickets())
    assert len(sample) == 20
    assert {r["product_area"] for r in sample} == set(AREAS)
    assert {r["severity"] for r in sample} == set(SEVERITIES)
    assert Counter(r["product_area"] for r in sample) == dict.fromkeys(AREAS, 4)


def test_committed_sample_file_is_valid():
    rows = [json.loads(line) for line in SAMPLE_TICKETS_PATH.read_text().splitlines()]
    assert len(rows) == 20
    assert all(set(r) == FIELDS for r in rows)
    assert {r["product_area"] for r in rows} == set(AREAS)
    assert {r["severity"] for r in rows} == set(SEVERITIES)


def test_cli_writes_all_three_files(tmp_path):
    main(["--out-dir", str(tmp_path), "--n-tickets", "100", "--n-drift", "20"])
    counts = {
        p: sum(1 for _ in (tmp_path / p).open())
        for p in ("raw/tickets.jsonl", "drift_batch.jsonl", "sample_tickets.jsonl")
    }
    assert counts == {"raw/tickets.jsonl": 100, "drift_batch.jsonl": 20, "sample_tickets.jsonl": 20}


def test_split_is_deterministic_disjoint_and_stratified(tickets_path):
    rows = load_tickets(tickets_path)
    a, b = split_dataset(rows), split_dataset(rows)
    assert [[r["ticket_id"] for r in part] for part in a] == [
        [r["ticket_id"] for r in part] for part in b
    ]
    train, val, test = a
    ids = [r["ticket_id"] for part in a for r in part]
    assert len(ids) == len(set(ids)) == len(rows)
    assert abs(len(train) / len(rows) - 0.70) < 0.02
    for part in (train, val, test):
        share = Counter(r["severity"] for r in part)["P1_Critical_Outage"] / len(part)
        assert abs(share - 0.20) < 0.03


def test_load_tickets_attaches_sanitised_text(tickets_path):
    rows = load_tickets(tickets_path)
    assert all("text" in r for r in rows)
    assert not re.search(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", " ".join(r["text"] for r in rows))
