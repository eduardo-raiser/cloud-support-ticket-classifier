# Cloud Support Ticket Classifier

**Route cloud support tickets to the right queue in ~1 ms, and send anything the model is unsure about to a human.**

A production-style ML service that reads a raw support ticket (error strings, stack traces, job IDs, customer PII and all), predicts its **severity tier** (`P1_Critical_Outage`, `P2_Degraded_Performance`, `P3_General_Guidance`) and **product area** (BigQuery, GKE, IAM, Networking, Vertex AI), and either auto-routes it or falls back to `MANUAL_TRIAGE_QUEUE` when confidence is below 0.70.

It benchmarks a fast **TF-IDF + logistic regression** baseline against a fine-tuned **DistilBERT**, serves both behind **FastAPI**, and watches for **data drift** (PSI + out-of-vocabulary rate) so you find out when tickets stop looking like the training data.

| What an engineering leader cares about | How this repo answers it |
|---|---|
| Will it miss real outages? | P1 recall is a first-class metric, reported next to Macro-F1; the loss is class-weighted toward P1. |
| What does it cost to run? | Baseline: ~1 ms/request on one CPU core and a 279 KB model file. DistilBERT is opt-in, and its cost is measured by the same harness ([ADR-001](docs/adr/001-baseline-vs-bert.md)). |
| Is customer data safe? | IPs, project numbers and e-mails are masked before any model, log or vocabulary sees them. Raw ticket text is never written to telemetry. |
| How do we know when it goes stale? | `make drift` compares live traffic with the training baseline and raises a structured `DATA_DRIFT_DETECTED` alert at PSI > 0.20. |
| Can I trust the repo? | Lint + 100+ tests in CI; deterministic data (seed 42); one command per stage. |

> **Read before quoting any number.** All data is synthetic. It is realistic in *form* (GCP error enums, BigQuery/Vertex job IDs, IPs, stack traces) but its labels are partly keyword-driven, so scores here demonstrate the pipeline and the trade-off methodology, **not** accuracy you should expect on real tickets. The DistilBERT row below is **pending**: this repo was assembled in an environment without PyTorch, so only the baseline was benchmarked. CI runs DistilBERT through a smoke path (`--fast-dev-run`); run `make train evaluate` to fill in the real comparison.

## Results

Held-out test split: 300 tickets (stratified 70/15/15 split, seed 42). Latency is single-request (batch size 1), end-to-end (sanitise + tokenise + inference), 200 requests after warm-up, measured on a 2-vCPU x86_64 sandbox. Regenerate with `make evaluate`; the table is also written to [`docs/benchmarks.md`](docs/benchmarks.md).

| Model | Macro-F1 | P1 Outage Recall | P50 latency (ms) | P95 latency (ms) | Auto-routed (conf ≥ 0.70) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg (baseline) | 0.950 | 0.983 | 1.1 | 1.5 | 94.0% |
| DistilBERT (fine-tuned) | pending, run `make train evaluate` | | | | |

Product-area classification (baseline head, validation split): Macro-F1 1.000, as expected, since area is lexically obvious (`bigquery`, `gke`, `iam`, ...). Severity is the hard, valuable problem and is what the benchmark measures.

**Drift check on `data/drift_batch.jsonl`** (200 tickets about products and error enums the model has never seen):

| Signal | Training reference | Drift batch | Verdict |
|---|---:|---:|---|
| PSI on prediction confidence | n/a | **3.20** (alert threshold 0.20) | `ALERT` |
| Out-of-vocabulary token rate | 0.7% | **48.7%** | |
| Tickets clearing the 0.70 gate | 93% | **46.5%** | manual-triage load rises from 7% to 53.5% of tickets |
| PSI on an unseen *in-distribution* holdout | n/a | 0.05 | `OK`, no false alarm |

## Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline: make data / train / evaluate"]
        GEN["generate_synthetic_data.py<br/>2,000 tickets + 200 drift rows"] --> PRE["preprocess.py<br/>mask IP, project no., email"]
        PRE --> TB["train_baseline.py<br/>TF-IDF + LogReg"]
        PRE --> TT["train_transformer.py<br/>DistilBERT fine-tune"]
        TB --> ART[("artifacts/<br/>models + drift reference")]
        TT --> ART
        ART --> EVAL["evaluate.py<br/>Macro-F1, P1 recall, P50/P95"]
    end

    subgraph ONLINE["Online: make serve"]
        CLIENT["Ticketing system"] -->|"POST /predict"| API["FastAPI service<br/>models loaded once (lifespan)"]
        API --> SAN["sanitize PII"]
        SAN --> SEL{"model_backend"}
        SEL -->|baseline| BL["TF-IDF + LogReg"]
        SEL -->|distilbert| DB["DistilBERT"]
        BL --> GATE{"confidence >= 0.70 ?"}
        DB --> GATE
        GATE -->|yes| QUEUE["P1 / P2 / P3 queue"]
        GATE -->|no| MAN["MANUAL_TRIAGE_QUEUE"]
        API -.-> TEL[("telemetry.jsonl<br/>confidence + token length")]
    end

    ART -.->|"loaded at startup"| API
    DRIFT[("drift_batch.jsonl")] --> MON["drift_monitor.py<br/>PSI + OOV rate"]
    ART -.->|"training reference"| MON
    MON -->|"PSI > 0.20"| ALERT["DATA_DRIFT_DETECTED alert"]
```

## Quickstart

Requires Python 3.12+. The baseline, API, drift monitor and most tests need **no PyTorch**.

```bash
git clone <this-repo> && cd cloud-support-ticket-classifier
python3.12 -m venv .venv && source .venv/bin/activate

# Option A: baseline only (fast, ~1 min)
pip install -e ".[dev]"
make data train-baseline evaluate test

# Option B: everything, including DistilBERT (CPU wheels keep the download small)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[ml,dev]"
make data
make train FAST=1      # DistilBERT smoke run: 1 epoch, tiny offline model, < 30 s, no GPU/network
make train             # real fine-tune of distilbert-base-uncased (downloads ~260 MB; GPU optional)
make evaluate          # fills in the benchmark table
make test

make serve             # http://localhost:8000/docs
make drift             # exits 2 when PSI > 0.20
```

| Target | What it does |
|---|---|
| `make data` | Generate 2,000 tickets, a 200-row drift batch and the 20-row sample (deterministic, seed 42) |
| `make train` | Train baseline **and** DistilBERT (`FAST=1` for the CPU smoke run) |
| `make evaluate` | Macro-F1, P1 recall, P50/P95 latency table → `docs/benchmarks.md` |
| `make test` | `pytest` (preprocessing, data, baseline, API, drift, DistilBERT smoke) |
| `make serve` | Run the FastAPI service with uvicorn |
| `make drift` | PSI + OOV check on `data/drift_batch.jsonl` |
| `make lint` | `ruff check` + `ruff format --check` |

### Calling the API

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' -d '{
  "text": "SEV1: GKE cluster prod-gke-us-central1 down. CrashLoopBackOff on every replica of checkout-api, all customers affected, on-call paged. Node 10.12.4.7 unreachable. Contact maria@acme.com",
  "model_backend": "baseline"
}'
```

```json
{
  "request_id": "9f1c2b7e4a8d4c0e8a51b3d7f6e20a14",
  "model_backend": "baseline",
  "model_version": "tfidf-logreg-v1",
  "severity": "P1_Critical_Outage",
  "confidence": 0.8922,
  "product_area": "GKE_Kubernetes",
  "routed_queue": "P1_ONCALL_QUEUE",
  "auto_routed": true,
  "confidence_threshold": 0.7,
  "probabilities": {"P1_Critical_Outage": 0.8922, "P2_Degraded_Performance": 0.0464, "P3_General_Guidance": 0.0614},
  "input_tokens": 26,
  "latency_ms": 1.082
}
```

A vague ticket ("Seeing some errors on our service sometimes, not sure what is going on") gets `severity: P2_Degraded_Performance` at confidence **0.69**, which is below the gate, so the response carries `"routed_queue": "MANUAL_TRIAGE_QUEUE"` and `"auto_routed": false`. The model's best guess is still returned to help the human.

| Endpoint | Behaviour |
|---|---|
| `POST /predict` | `text` (10-20,000 chars, whitespace-trimmed) + `model_backend` (`baseline` \| `distilbert`). Unknown fields, wrong types, empty or oversized text → `422`. Unavailable backend → `503` with the reason. |
| `GET /health` | Per-backend readiness and version. `503` if the baseline is not loaded; DistilBERT is optional. |

Configuration (environment variables): `ARTIFACTS_DIR` (default `./artifacts`), `CONFIDENCE_THRESHOLD` (`0.70`), `TELEMETRY_PATH` (`./logs/telemetry.jsonl`, empty to disable), `LOAD_DISTILBERT` (`true`).

### Docker

```bash
docker build -t ticket-classifier .                          # baseline baked in, no PyTorch
docker run -p 8000:8000 ticket-classifier

docker build --build-arg INSTALL_ML=true -t ticket-classifier:ml .   # + DistilBERT support
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" ticket-classifier:ml
```

## How it works

**Preprocessing** (`src/preprocess.py`) masks IPv4/IPv6 addresses → `[IP_ADDRESS]`, 12-digit project numbers (bare, labelled, or in `projects/<n>/...` paths) → `[PROJECT_NUMBER]`, service-account addresses → `[SERVICE_ACCOUNT]` and all other e-mails → `[EMAIL]`. Technical signal is deliberately preserved: `HTTP 429`, `CrashLoopBackOff`, `RESOURCE_EXHAUSTED`, `exit code 137` and friends reach the model intact. Timestamps, MAC addresses and version strings are not mistaken for IPs.

**Models.** The baseline is a TF-IDF (1-2 grams, underscores kept so error enums stay whole tokens) + class-balanced logistic regression, with a second head for product area. DistilBERT is fine-tuned with a plain PyTorch loop (class-weighted loss, AdamW, linear warm-up/decay). `--fast-dev-run` swaps in a tiny random-init DistilBERT and a locally trained WordPiece tokenizer so CI exercises train → save → reload → serve in seconds, offline; it writes `fast_dev_run: true` into the model metadata and `evaluate.py` labels its row as a smoke model.

**Confidence gate.** `confidence < 0.70` → `MANUAL_TRIAGE_QUEUE`; a score exactly at 0.70 is trusted. Even a low-confidence "P1" goes to a human rather than being silently dropped.

**Telemetry.** One JSON line per prediction: timestamp, request ID, backend, model version, predicted label, confidence, input token count, routing decision, latency. No ticket text.

**Drift monitoring** (`src/drift_monitor.py`). At training time each model snapshots its validation-set confidence distribution, the training vocabulary and the validation OOV rate. `make drift` scores a batch and computes:

- **PSI** over 10 fixed-width confidence bins (`< 0.10` stable, `0.10-0.20` moderate, `> 0.20` alert). The report includes the expected noise floor, because PSI on small samples is biased upward (about `9 × (1/n_ref + 1/n_cur)`) and a 90-row comparison can "alert" on pure noise.
- **OOV token rate** plus the top unseen tokens, which usually says *what* changed (here: `agent`, `tenant`, `ambient`, `mcptoolerror`).

```json
{"alert": "DATA_DRIFT_DETECTED", "level": "CRITICAL", "metric": "psi_confidence", "value": 3.2038,
 "threshold": 0.2, "backend": "baseline", "n_current": 200, "oov_rate": 0.4872,
 "top_oov_tokens": ["agent", "tenant", "ambient", "srv", "agents", "session_id", "mcptoolerror", "cheers", "guild", "ping"],
 "action": "Review recent tickets, then retrain or extend the labelled set."}
```

An early version of the drift batch reused familiar urgency phrasing and only reached PSI 0.11 even though 41% of tokens were unseen: a TF-IDF model stays confident when a few known words dominate. **OOV rate is the earlier, more sensitive signal; confidence PSI catches the cases where drift actually hurts the model.** Monitor both.

## Repository layout

```
cloud-support-ticket-classifier/
├── data/
│   ├── generate_synthetic_data.py   # deterministic generator (seed=42, stdlib only)
│   ├── sample_tickets.jsonl         # 20 committed rows, stratified
│   ├── raw/tickets.jsonl            # generated: 2,000 tickets      (git-ignored)
│   └── drift_batch.jsonl            # generated: 200 OOD tickets    (git-ignored)
├── src/
│   ├── preprocess.py                # PII masking, shared tokenizer
│   ├── train_baseline.py            # TF-IDF + LogReg -> joblib
│   ├── train_transformer.py         # DistilBERT fine-tune, --fast-dev-run
│   ├── evaluate.py                  # Macro-F1, P1 recall, P50/P95 -> Markdown
│   ├── inference.py                 # backends + confidence gate (shared by API/eval/drift)
│   ├── drift_monitor.py             # PSI + OOV, structured alerts
│   ├── data.py, config.py           # loading/splitting, constants, settings
│   └── api/{main.py, schemas.py}    # FastAPI app factory, Pydantic v2 contracts
├── tests/                           # pytest: preprocessing, data, baseline, API, drift, DistilBERT smoke
├── docs/adr/001-baseline-vs-bert.md # latency/cost vs accuracy decision record
├── .github/workflows/ci.yml         # ruff + pytest on every push/PR
├── Dockerfile  Makefile  pyproject.toml
```

## Testing & CI

CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check` and `pytest` on Python 3.12 with CPU-only PyTorch, then runs the CLI end to end and asserts that the drift monitor really does exit with code 2 on the drift batch. The suite covers every PII regex (including false-positive guards such as timestamps and version strings), data determinism, the baseline, the confidence-gate boundary (`0.6999` vs `0.70`), API validation (11 malformed-payload shapes), telemetry privacy, drift statistics and alert structure, and the DistilBERT train → reload → serve path.

## Limitations & next steps

- **Synthetic data.** Replace `data/raw/tickets.jsonl` with real, consented, labelled tickets before drawing any accuracy conclusion. The generator injects language noise and shares error strings across tiers so the task is not trivially separable, but it is still far cleaner than real text.
- **DistilBERT benchmark pending** (see the note at the top); run `make train evaluate`.
- **Calibration.** The 0.70 gate assumes confidences mean something. Check a reliability diagram and tune the threshold on real data against the cost of a human review versus a mis-route.
- **Not included:** authentication, rate limiting, model registry, request batching, and an automated retrain trigger wired to the drift alert.

See [ADR-001](docs/adr/001-baseline-vs-bert.md) for why the baseline is the default backend and what evidence would flip that decision.

## License

[MIT](LICENSE) © 2026 Eduardo Godinez
