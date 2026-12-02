# ADR-001: TF-IDF baseline as the default severity model; DistilBERT as an opt-in backend

- **Status:** Accepted (provisional, pending the DistilBERT benchmark on real data; see "Revisit when")
- **Date:** 2026-12-02
- **Deciders:** Project owner
- **Scope:** Which model serves `POST /predict` by default, and why both are kept.

## Context

The service must decide, for each incoming support ticket, how urgent it is (`P1_Critical_Outage`, `P2_Degraded_Performance`, `P3_General_Guidance`) so it can be routed to the right queue. The costs of getting it wrong are asymmetric:

- A **missed P1** (an outage routed as P2/P3) is the worst outcome: nobody is paged. P1 recall is therefore the primary quality metric, ahead of overall accuracy.
- A **false P1** wastes on-call attention but is recoverable.
- A **low-confidence prediction** is cheap to hand to a human via `MANUAL_TRIAGE_QUEUE`, so the model does not have to be right about everything. It has to know when it is unsure.

Two model families were candidates. Both are implemented, trained on the same split, and scored by the same harness (`make evaluate`), so the comparison is like-for-like.

## Decision drivers

1. P1 recall and Macro-F1 on a held-out set.
2. Single-request latency (P50 and P95). Triage sits in the ticket-creation path, so tail latency matters more than throughput.
3. Cost to serve: CPU-seconds per million tickets, artifact size, cold-start time, and whether a GPU is needed.
4. Operational risk: ease of retraining after drift, reproducibility, explainability when an agent asks "why did it call this P1?".
5. Dependency footprint: the API image and CI should not require PyTorch unless it earns its keep.

## Options considered

### A. TF-IDF (1-2 grams) + class-balanced Logistic Regression

- Strong on this domain because the signal is largely lexical: error enums (`RESOURCE_EXHAUSTED`), Kubernetes reasons (`CrashLoopBackOff`), and urgency phrases ("all customers affected"). The tokenizer keeps underscores so enums remain single features.
- Fits in well under a second on a laptop; retraining after drift is a non-event.
- Coefficients are inspectable, which makes mistakes explainable to a support lead.
- Weaknesses: no notion of word order or paraphrase; stays confident on text that shares a few strong known words with the training data (observed in this repo: PSI 0.11 despite 41% unseen tokens before the drift batch was made more extreme).

### B. Fine-tuned `distilbert-base-uncased`

- A 66M-parameter transformer: contextual, handles paraphrase, negation ("*not* an outage") and unseen vocabulary through sub-word pieces. Typically the stronger choice when labels depend on meaning rather than keywords.
- Needs PyTorch + `transformers` in the serving image, a ~250 MB model directory, and (for fine-tuning at realistic data volumes) ideally a GPU.
- Inference is orders of magnitude more compute per request than a sparse linear model, and latency grows with ticket length (stack traces are long; we truncate at 256 tokens, which can cut off the most informative line).
- Harder to explain; harder to retrain quickly when drift fires.

### C. Larger encoders or an LLM zero-shot classifier (not built)

Rejected for now: per-request latency and cost are higher still, and nothing in the data suggests the task needs it. Worth revisiting only if A and B both plateau on real tickets.

## Measured comparison

Same 300-ticket held-out split, batch size 1, end-to-end latency, 2-vCPU CPU sandbox (`docs/benchmarks.md`, regenerate with `make evaluate`):

| | A. TF-IDF + LogReg | B. DistilBERT |
|---|---:|---:|
| Macro-F1 | **0.950** | pending (`make train evaluate`) |
| P1 Outage Recall | **0.983** | pending |
| P50 / P95 latency | **1.1 ms / 1.5 ms** | pending |
| Model artifact | **279 KB** | ~250 MB (expected for the base checkpoint; verify with `du -sh artifacts/distilbert`) |
| CPU-seconds per 1M requests | **~1,100** (1.1 ms × 10⁶) | `p50_ms × 1,000` once measured |
| GPU required | no | no for inference; recommended for fine-tuning |
| Retrain time | ~0.4 s | minutes (CPU) to seconds (GPU), plus download |
| Extra dependencies in serving image | none | `torch`, `transformers` |

**Caveat on the evidence.** The data is synthetic and its labels are partly keyword-driven, which flatters option A. The baseline's strong score here is not evidence that it will hold on real tickets, and the DistilBERT numbers are not yet measured. This ADR therefore records a **decision procedure** as much as a decision.

## Decision

1. **Serve the baseline by default** (`model_backend` defaults to `"baseline"`). It meets the P1-recall goal on the benchmark at a very small compute cost (about 1 ms per request; the exact ratio to DistilBERT is pending the benchmark), and it lets the base image stay small and PyTorch-free.
2. **Keep DistilBERT as a first-class, opt-in backend** behind the same interface, loaded only if its artifacts and the `ml` extra are present. `/health` reports its readiness, and a missing model never takes the API down.
3. **Always serve product area from the baseline.** It scores 1.000 Macro-F1 on this data; a transformer would add cost for no measurable gain.
4. **Gate on confidence, not on model size.** Both backends share the 0.70 threshold. A cheap model that knows when to defer to a human is worth more than an expensive one that must always answer.

## Consequences

**Positive**
- Sub-2 ms P95 leaves a large latency budget for the rest of the ticket-creation path; horizontal scaling is trivial.
- Retraining on drift is fast enough to be routine rather than an event.
- CI and local development work without a GPU or a 2 GB dependency tree. DistilBERT is still exercised end to end by `--fast-dev-run`.
- Deployment can start as baseline-only, with DistilBERT shadow-scored in parallel.

**Negative / risks**
- If real tickets are paraphrase-heavy, the baseline may leave accuracy on the table. Mitigated by the shared harness, which turns "should we switch?" into a measurement.
- Two backends means two things to monitor. Each writes its own drift reference (`reference_<backend>.json`).
- The baseline's confidence is not guaranteed to be calibrated; the 0.70 gate needs tuning against real labelled data and the relative costs of review vs. mis-routing.

## Revisit when

Promote DistilBERT to the default only if, on a real, held-out, recently sampled set, **all** hold:

1. **P1 recall** improves by at least **2 percentage points**, or Macro-F1 by at least **3 points**, over the baseline (the margin must exceed the run-to-run noise; compare across several seeds).
2. **P95 latency stays within the ticket-creation budget** on the production CPU class. Run `make evaluate` on that hardware; the numbers above are from a small sandbox.
3. The **cost per million requests** (`p50_ms × 1,000` CPU-seconds × your CPU price) is justified by the value of the recall gain, for example fewer unpaged outages or fewer human re-triages.
4. The model survives **shadow mode**: score live traffic with both models for at least two weeks and compare auto-route rate, disagreement cases reviewed by agents, and drift behaviour.

Also revisit if the drift monitor shows the baseline's OOV rate trending upward (new products, new error vocabulary): sub-word models degrade more gracefully than a fixed word vocabulary.
