# Benchmark results

_Held-out test split: 300 tickets (seed 42). Latency: batch size 1, end-to-end (sanitise + tokenise + inference), 200 requests after warm-up, CPU `x86_64` x2, Python 3.13.18. Generated 2026-12-02._

| Model | Macro-F1 | P1 Outage Recall | P50 latency (ms) | P95 latency (ms) | Auto-routed (conf >= 0.70) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LogReg (baseline) | 0.950 | 0.983 | 1.1 | 1.5 | 94.0% |
| DistilBERT (fine-tuned) | n/a | n/a | n/a | n/a | n/a |

> DistilBERT (fine-tuned): not evaluated (no trained artifacts; run `make train`).
