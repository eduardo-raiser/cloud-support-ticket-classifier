PY ?= python
# FAST=1 -> DistilBERT --fast-dev-run (1 epoch, tiny offline model, CPU, < 30 s)
TRANSFORMER_FLAGS := $(if $(FAST),--fast-dev-run,)
HOST ?= 0.0.0.0
PORT ?= 8000

.PHONY: help install data train train-baseline train-transformer evaluate drift test lint format serve clean

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-18s %s\n", $$1, $$2}'

install:  ## Install package + ML + dev dependencies
	$(PY) -m pip install -e ".[ml,dev]"

data:  ## Generate 2,000 tickets, 200 drift rows and the 20-row sample (seed=42)
	$(PY) data/generate_synthetic_data.py

train: train-baseline train-transformer  ## Train both models (FAST=1 for a quick DistilBERT smoke run)

train-baseline:  ## TF-IDF + LogisticRegression -> artifacts/baseline.joblib
	$(PY) -m src.train_baseline

train-transformer:  ## Fine-tune DistilBERT -> artifacts/distilbert/ (needs torch + transformers)
	$(PY) -m src.train_transformer $(TRANSFORMER_FLAGS)

evaluate:  ## Macro-F1, P1 recall, P50/P95 latency table -> docs/benchmarks.md
	$(PY) -m src.evaluate

drift:  ## PSI + OOV drift check on data/drift_batch.jsonl (exit 2 on alert)
	$(PY) -m src.drift_monitor --fail-on-alert

test:  ## Run the pytest suite
	$(PY) -m pytest

lint:  ## ruff lint + format check
	ruff check .
	ruff format --check .

format:  ## Auto-format
	ruff check --fix .
	ruff format .

serve:  ## Start the API on $(HOST):$(PORT)
	$(PY) -m uvicorn src.api.main:app --host $(HOST) --port $(PORT)

clean:  ## Remove generated artifacts, logs and caches
	rm -rf artifacts logs data/raw data/drift_batch.jsonl .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
