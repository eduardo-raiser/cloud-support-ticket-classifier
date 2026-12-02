"""Model backends shared by the API, the evaluator and the drift monitor.

Both backends expose the same tiny interface (``predict`` / ``predict_batch``) and expect
*already sanitised* text (see :mod:`src.preprocess`). ``torch`` / ``transformers`` are imported
lazily so the baseline (and the whole API) works without the deep-learning stack installed.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib

from src.config import MANUAL_TRIAGE_QUEUE, SEVERITY_LABELS, SEVERITY_QUEUES
from src.preprocess import tokenize

BASELINE_FILENAME = "baseline.joblib"
DISTILBERT_DIRNAME = "distilbert"


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    input_tokens: int


class Backend(Protocol):
    name: str
    version: str

    def predict(self, text: str) -> Prediction: ...

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]: ...


def route(label: str, confidence: float, threshold: float) -> tuple[str, bool]:
    """Confidence gate. Returns ``(queue, auto_routed)``.

    Anything strictly below ``threshold`` goes to the human triage queue; a prediction that
    sits exactly on the threshold is trusted.
    """
    if confidence < threshold:
        return MANUAL_TRIAGE_QUEUE, False
    return SEVERITY_QUEUES[label], True


class BaselineBackend:
    """TF-IDF + logistic regression (severity head + product-area head)."""

    name = "baseline"

    def __init__(self, bundle: dict):
        self._severity = bundle["severity"]
        self._area = bundle["product_area"]
        self.version: str = bundle.get("version", "tfidf-logreg")

    @classmethod
    def load(cls, artifacts_dir: str | Path) -> BaselineBackend:
        path = Path(artifacts_dir) / BASELINE_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run `make train` first.")
        return cls(joblib.load(path))

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        texts = list(texts)
        if not texts:
            return []
        proba = self._severity.predict_proba(texts)
        classes = [str(c) for c in self._severity.classes_]
        out: list[Prediction] = []
        for text, row in zip(texts, proba, strict=True):
            idx = int(row.argmax())
            out.append(
                Prediction(
                    label=classes[idx],
                    confidence=float(row[idx]),
                    probabilities={c: float(p) for c, p in zip(classes, row, strict=True)},
                    input_tokens=len(tokenize(text)),
                )
            )
        return out

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]

    def predict_product_area(self, text: str) -> str:
        return str(self._area.predict([text])[0])


class DistilBertBackend:
    """Fine-tuned DistilBERT sequence classifier (severity head only)."""

    name = "distilbert"

    def __init__(self, model, tokenizer, meta: dict):
        import torch

        self._torch = torch
        self._model = model.eval()
        self._tokenizer = tokenizer
        self.meta = meta
        self.labels: list[str] = meta.get("labels", SEVERITY_LABELS)
        self.max_length: int = int(meta.get("max_length", 256))
        self.version: str = meta.get("version", "distilbert")
        self.fast_dev_run: bool = bool(meta.get("fast_dev_run", False))

    @classmethod
    def load(cls, directory: str | Path) -> DistilBertBackend:
        directory = Path(directory)
        meta_path = directory / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found. Run `make train` first.")
        # Imported lazily: heavy, and optional for baseline-only deployments.
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            PreTrainedTokenizerFast,
        )

        meta = json.loads(meta_path.read_text())
        # The fast-dev tokenizer is a bare tokenizers.Tokenizer wrapped in PreTrainedTokenizerFast.
        tokenizer_cls = PreTrainedTokenizerFast if meta.get("fast_dev_run") else AutoTokenizer
        tokenizer = tokenizer_cls.from_pretrained(directory)
        model = AutoModelForSequenceClassification.from_pretrained(directory)
        return cls(model, tokenizer, meta)

    def predict_batch(self, texts: Sequence[str], batch_size: int = 32) -> list[Prediction]:
        torch = self._torch
        texts = list(texts)
        out: list[Prediction] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = self._tokenizer(
                chunk,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc.pop("token_type_ids", None)  # DistilBERT has no segment embeddings
            with torch.inference_mode():
                probs = torch.softmax(self._model(**enc).logits.float(), dim=-1)
            lengths = enc["attention_mask"].sum(dim=1).tolist()
            for row, n_tokens in zip(probs.tolist(), lengths, strict=True):
                idx = max(range(len(row)), key=row.__getitem__)
                out.append(
                    Prediction(
                        label=self.labels[idx],
                        confidence=float(row[idx]),
                        probabilities=dict(zip(self.labels, map(float, row), strict=True)),
                        input_tokens=int(n_tokens),
                    )
                )
        return out

    def predict(self, text: str) -> Prediction:
        return self.predict_batch([text])[0]


def load_backend(name: str, artifacts_dir: str | Path) -> Backend:
    """Load a backend by name (used by the evaluator and the drift monitor)."""
    if name == "baseline":
        return BaselineBackend.load(artifacts_dir)
    if name == "distilbert":
        return DistilBertBackend.load(Path(artifacts_dir) / DISTILBERT_DIRNAME)
    raise ValueError(f"unknown backend {name!r}; expected 'baseline' or 'distilbert'")
