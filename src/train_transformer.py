"""Fine-tune DistilBERT for ticket-severity classification (plain PyTorch loop).

    python -m src.train_transformer                    # full fine-tune of distilbert-base-uncased
    python -m src.train_transformer --fast-dev-run     # CPU smoke run, no network, < 30 s

``--fast-dev-run`` exists so CI and local tests can exercise the *entire* path (tokenise ->
train -> save -> reload -> predict -> drift reference) without a GPU or a 260 MB download. It:

* trains on a 192-ticket subset for 1 epoch,
* swaps the pretrained checkpoint for a tiny, randomly-initialised DistilBERT (2 layers,
  dim 64) and a WordPiece tokenizer trained on the subset, so nothing is fetched from the Hub,
* writes ``fast_dev_run: true`` into ``meta.json``. Its metrics are NOT meaningful and are
  flagged as such by ``evaluate.py``.

``torch`` and ``transformers`` are imported lazily so ``--help`` works without them.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import f1_score

from src.config import RAW_TICKETS_PATH, SEED, SEVERITY_LABELS, artifacts_dir
from src.data import load_tickets, split_dataset
from src.drift_monitor import build_reference, save_reference
from src.inference import DISTILBERT_DIRNAME, DistilBertBackend

BASE_MODEL = "distilbert-base-uncased"
FAST_TRAIN_ROWS = 192
FAST_VAL_ROWS = 64
FAST_VOCAB_SIZE = 3000

LABEL2ID = {label: i for i, label in enumerate(SEVERITY_LABELS)}
ID2LABEL = dict(enumerate(SEVERITY_LABELS))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_fast_dev_model(texts: list[str]):
    """Tiny offline stand-in for DistilBERT: WordPiece tokenizer trained on ``texts``."""
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
    from tokenizers import trainers as tok_trainers
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    trainer = tok_trainers.WordPieceTrainer(
        vocab_size=FAST_VOCAB_SIZE, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )
    tok.train_from_iterator(texts, trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
    )
    tok.decoder = decoders.WordPiece(prefix="##")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=512,
    )
    config = DistilBertConfig(
        vocab_size=len(tokenizer),
        max_position_embeddings=512,
        n_layers=2,
        n_heads=2,
        dim=64,
        hidden_dim=128,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=len(SEVERITY_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return tokenizer, DistilBertForSequenceClassification(config)


def load_pretrained(model_name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(SEVERITY_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    return tokenizer, model


def fit(
    model,
    tokenizer,
    rows: list[dict],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    max_length: int,
    seed: int,
    device: str,
) -> list[float]:
    """Class-weighted cross-entropy, AdamW, linear warm-up/decay. Returns per-epoch mean loss."""
    import torch

    texts = [r["text"] for r in rows]
    labels = torch.tensor([LABEL2ID[r["severity"]] for r in rows])
    counts = torch.bincount(labels, minlength=len(SEVERITY_LABELS)).float().clamp(min=1)
    class_weights = (counts.sum() / (len(SEVERITY_LABELS) * counts)).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)  # protects P1 recall

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(texts) / batch_size)
    total_steps = max(1, epochs * steps_per_epoch)
    warmup = max(1, int(0.1 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    generator = torch.Generator().manual_seed(seed)

    model.to(device).train()
    epoch_losses: list[float] = []
    for epoch in range(epochs):
        order = torch.randperm(len(texts), generator=generator).tolist()
        running, batches = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            enc = tokenizer(
                [texts[i] for i in idx],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            )
            enc.pop("token_type_ids", None)
            enc = {k: v.to(device) for k, v in enc.items()}
            loss = loss_fn(model(**enc).logits, labels[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.item())
            batches += 1
        epoch_losses.append(running / max(1, batches))
        print(f"[distilbert] epoch {epoch + 1}/{epochs} loss={epoch_losses[-1]:.4f}")
    return epoch_losses


def train(
    tickets_path: str | Path = RAW_TICKETS_PATH,
    out_dir: str | Path | None = None,
    *,
    fast_dev_run: bool = False,
    model_name: str = BASE_MODEL,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float | None = None,
    max_length: int = 256,
    seed: int = SEED,
    force: bool = False,
) -> dict:
    """Train, save to ``out_dir``, reload from disk, score validation, snapshot drift reference."""
    import torch

    out_dir = Path(out_dir) if out_dir else artifacts_dir() / DISTILBERT_DIRNAME
    meta_path = out_dir / "meta.json"
    holds_full_model = meta_path.exists() and not json.loads(meta_path.read_text()).get(
        "fast_dev_run", False
    )
    if fast_dev_run and holds_full_model and not force:
        raise SystemExit(
            f"{out_dir} holds a fully fine-tuned model; refusing to overwrite it with a "
            "fast-dev-run smoke model. Use --output-dir elsewhere or pass --force."
        )

    if fast_dev_run:
        epochs, batch_size, max_length = 1, 32, 128
        lr = 1e-3 if lr is None else lr
    else:
        lr = 5e-5 if lr is None else lr

    set_seed(seed)
    rows = load_tickets(tickets_path)
    train_rows, val_rows, _ = split_dataset(rows, seed)
    if fast_dev_run:
        train_rows, val_rows = train_rows[:FAST_TRAIN_ROWS], val_rows[:FAST_VAL_ROWS]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    if fast_dev_run:
        tokenizer, model = build_fast_dev_model([r["text"] for r in train_rows])
    else:
        tokenizer, model = load_pretrained(model_name)
    losses = fit(
        model,
        tokenizer,
        train_rows,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_length=max_length,
        seed=seed,
        device=device,
    )
    train_seconds = time.perf_counter() - started

    out_dir.mkdir(parents=True, exist_ok=True)
    model.to("cpu").save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    meta = {
        "version": f"distilbert-{'fastdev' if fast_dev_run else 'ft'}-{datetime.now(UTC):%Y%m%d}",
        "base_model": "tiny-random-distilbert" if fast_dev_run else model_name,
        "labels": SEVERITY_LABELS,
        "max_length": max_length,
        "fast_dev_run": fast_dev_run,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "n_train": len(train_rows),
        "epoch_losses": [round(x, 5) for x in losses],
        "train_seconds": round(train_seconds, 2),
        "trained_at": datetime.now(UTC).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    # Reload from disk: proves the saved artifacts are what the API will actually serve.
    backend = DistilBertBackend.load(out_dir)
    x_val = [r["text"] for r in val_rows]
    val_preds = backend.predict_batch(x_val)
    val_f1 = f1_score(
        [r["severity"] for r in val_rows],
        [p.label for p in val_preds],
        average="macro",
        labels=SEVERITY_LABELS,
        zero_division=0,
    )
    meta["val_macro_f1"] = round(float(val_f1), 4)
    meta_path.write_text(json.dumps(meta, indent=2))
    save_reference(
        build_reference("distilbert", [r["text"] for r in train_rows], x_val, val_preds),
        out_dir.parent,
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickets", type=Path, default=RAW_TICKETS_PATH)
    parser.add_argument("--output-dir", type=Path, default=artifacts_dir() / DISTILBERT_DIRNAME)
    parser.add_argument("--model-name", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None, help="default 5e-5 (1e-3 with fast-dev)")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="1 epoch on a small subset with a tiny offline model (CPU, < 30 s)",
    )
    parser.add_argument("--force", action="store_true", help="allow overwriting a full model")
    args = parser.parse_args(argv)

    try:
        meta = train(
            args.tickets,
            args.output_dir,
            fast_dev_run=args.fast_dev_run,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_length=args.max_length,
            seed=args.seed,
            force=args.force,
        )
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency {exc.name!r}. Install the deep-learning extras: "
            "pip install -e '.[ml]'  (CPU wheels: pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu)"
        ) from exc
    print(
        f"[distilbert] {meta['version']} trained on {meta['n_train']} tickets in "
        f"{meta['train_seconds']}s | val macro-F1={meta['val_macro_f1']:.3f} -> {args.output_dir}"
    )
    if args.fast_dev_run:
        print("[distilbert] fast-dev-run model: smoke test only, metrics are not meaningful.")


if __name__ == "__main__":
    main()
