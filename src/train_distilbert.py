from __future__ import annotations
import argparse, json, os, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
TEXT_CANDIDATES = ["text_clean", "Text", "text", "reviewText", "review_text"]


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str):
    if name != "auto":
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        if name == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS requested but unavailable in this PyTorch build.")
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(path: Path, text_col=None, limit=None, seed=42):
    if not path.exists():
        raise FileNotFoundError(f"Missing split: {path}")
    df = pd.read_parquet(path)
    col = text_col or next((c for c in TEXT_CANDIDATES if c in df.columns), None)
    if col is None:
        raise ValueError(
            f"No recognized text column in {path}; columns={list(df.columns)}. Use --text-col."
        )
    if "label" not in df:
        raise ValueError(f"{path} must contain binary 'label' column.")
    df = df[[col, "label"]].copy()
    df[col] = df[col].fillna("").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df = df[df[col].str.strip().ne("") & df.label.isin([0, 1])].reset_index(drop=True)
    if limit and len(df) > limit:
        sampled = []
        for label, group in df.groupby("label"):
            n = max(1, round(limit * len(group) / len(df)))
            sampled.append(group.sample(n=min(n, len(group)), random_state=seed))
        df = (
            pd.concat(sampled)
            .sample(frac=1, random_state=seed)
            .iloc[:limit]
            .reset_index(drop=True)
        )
    return df, col


class ReviewDataset(Dataset):
    """Keep raw text in memory; tokenize each batch in the collate function."""

    def __init__(self, texts, labels=None):
        self.texts = [str(x) for x in texts]
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        item = {"text": self.texts[idx]}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(tokenizer, max_length):
    def collate(batch):
        enc = tokenizer(
            [item["text"] for item in batch],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        if "labels" in batch[0]:
            enc["labels"] = torch.tensor(
                [item["labels"] for item in batch], dtype=torch.long
            )
        return enc

    return collate


def make_loader(tokenizer, texts, labels, max_length, batch_size, shuffle):
    return DataLoader(
        ReviewDataset(texts, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=make_collate_fn(tokenizer, max_length),
    )


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scheduler=None,
    scaler=None,
    amp=False,
    desc=None,
):
    training = optimizer is not None
    model.train(training)
    losses, y_true, probs = [], [], []

    try:
        from tqdm.auto import tqdm

        iterator = tqdm(
            loader, desc=desc or ("train" if training else "eval"), leave=False
        )
    except ImportError:
        iterator = loader

    use_amp = bool(amp and device.type == "cuda")
    for batch in iterator:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                out = model(**batch)
                loss = out.loss

            if training:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()

        p = torch.softmax(out.logits.detach().float(), dim=1)[:, 1]
        y_true.extend(batch["labels"].detach().cpu().numpy().tolist())
        probs.extend(p.cpu().numpy().tolist())
        losses.append(float(loss.detach().cpu()) * len(batch["labels"]))

        if hasattr(iterator, "set_postfix"):
            iterator.set_postfix(loss=f"{float(loss.detach()):.4f}")

    y = np.asarray(y_true, dtype=int)
    prob = np.asarray(probs)
    pred = (prob >= 0.5).astype(int)
    return {
        "loss": float(sum(losses) / max(1, len(y))),
        "y": y,
        "pred": pred,
        "prob": prob,
        "macro_f1": float(
            f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)
        ),
    }


def fit_one(
    model_name,
    tokenizer,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    args,
    device,
    seed,
):
    seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)
    tr_loader = make_loader(
        tokenizer, train_texts, train_labels, args.max_length, args.batch_size, True
    )
    va_loader = make_loader(
        tokenizer, val_texts, val_labels, args.max_length, args.eval_batch_size, False
    )
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(args.amp and device.type == "cuda")
    )
    total_steps = max(1, len(tr_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    best = -1.0
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        t = time.time()
        train_m = run_epoch(
            model,
            tr_loader,
            device,
            optimizer,
            scheduler,
            scaler=scaler,
            amp=args.amp,
            desc=f"train epoch {epoch}/{args.epochs}",
        )
        val_m = run_epoch(
            model, va_loader, device, desc=f"validation epoch {epoch}/{args.epochs}"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_m["loss"],
                "validation_loss": val_m["loss"],
                "validation_macro_f1": val_m["macro_f1"],
                "seconds": time.time() - t,
            }
        )
        print(
            f"    epoch {epoch}/{args.epochs}: train_loss={train_m['loss']:.4f}, val_loss={val_m['loss']:.4f}, val_macro_f1={val_m['macro_f1']:.4f}",
            flush=True,
        )
        if val_m["macro_f1"] > best:
            best = val_m["macro_f1"]
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                print(f"    early stopping after {epoch} epochs", flush=True)
                break
    return best, best_epoch, best_state, history


def score_and_save(model, loader, device, output_dir: Path, protocol, split_name, meta):
    result = run_epoch(model, loader, device, desc=f"{split_name} evaluation")
    y, p, prob = result["y"], result["pred"], result["prob"]
    report = classification_report(
        y,
        p,
        labels=[0, 1],
        target_names=["negative", "positive"],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model": "DistilBERT",
        "protocol": protocol,
        "split": split_name,
        **meta,
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(
            f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y, p, average="weighted", labels=[0, 1], zero_division=0)
        ),
        "negative_precision": float(
            precision_score(y, p, pos_label=0, zero_division=0)
        ),
        "negative_recall": float(recall_score(y, p, pos_label=0, zero_division=0)),
        "negative_f1": float(f1_score(y, p, pos_label=0, zero_division=0)),
        "positive_precision": float(
            precision_score(y, p, pos_label=1, zero_division=0)
        ),
        "positive_recall": float(recall_score(y, p, pos_label=1, zero_division=0)),
        "positive_f1": float(f1_score(y, p, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        "classification_report": report,
    }
    (output_dir / f"{split_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    pd.DataFrame(
        {"true_label": y, "predicted_label": p, "positive_probability": prob}
    ).to_csv(output_dir / f"{split_name}_predictions.csv", index=False)
    return metrics


def main():
    ap = argparse.ArgumentParser(
        description="Phase 6: fine-tune DistilBERT on fixed project splits."
    )
    ap.add_argument("--data-dir", default="data/splits")
    ap.add_argument("--output-dir", default="results/distilbert")
    ap.add_argument("--protocol", choices=PROTOCOLS + ["all"], default="all")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--model-name", default="distilbert-base-uncased")
    ap.add_argument("--max-length", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--learning-rate", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    ap.add_argument("--max-test-samples", type=int)
    ap.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA mixed precision (recommended on Colab GPU).",
    )
    ap.add_argument(
        "--skip-final-refit",
        action="store_true",
        help="Debug only: save best validation checkpoint without refitting.",
    )
    args = ap.parse_args()
    device = choose_device(args.device)
    print(f"Device: {device}; model: {args.model_name}", flush=True)
    protocols = PROTOCOLS if args.protocol == "all" else [args.protocol]
    summaries = []
    for protocol in protocols:
        print(f"\n=== Phase 6: {protocol} ===", flush=True)
        split_dir = Path(args.data_dir) / protocol
        train, tc = load_split(
            split_dir / "train.parquet",
            args.text_col,
            args.max_train_samples,
            args.seed,
        )
        val, _ = load_split(
            split_dir / "validation.parquet", tc, args.max_val_samples, args.seed + 1
        )
        test, _ = load_split(
            split_dir / "test.parquet", tc, args.max_test_samples, args.seed + 2
        )
        print(
            f"Rows train/val/test: {len(train):,}/{len(val):,}/{len(test):,}; text column={tc}",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        out = Path(args.output_dir) / protocol
        out.mkdir(parents=True, exist_ok=True)
        # Tune/early-stop using validation only.
        best, best_epoch, best_state, history = fit_one(
            args.model_name,
            tokenizer,
            train[tc].tolist(),
            train.label.to_numpy(),
            val[tc].tolist(),
            val.label.to_numpy(),
            args,
            device,
            args.seed,
        )
        (out / "training_history.json").write_text(json.dumps(history, indent=2))
        (out / "selected_config.json").write_text(
            json.dumps(
                {
                    "model_name": args.model_name,
                    "max_length": args.max_length,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "eval_batch_size": args.eval_batch_size,
                    "epochs_requested": args.epochs,
                    "selected_epochs": max(1, best_epoch),
                    "best_validation_macro_f1": best,
                    "seed": args.seed,
                    "protocol": protocol,
                    "text_column": tc,
                },
                indent=2,
            )
        )
        if not args.skip_final_refit:
            # Reinitialize and fit on train+validation for the epoch count selected on validation.
            print(
                f"  Final refit on train+validation for {max(1,best_epoch)} epoch(s)",
                flush=True,
            )
            seed_all(args.seed)
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name, num_labels=2
            ).to(device)
            combined_text = train[tc].tolist() + val[tc].tolist()
            combined_y = np.concatenate([train.label.to_numpy(), val.label.to_numpy()])
            combined_loader = make_loader(
                tokenizer,
                combined_text,
                combined_y,
                args.max_length,
                args.batch_size,
                True,
            )
            optimizer = AdamW(
                model.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            scaler = torch.amp.GradScaler(
                "cuda", enabled=bool(args.amp and device.type == "cuda")
            )
            total_steps = max(1, len(combined_loader) * max(1, best_epoch))
            scheduler = get_linear_schedule_with_warmup(
                optimizer, int(total_steps * args.warmup_ratio), total_steps
            )
            for epoch in range(max(1, best_epoch)):
                m = run_epoch(
                    model,
                    combined_loader,
                    device,
                    optimizer,
                    scheduler,
                    scaler=scaler,
                    amp=args.amp,
                    desc=f"refit epoch {epoch+1}/{max(1,best_epoch)}",
                )
                print(
                    f"    refit epoch {epoch+1}/{max(1,best_epoch)} loss={m['loss']:.4f}",
                    flush=True,
                )
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_name, num_labels=2
            )
            model.load_state_dict(best_state)
            model.to(device)
        model.save_pretrained(out / "model")
        tokenizer.save_pretrained(out / "tokenizer")
        meta = {
            "device": str(device),
            "model_name": args.model_name,
            "max_length": args.max_length,
            "train_rows": len(train),
            "validation_rows": len(val),
            "test_rows": len(test),
            "selected_epochs": max(1, best_epoch),
            "best_validation_macro_f1": best,
            "seed": args.seed,
        }
        test_loader = make_loader(
            tokenizer,
            test[tc].tolist(),
            test.label.to_numpy(),
            args.max_length,
            args.eval_batch_size,
            False,
        )
        metrics = score_and_save(
            model, test_loader, device, out, protocol, "test", meta
        )
        print(
            f"  TEST accuracy={metrics['accuracy']:.4f}; macro-F1={metrics['macro_f1']:.4f}",
            flush=True,
        )
        summaries.append(
            {
                "protocol": protocol,
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "negative_f1": metrics["negative_f1"],
                "positive_f1": metrics["positive_f1"],
                "selected_epochs": max(1, best_epoch),
            }
        )
        del model, tokenizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    pd.DataFrame(summaries).to_csv(
        Path(args.output_dir) / "distilbert_protocol_comparison.csv", index=False
    )
    print("\nPhase 6 complete. Outputs:", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
