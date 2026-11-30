from __future__ import annotations
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from src.models.bilstm import (
    BiLSTMAttentionPool,
    ReviewDataset,
    build_vocab,
    encode_texts,
)

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name):
    if name != "auto":
        if name == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS is unavailable in this PyTorch installation")
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(path, text_col=None, limit=None, seed=42):
    if not path.exists():
        raise FileNotFoundError(f"Missing split: {path}")
    df = pd.read_parquet(path)
    col = text_col or next(
        (
            c
            for c in ["text_clean", "Text", "text", "reviewText", "review_text"]
            if c in df.columns
        ),
        None,
    )
    if col is None or col not in df.columns:
        raise ValueError(
            f"Cannot find text column in {path}. Columns={list(df.columns)}; pass --text-col"
        )
    if "label" not in df:
        raise ValueError(f"{path} must contain 'label'")
    keep = [col, "label"] + [c for c in ["Id", "ProductId", "Time"] if c in df.columns]
    df = df[keep].copy()
    df[col] = df[col].fillna("").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="raise").astype(int)
    df = df[df[col].str.strip().ne("") & df.label.isin([0, 1])].reset_index(drop=True)
    if limit and len(df) > limit:
        parts = []
        for _, g in df.groupby("label"):
            n = max(1, round(limit * len(g) / len(df)))
            parts.append(g.sample(n=min(n, len(g)), random_state=seed))
        df = (
            pd.concat(parts)
            .sample(frac=1, random_state=seed)
            .iloc[:limit]
            .reset_index(drop=True)
        )
    return df, col


def loader(x, y, batch, shuffle):
    return DataLoader(
        ReviewDataset(x, y), batch_size=batch, shuffle=shuffle, num_workers=0
    )


def epoch_run(model, dl, loss_fn, optimizer, device, train):
    model.train(train)
    losses = []
    ys = []
    preds = []
    probs = []
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        pr = torch.softmax(logits.detach(), 1)[:, 1]
        losses.append(float(loss.detach().cpu()) * len(yb))
        ys.extend(yb.cpu().numpy())
        probs.extend(pr.cpu().numpy())
        preds.extend((pr >= 0.5).long().cpu().numpy())
    y = np.asarray(ys)
    p = np.asarray(preds)
    prob = np.asarray(probs)
    return {
        "loss": sum(losses) / max(1, len(y)),
        "macro_f1": float(
            f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
        ),
        "accuracy": float(accuracy_score(y, p)),
        "y": y,
        "pred": p,
        "prob": prob,
    }


def train_trial(tx, ty, vx, vy, vocab_size, device, cfg, args):
    seed_all(args.seed)
    model = BiLSTMAttentionPool(
        vocab_size, cfg["embedding_dim"], cfg["hidden_dim"], cfg["dropout"]
    ).to(device)
    counts = np.bincount(ty, minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1)
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    tr = loader(tx, ty, args.batch_size, True)
    va = loader(vx, vy, args.batch_size, False)
    best = -1
    best_epoch = 0
    best_state = None
    stale = 0
    history = []
    for e in range(1, args.epochs + 1):
        t = time.time()
        a = epoch_run(model, tr, loss_fn, opt, device, True)
        b = epoch_run(model, va, loss_fn, None, device, False)
        history.append(
            {
                "epoch": e,
                "train_loss": a["loss"],
                "train_macro_f1": a["macro_f1"],
                "validation_loss": b["loss"],
                "validation_macro_f1": b["macro_f1"],
                "seconds": time.time() - t,
            }
        )
        print(
            f"    epoch {e}/{args.epochs}: train_loss={a['loss']:.4f}, val_macro_f1={b['macro_f1']:.4f}",
            flush=True,
        )
        if b["macro_f1"] > best:
            best = b["macro_f1"]
            best_epoch = e
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    return best, best_epoch, best_state, history


def main():
    ap = argparse.ArgumentParser(description="Phase 5 BiLSTM train/tune/evaluate")
    ap.add_argument("--data-dir", default="data/splits")
    ap.add_argument("--output-dir", default="results/bilstm")
    ap.add_argument("--protocol", choices=PROTOCOLS + ["all"], default="all")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-vocab", type=int, default=60000)
    ap.add_argument("--min-freq", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    ap.add_argument("--configs", choices=["standard", "quick"], default="standard")
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    ap.add_argument("--max-test-samples", type=int)
    args = ap.parse_args()
    device = get_device(args.device)
    print("Device:", device)
    configs = (
        [
            {
                "name": "quick",
                "embedding_dim": 64,
                "hidden_dim": 64,
                "dropout": 0.3,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
            }
        ]
        if args.configs == "quick"
        else [
            {
                "name": "drop03_lr1e3",
                "embedding_dim": 128,
                "hidden_dim": 128,
                "dropout": 0.3,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
            },
            {
                "name": "drop05_lr1e3",
                "embedding_dim": 128,
                "hidden_dim": 128,
                "dropout": 0.5,
                "learning_rate": 1e-3,
                "weight_decay": 1e-4,
            },
            {
                "name": "drop03_lr5e4",
                "embedding_dim": 128,
                "hidden_dim": 128,
                "dropout": 0.3,
                "learning_rate": 5e-4,
                "weight_decay": 1e-4,
            },
            {
                "name": "drop05_lr5e4",
                "embedding_dim": 128,
                "hidden_dim": 128,
                "dropout": 0.5,
                "learning_rate": 5e-4,
                "weight_decay": 1e-4,
            },
        ]
    )
    protocols = PROTOCOLS if args.protocol == "all" else [args.protocol]
    summaries = []
    for protocol in protocols:
        print(f"\n=== {protocol} ===", flush=True)
        sd = Path(args.data_dir) / protocol
        tr, tc = load_split(
            sd / "train.parquet", args.text_col, args.max_train_samples, args.seed
        )
        va, _ = load_split(
            sd / "validation.parquet", tc, args.max_val_samples, args.seed + 1
        )
        te, _ = load_split(
            sd / "test.parquet", tc, args.max_test_samples, args.seed + 2
        )
        print(
            f"rows train/val/test={len(tr):,}/{len(va):,}/{len(te):,}; text_col={tc}; train_labels={tr.label.value_counts().to_dict()}"
        )
        vocab = build_vocab(tr[tc].tolist(), args.max_vocab, args.min_freq)
        tx = encode_texts(tr[tc].tolist(), vocab, args.max_length)
        vx = encode_texts(va[tc].tolist(), vocab, args.max_length)
        ex = encode_texts(te[tc].tolist(), vocab, args.max_length)
        ty = tr.label.to_numpy(np.int64)
        vy = va.label.to_numpy(np.int64)
        ey = te.label.to_numpy(np.int64)
        out = Path(args.output_dir) / protocol
        out.mkdir(parents=True, exist_ok=True)
        search = []
        best = None
        for cfg in configs:
            print("Tuning", cfg["name"], flush=True)
            score, ep, state, hist = train_trial(
                tx, ty, vx, vy, len(vocab), device, cfg, args
            )
            search.append(
                {
                    "config": cfg,
                    "best_validation_macro_f1": score,
                    "best_epoch": ep,
                    "history": hist,
                }
            )
            if best is None or score > best["score"]:
                best = {"cfg": cfg, "score": score, "epoch": ep}
        (out / "hyperparameter_search.json").write_text(json.dumps(search, indent=2))
        cfg = best["cfg"]
        n_epochs = max(1, best["epoch"])
        print(
            f"Selected {cfg['name']} at val macro-F1={best['score']:.4f}; refit epochs={n_epochs}"
        )
        # Final refit on train + validation, retaining vocabulary fitted on train only.
        xy = np.concatenate([tx, vx])
        yy = np.concatenate([ty, vy])
        seed_all(args.seed)
        model = BiLSTMAttentionPool(
            len(vocab), cfg["embedding_dim"], cfg["hidden_dim"], cfg["dropout"]
        ).to(device)
        counts = np.bincount(yy, minlength=2).astype(np.float32)
        w = counts.sum() / np.maximum(counts, 1)
        w /= w.mean()
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(w, dtype=torch.float32, device=device)
        )
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        dl = loader(xy, yy, args.batch_size, True)
        for e in range(n_epochs):
            m = epoch_run(model, dl, loss_fn, opt, device, True)
            print(f'  final refit {e+1}/{n_epochs} loss={m["loss"]:.4f}', flush=True)
        test = epoch_run(
            model,
            loader(ex, ey, args.batch_size, False),
            nn.CrossEntropyLoss(),
            None,
            device,
            False,
        )
        y, p, prob = test["y"], test["pred"], test["prob"]
        cm = confusion_matrix(y, p, labels=[0, 1]).tolist()
        report = classification_report(
            y,
            p,
            labels=[0, 1],
            target_names=["negative", "positive"],
            output_dict=True,
            zero_division=0,
        )
        metrics = {
            "model": "BiLSTM masked mean/max pooling",
            "protocol": protocol,
            "seed": args.seed,
            "device": str(device),
            "text_column": tc,
            "train_rows": len(tr),
            "validation_rows": len(va),
            "test_rows": len(te),
            "vocab_size": len(vocab),
            "max_length": args.max_length,
            "selected_hyperparameters": cfg,
            "best_validation_macro_f1": best["score"],
            "selected_epochs": n_epochs,
            "test": {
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
                "negative_recall": float(
                    recall_score(y, p, pos_label=0, zero_division=0)
                ),
                "negative_f1": float(f1_score(y, p, pos_label=0, zero_division=0)),
                "positive_precision": float(
                    precision_score(y, p, pos_label=1, zero_division=0)
                ),
                "positive_recall": float(
                    recall_score(y, p, pos_label=1, zero_division=0)
                ),
                "positive_f1": float(f1_score(y, p, pos_label=1, zero_division=0)),
                "roc_auc": (
                    float(roc_auc_score(y, prob)) if len(np.unique(y)) == 2 else None
                ),
                "average_precision_positive_class": (
                    float(average_precision_score(y, prob))
                    if len(np.unique(y)) == 2
                    else None
                ),
                "confusion_matrix_labels_0_negative_1_positive": cm,
                "classification_report": report,
            },
            "test_used_for_model_selection": False,
            "final_fit_uses_train_plus_validation": True,
        }
        model.cpu()
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": {
                    "vocab_size": len(vocab),
                    "embedding_dim": cfg["embedding_dim"],
                    "hidden_dim": cfg["hidden_dim"],
                    "dropout": cfg["dropout"],
                    "max_length": args.max_length,
                    "pad_idx": 0,
                },
            },
            out / "bilstm_model.pt",
        )
        (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        pred = te.copy()
        pred["true_label"] = y
        pred["predicted_label"] = p
        pred["probability_positive"] = prob
        pred["correct"] = y == p
        pred.to_csv(out / "test_predictions.csv", index=False)
        row = {
            "protocol": protocol,
            "accuracy": metrics["test"]["accuracy"],
            "macro_f1": metrics["test"]["macro_f1"],
            "negative_f1": metrics["test"]["negative_f1"],
            "positive_f1": metrics["test"]["positive_f1"],
            "best_validation_macro_f1": best["score"],
            "selected_config": cfg["name"],
        }
        summaries.append(row)
        print("TEST:", json.dumps(row, indent=2))
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(
        Path(args.output_dir) / "bilstm_protocol_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
