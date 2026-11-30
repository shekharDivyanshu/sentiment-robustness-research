from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

TEXT_CANDIDATES = ["text_clean", "Text", "text", "reviewText", "review_text"]


class TextDataset(Dataset):
    def __init__(self, enc, labels):
        self.enc = enc
        self.labels = np.asarray(labels, dtype=int)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = {k: torch.tensor(v[i], dtype=torch.long) for k, v in self.enc.items()}
        x["labels"] = torch.tensor(int(self.labels[i]), dtype=torch.long)
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--protocol",
        choices=["standard_text_grouped", "product_disjoint", "chronological"],
        required=True,
    )
    ap.add_argument("--data-dir", default="data/splits")
    ap.add_argument("--model-dir", default="results/distilbert")
    ap.add_argument("--output-dir", default="results/distilbert")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--text-col", default=None)
    a = ap.parse_args()
    if a.device == "auto":
        dev = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else (
                "mps"
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                else "cpu"
            )
        )
    else:
        dev = torch.device(a.device)
    d = Path(a.data_dir) / a.protocol / "test.parquet"
    df = pd.read_parquet(d)
    col = a.text_col or next((c for c in TEXT_CANDIDATES if c in df), None)
    if col is None or "label" not in df:
        raise ValueError(f"Text or label column missing in {d}")
    df = df[[col, "label"]].copy()
    df[col] = df[col].fillna("").astype(str)
    df["label"] = pd.to_numeric(df.label).astype(int)
    df = df[df[col].str.strip().ne("") & df.label.isin([0, 1])]
    model_path = Path(a.model_dir) / a.protocol / "model"
    tok_path = Path(a.model_dir) / a.protocol / "tokenizer"
    tok = AutoTokenizer.from_pretrained(tok_path)
    model = (
        AutoModelForSequenceClassification.from_pretrained(model_path).to(dev).eval()
    )
    cfg = json.loads(
        (Path(a.model_dir) / a.protocol / "selected_config.json").read_text()
    )
    enc = tok(
        df[col].tolist(),
        truncation=True,
        max_length=cfg["max_length"],
        padding="max_length",
        return_tensors="pt",
    )
    dl = DataLoader(
        TextDataset(enc, df.label.to_numpy()), batch_size=a.batch_size, shuffle=False
    )
    ys = []
    ps = []
    probs = []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            labels = b.pop("labels")
            logits = model(**b).logits
            prob = torch.softmax(logits, 1)[:, 1]
            ys.extend(labels.cpu().numpy())
            probs.extend(prob.cpu().numpy())
    y = np.asarray(ys)
    p = (np.asarray(probs) >= 0.5).astype(int)
    out = Path(a.output_dir) / a.protocol
    out.mkdir(parents=True, exist_ok=True)
    m = {
        "model": "DistilBERT",
        "protocol": a.protocol,
        "device": str(dev),
        "rows": len(y),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(
            f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
        ),
        "negative_f1": float(f1_score(y, p, pos_label=0, zero_division=0)),
        "positive_f1": float(f1_score(y, p, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y,
            p,
            labels=[0, 1],
            target_names=["negative", "positive"],
            output_dict=True,
            zero_division=0,
        ),
    }
    (out / "clean_test_metrics_recomputed.json").write_text(json.dumps(m, indent=2))
    pd.DataFrame(
        {"true_label": y, "predicted_label": p, "positive_probability": probs}
    ).to_csv(out / "clean_test_predictions_recomputed.csv", index=False)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
