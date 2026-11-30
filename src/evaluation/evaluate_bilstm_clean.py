import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.evaluation.bilstm_inference import load_bilstm, predict_texts

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
TEXT = ["text_clean", "Text", "text", "reviewText", "review_text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=PROTOCOLS + ["all"], default="all")
    ap.add_argument("--data-dir", default="data/splits")
    ap.add_argument("--model-dir", default="results/bilstm")
    ap.add_argument("--output-dir", default="results/robustness/bilstm/clean")
    ap.add_argument("--text-col")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()
    rows = []
    for proto in (PROTOCOLS if a.protocol == "all" else [a.protocol]):
        df = pd.read_parquet(Path(a.data_dir) / proto / "test.parquet")
        col = a.text_col or next((c for c in TEXT if c in df), None)
        if not col or "label" not in df:
            raise ValueError(f"Text/label column missing: {list(df.columns)}")
        df = (
            df[df[col].fillna("").astype(str).str.strip().ne("")]
            .copy()
            .reset_index(drop=True)
        )
        y = pd.to_numeric(df.label).astype(int).to_numpy()
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Labels must be 0/1")
        m, v, c, d = load_bilstm(Path(a.model_dir) / proto, a.device)
        p, prob = predict_texts(
            df[col].fillna("").astype(str), m, v, c["max_length"], d, a.batch_size
        )
        metrics = {
            "model": "BiLSTM",
            "protocol": proto,
            "n_test": len(df),
            "accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(
                f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)
            ),
            "negative_f1": float(f1_score(y, p, pos_label=0, zero_division=0)),
            "positive_f1": float(f1_score(y, p, pos_label=1, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, p, labels=[0, 1]).tolist(),
        }
        out = Path(a.output_dir) / proto
        out.mkdir(parents=True, exist_ok=True)
        (out / "bilstm_clean_metrics.json").write_text(json.dumps(metrics, indent=2))
        pred = df.copy()
        pred["true_label"] = y
        pred["predicted_label"] = p
        pred["probability_positive"] = prob
        pred["correct"] = y == p
        pred.to_csv(out / "bilstm_clean_predictions.csv", index=False)
        rows.append(metrics)
        print(json.dumps(metrics, indent=2))
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        Path(a.output_dir) / "bilstm_clean_protocol_comparison.csv", index=False
    )


if __name__ == "__main__":
    main()
