from __future__ import annotations
import argparse, json
from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
REQUIRED = {
    "source_review_id",
    "original_text",
    "transformed_text",
    "original_label",
    "transformed_label",
    "transformation_type",
    "validation_status",
    "reviewer_1_decision",
    "reviewer_2_decision",
    "adjudication_decision",
}
VALID_STATUSES = {"human_validated", "validated"}
ACCEPT = {"accept", "accepted", "approve", "approved"}


def load_table(path: Path) -> pd.DataFrame:
    return (
        pd.read_json(path, lines=True)
        if path.suffix.lower() == ".jsonl"
        else pd.read_csv(path)
    )


def audit(df: pd.DataFrame) -> dict:
    status = df["validation_status"].fillna("").astype(str).str.lower().str.strip()
    r1 = df["reviewer_1_decision"].fillna("").astype(str).str.lower().str.strip()
    r2 = df["reviewer_2_decision"].fillna("").astype(str).str.lower().str.strip()
    adj = df["adjudication_decision"].fillna("").astype(str).str.lower().str.strip()
    validated = status.isin(VALID_STATUSES)
    approved = (r1.isin(ACCEPT) & r2.isin(ACCEPT)) | adj.isin(ACCEPT)
    nonempty = df["transformed_text"].fillna("").astype(str).str.strip().ne("")
    return {
        "total_rows": int(len(df)),
        "validation_status_counts": {
            str(k): int(v) for k, v in status.value_counts(dropna=False).items()
        },
        "transformation_type_counts": {
            str(k): int(v)
            for k, v in df["transformation_type"].value_counts(dropna=False).items()
        },
        "validated_status_rows": int(validated.sum()),
        "rows_with_required_reviewer_approval": int(approved.sum()),
        "rows_with_nonempty_transformation": int(nonempty.sum()),
        "evaluable_rows": int((validated & approved & nonempty).sum()),
        "rows_missing_transformed_text": int((~nonempty).sum()),
    }


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0))


def class_metrics(y, p):
    pr, re, fs, sup = precision_recall_fscore_support(
        y, p, labels=[0, 1], zero_division=0
    )
    return {
        "negative_precision": float(pr[0]),
        "negative_recall": float(re[0]),
        "negative_f1": float(fs[0]),
        "negative_support": int(sup[0]),
        "positive_precision": float(pr[1]),
        "positive_recall": float(re[1]),
        "positive_f1": float(fs[1]),
        "positive_support": int(sup[1]),
    }


def summarize_group(g):
    y0 = g.original_label.to_numpy(int)
    y1 = g.transformed_label.to_numpy(int)
    p0 = g.original_prediction.to_numpy(int)
    p1 = g.transformed_prediction.to_numpy(int)
    c0 = p0 == y0
    c1 = p1 == y1
    same = p0 == p1
    kind = str(g.transformation_type.iloc[0]).lower()
    out = {
        "n_pairs": int(len(g)),
        "original_accuracy": float(accuracy_score(y0, p0)),
        "transformed_accuracy": float(accuracy_score(y1, p1)),
        "original_macro_f1": macro_f1(y0, p0),
        "transformed_macro_f1": macro_f1(y1, p1),
        "original_class_metrics": class_metrics(y0, p0),
        "transformed_class_metrics": class_metrics(y1, p1),
        "prediction_consistency": float(same.mean()),
    }
    if kind == "paraphrase":
        if np.any(y0 != y1):
            raise ValueError("Paraphrase rows must preserve the original label.")
        out["semantic_consistency_rate"] = float(same.mean())
        out["conditional_consistency_given_original_correct"] = (
            float(same[c0].mean()) if c0.any() else None
        )
    elif kind == "counterfactual":
        if np.any(y0 == y1):
            raise ValueError("Counterfactual rows must reverse the original label.")
        out["prediction_flip_rate"] = float((p0 != p1).mean())
        out["counterfactual_target_accuracy"] = float(c1.mean())
        out["target_directed_success"] = float((c0 & c1).mean())
    else:
        raise ValueError(f"Unsupported transformation type: {kind}")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Audit and evaluate a human-reviewed semantic challenge set."
    )
    ap.add_argument("--input", required=True)
    ap.add_argument("--protocol", default="standard_text_grouped", choices=PROTOCOLS)
    ap.add_argument("--model-dir", default="results/baseline")
    ap.add_argument("--output-dir", default="results/robustness/semantic")
    ap.add_argument(
        "--preflight",
        action="store_true",
        help="Only report annotation status; do not load model.",
    )
    args = ap.parse_args()
    path = Path(args.input)
    if not path.exists():
        raise FileNotFoundError(path.resolve())
    df = load_table(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    report = audit(df)
    print("SEMANTIC CHALLENGE PREFLIGHT")
    print(json.dumps(report, indent=2))
    if args.preflight:
        return
    status = df.validation_status.fillna("").astype(str).str.lower().str.strip()
    r1 = df.reviewer_1_decision.fillna("").astype(str).str.lower().str.strip()
    r2 = df.reviewer_2_decision.fillna("").astype(str).str.lower().str.strip()
    adj = df.adjudication_decision.fillna("").astype(str).str.lower().str.strip()
    approved = (r1.isin(ACCEPT) & r2.isin(ACCEPT)) | adj.isin(ACCEPT)
    nonempty = df.transformed_text.fillna("").astype(str).str.strip().ne("")
    df = df[status.isin(VALID_STATUSES) & approved & nonempty].copy()
    if df.empty:
        print(
            "\nNo evaluable rows. Complete the transformations, obtain two reviewer approvals"
        )
        print(
            "(or record an adjudication approval), and set validation_status=human_validated."
        )
        print(
            "No metrics were generated; this is an annotation status, not a model failure."
        )
        return
    for col in ["original_label", "transformed_label"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be 0=negative, 1=positive.")
    for col in ["original_text", "transformed_text"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
        if df[col].eq("").any():
            raise ValueError(f"Empty {col} in evaluable rows.")
    df["transformation_type"] = (
        df.transformation_type.astype(str).str.lower().str.strip()
    )
    if set(df.transformation_type) - {"paraphrase", "counterfactual"}:
        raise ValueError(
            "Only paraphrase and counterfactual transformations are supported."
        )
    # Prevent duplicated source review/transformation rows from silently overweighting results.
    if df.duplicated(["source_review_id", "transformation_type"]).any():
        raise ValueError("Duplicate source_review_id + transformation_type rows found.")
    base = Path(args.model_dir) / args.protocol
    vp = base / "tfidf_vectorizer.joblib"
    mp = base / "logistic_regression.joblib"
    if not vp.exists() or not mp.exists():
        raise FileNotFoundError(f"Missing baseline artifacts under {base.resolve()}")
    vec = joblib.load(vp)
    model = joblib.load(mp)
    df["original_prediction"] = model.predict(
        vec.transform(df.original_text.tolist())
    ).astype(int)
    df["transformed_prediction"] = model.predict(
        vec.transform(df.transformed_text.tolist())
    ).astype(int)
    by = {}
    for k, g in df.groupby("transformation_type", sort=True):
        by[str(k)] = summarize_group(g)
    summary = {
        "protocol": args.protocol,
        "n_human_validated_pairs": int(len(df)),
        "input_file": str(path),
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "label_encoding": {"0": "negative", "1": "positive"},
        "metrics_by_transformation_type": by,
        "note": "Only rows with human_validated/validated status, nonempty text, and two reviewer approvals or adjudication approval are evaluated.",
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / f"{args.protocol}_semantic_challenge_metrics.json"
    ppath = out / f"{args.protocol}_semantic_challenge_predictions.csv"
    mpath.write_text(json.dumps(summary, indent=2))
    df.to_csv(ppath, index=False)
    print("\nRESULTS")
    print(json.dumps(summary, indent=2))
    print(f"\nMetrics: {mpath.resolve()}\nPredictions: {ppath.resolve()}")


if __name__ == "__main__":
    main()
