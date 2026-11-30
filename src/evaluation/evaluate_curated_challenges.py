from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

REQUIRED = {
    "original_text",
    "transformed_text",
    "original_label",
    "transformed_label",
    "transformation_type",
    "validation_status",
}


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate human-validated paraphrase/counterfactual challenge examples."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="CSV or JSONL challenge set; see challenge_template.csv",
    )
    parser.add_argument(
        "--protocol",
        default="standard_text_grouped",
        choices=["standard_text_grouped", "product_disjoint", "chronological"],
    )
    parser.add_argument("--model-dir", default="results/baseline")
    parser.add_argument("--output-dir", default="results/robustness/curated")
    args = parser.parse_args()
    path = Path(args.input)
    df = (
        pd.read_json(path, lines=True)
        if path.suffix.lower() == ".jsonl"
        else pd.read_csv(path)
    )
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Challenge file missing columns: {sorted(missing)}")
    df = df[
        df["validation_status"]
        .astype(str)
        .str.lower()
        .isin(["human_validated", "validated"])
    ].copy()
    if df.empty:
        raise ValueError(
            "No human-validated rows found. Unvalidated examples are excluded by design."
        )
    for c in ("original_label", "transformed_label"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
        if not df[c].isin([0, 1]).all():
            raise ValueError(f"{c} must contain only 0 (negative) or 1 (positive).")
    base = Path(args.model_dir) / args.protocol
    vec, clf = joblib.load(base / "tfidf_vectorizer.joblib"), joblib.load(
        base / "logistic_regression.joblib"
    )
    original_pred = clf.predict(vec.transform(df["original_text"].astype(str))).astype(
        int
    )
    transformed_pred = clf.predict(
        vec.transform(df["transformed_text"].astype(str))
    ).astype(int)
    df["original_prediction"] = original_pred
    df["transformed_prediction"] = transformed_pred
    df["original_correct"] = original_pred == df["original_label"].to_numpy()
    df["transformed_correct"] = transformed_pred == df["transformed_label"].to_numpy()
    df["prediction_consistent"] = original_pred == transformed_pred
    summary = {
        "protocol": args.protocol,
        "n_human_validated_pairs": int(len(df)),
        "by_transformation_type": {},
    }
    for kind, g in df.groupby("transformation_type"):
        y0, p0 = g["original_label"].to_numpy(), g["original_prediction"].to_numpy()
        y1, p1 = (
            g["transformed_label"].to_numpy(),
            g["transformed_prediction"].to_numpy(),
        )
        label_preserving = bool((g["original_label"] == g["transformed_label"]).all())
        item = {
            "n": int(len(g)),
            "original_accuracy": float(accuracy_score(y0, p0)),
            "transformed_accuracy": float(accuracy_score(y1, p1)),
            "original_macro_f1": float(
                f1_score(y0, p0, average="macro", zero_division=0)
            ),
            "transformed_macro_f1": float(
                f1_score(y1, p1, average="macro", zero_division=0)
            ),
            "prediction_consistency": float(g["prediction_consistent"].mean()),
            "original_correct_and_transformed_correct": float(
                (g["original_correct"] & g["transformed_correct"]).mean()
            ),
            "label_preserving_type": label_preserving,
        }
        if label_preserving:
            item["semantic_consistency_rate"] = float(g["prediction_consistent"].mean())
            item["conditional_consistency_given_original_correct"] = (
                float(g.loc[g["original_correct"], "prediction_consistent"].mean())
                if g["original_correct"].any()
                else None
            )
        else:
            item["counterfactual_target_accuracy"] = float(
                g["transformed_correct"].mean()
            )
            item["counterfactual_sensitivity_rate"] = float(
                (g["transformed_prediction"] == g["transformed_label"]).mean()
            )
        summary["by_transformation_type"][str(kind)] = item
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.protocol}_curated_challenge_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )
    df.to_csv(out / f"{args.protocol}_curated_challenge_predictions.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
