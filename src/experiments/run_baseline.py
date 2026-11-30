from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROTOCOLS = [
    "standard_text_grouped",
    "product_disjoint",
    "chronological",
]

C_VALUES = [0.1, 1.0, 4.0]
CLASS_WEIGHTS = [None, "balanced"]
RANDOM_STATE = 42


def load_split(split_dir: Path, name: str) -> pd.DataFrame:
    path = split_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path.resolve()}")
    df = pd.read_parquet(path)

    required = {"Text", "label", "Id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    df = df.dropna(subset=["Text", "label"]).copy()
    df["Text"] = df["Text"].astype(str)
    df["label"] = df["label"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels in {path}")
    return df


def make_vectorizer() -> TfidfVectorizer:
    # Preserve negation words such as "not" and "never".
    # Fit this vectorizer only on the training partition during model selection.
    return TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.98,
        max_features=200_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


def make_model(c: float, class_weight: str | None) -> LogisticRegression:
    return LogisticRegression(
        C=c,
        class_weight=class_weight,
        solver="liblinear",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )


def calculate_metrics(y_true, y_pred, y_prob) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )

    result = {
        "n_examples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "negative_precision": float(precision[0]),
        "negative_recall": float(recall[0]),
        "negative_f1": float(f1[0]),
        "negative_support": int(support[0]),
        "positive_precision": float(precision[1]),
        "positive_recall": float(recall[1]),
        "positive_f1": float(f1[1]),
        "positive_support": int(support[1]),
        "confusion_matrix_labels_0_negative_1_positive": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }

    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        result["average_precision_positive_class"] = float(
            average_precision_score(y_true, y_prob)
        )
    else:
        result["roc_auc"] = None
        result["average_precision_positive_class"] = None

    return result


def run_protocol(protocol: str, splits_root: Path, output_root: Path):
    print("\n" + "=" * 78)
    print(f"PROTOCOL: {protocol}")
    print("=" * 78)

    split_dir = splits_root / protocol
    train = load_split(split_dir, "train")
    val = load_split(split_dir, "validation")
    test = load_split(split_dir, "test")

    print(
        f"Rows | train={len(train):,}, validation={len(val):,}, " f"test={len(test):,}"
    )
    print(
        "Positive rate | "
        f"train={train['label'].mean():.4f}, "
        f"validation={val['label'].mean():.4f}, "
        f"test={test['label'].mean():.4f}"
    )

    protocol_output = output_root / protocol
    protocol_output.mkdir(parents=True, exist_ok=True)

    # Phase A: fit vocabulary and IDF statistics on training text only.
    print("\nFitting TF-IDF on training text only...")
    vectorizer = make_vectorizer()
    x_train = vectorizer.fit_transform(train["Text"])
    x_val = vectorizer.transform(val["Text"])

    y_train = train["label"].to_numpy()
    y_val = val["label"].to_numpy()

    print(
        f"TF-IDF shape: train={x_train.shape}, validation={x_val.shape}; "
        f"nonzero train entries={x_train.nnz:,}"
    )

    # Phase B: select C and class weighting using validation Macro-F1.
    tuning_rows = []
    best = None

    for class_weight in CLASS_WEIGHTS:
        for c in C_VALUES:
            print(f"\nTraining Logistic Regression: C={c}, class_weight={class_weight}")
            model = make_model(c, class_weight)

            start = time.time()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_train, y_train)

            convergence_warning = any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )

            val_pred = model.predict(x_val)
            val_prob = model.predict_proba(x_val)[:, 1]
            metrics = calculate_metrics(y_val, val_pred, val_prob)

            row = {
                "C": c,
                "class_weight": class_weight,
                "validation_macro_f1": metrics["macro_f1"],
                "validation_accuracy": metrics["accuracy"],
                "validation_negative_f1": metrics["negative_f1"],
                "validation_positive_f1": metrics["positive_f1"],
                "convergence_warning": convergence_warning,
                "fit_seconds": round(time.time() - start, 2),
            }
            tuning_rows.append(row)

            print(
                f"Validation Macro-F1={metrics['macro_f1']:.4f}, "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Negative F1={metrics['negative_f1']:.4f}, "
                f"Positive F1={metrics['positive_f1']:.4f}"
            )

            # Macro-F1 is the primary selection metric because labels are imbalanced.
            # Deterministic tie-break: prefer the unweighted model, then smaller C.
            tie_key = (
                metrics["macro_f1"],
                1 if class_weight is None else 0,
                -c,
            )
            if best is None or tie_key > best["tie_key"]:
                best = {
                    "C": c,
                    "class_weight": class_weight,
                    "tie_key": tie_key,
                    "validation_metrics": metrics,
                }

    tuning_df = pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_accuracy"],
        ascending=False,
    )
    tuning_df.to_csv(protocol_output / "validation_tuning.csv", index=False)

    print("\nSelected configuration:")
    print({k: best[k] for k in ["C", "class_weight"]})
    print("Best validation Macro-F1:", round(best["validation_metrics"]["macro_f1"], 4))

    # Phase C: refit TF-IDF and classifier on train + validation.
    # The test partition remains untouched until final evaluation.
    print("\nRefitting selected model on train + validation...")
    train_val = pd.concat([train, val], ignore_index=True)

    final_vectorizer = make_vectorizer()
    x_train_val = final_vectorizer.fit_transform(train_val["Text"])
    x_test = final_vectorizer.transform(test["Text"])

    final_model = make_model(best["C"], best["class_weight"])
    final_model.fit(x_train_val, train_val["label"].to_numpy())

    # Phase D: one final evaluation on the untouched test partition.
    y_test = test["label"].to_numpy()
    y_pred = final_model.predict(x_test)
    y_prob = final_model.predict_proba(x_test)[:, 1]
    test_metrics = calculate_metrics(y_test, y_pred, y_prob)

    print("\nFINAL TEST RESULTS")
    print(json.dumps(test_metrics, indent=2))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["negative", "positive"],
            zero_division=0,
            digits=4,
        )
    )

    # Save predictions with source identifiers for later paired analyses.
    predictions = pd.DataFrame(
        {
            "Id": test["Id"].to_numpy(),
            "y_true": y_test,
            "y_pred": y_pred,
            "probability_positive": y_prob,
            "correct": (y_test == y_pred),
        }
    )
    predictions.to_parquet(
        protocol_output / "test_predictions.parquet",
        index=False,
    )

    # Persist fitted artifacts for reproducibility and future inference.
    joblib.dump(
        final_vectorizer,
        protocol_output / "tfidf_vectorizer.joblib",
        compress=3,
    )
    joblib.dump(
        final_model,
        protocol_output / "logistic_regression.joblib",
        compress=3,
    )

    summary = {
        "protocol": protocol,
        "random_state": RANDOM_STATE,
        "vectorizer": {
            "ngram_range": [1, 2],
            "min_df": 3,
            "max_df": 0.98,
            "max_features": 200000,
            "sublinear_tf": True,
            "lowercase": True,
            "stop_words": None,
        },
        "selection_metric": "validation_macro_f1",
        "selected_hyperparameters": {
            "C": best["C"],
            "class_weight": best["class_weight"],
        },
        "validation_metrics_at_selection": best["validation_metrics"],
        "test_metrics": test_metrics,
        "test_is_used_for_model_selection": False,
        "final_fit_uses_train_plus_validation": True,
        "tfidf_fit_uses_test_text": False,
        "train_rows": int(len(train)),
        "validation_rows": int(len(val)),
        "test_rows": int(len(test)),
        "vocabulary_size": int(len(final_vectorizer.vocabulary_)),
    }

    (protocol_output / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"\nArtifacts saved to: {protocol_output.resolve()}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression baselines."
    )
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--output-dir", default="results/baseline")
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=PROTOCOLS,
        choices=PROTOCOLS,
    )
    args = parser.parse_args()

    splits_root = Path(args.splits_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for protocol in args.protocols:
        all_results[protocol] = run_protocol(protocol, splits_root, output_root)

    (output_root / "all_protocol_results.json").write_text(
        json.dumps(all_results, indent=2)
    )
    print("\nAll requested baseline experiments completed.")


if __name__ == "__main__":
    main()
