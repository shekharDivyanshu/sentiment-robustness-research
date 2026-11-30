from __future__ import annotations
import argparse, json, random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]


def perturb_text(text: str, probability: float, seed: int) -> tuple[str, bool]:
    """Apply at most one local character typo to one eligible word in a review.

    This is a synthetic, label-preserving approximation, not a human-validated
    paraphrase. The original token's first/last character are retained.
    """
    rng = random.Random(seed)
    words = list(__import__("re").finditer(r"\b[A-Za-z]{5,}\b", str(text)))
    if not words or rng.random() >= probability:
        return str(text), False
    match = rng.choice(words)
    token = match.group(0)
    pos = rng.randrange(1, len(token) - 1)
    operation = rng.choice(["delete", "swap", "duplicate"])
    if operation == "delete":
        changed = token[:pos] + token[pos + 1 :]
    elif operation == "swap":
        changed = token[:pos] + token[pos + 1] + token[pos] + token[pos + 2 :]
    else:
        changed = token[:pos] + token[pos] + token[pos:]
    transformed = str(text)[: match.start()] + changed + str(text)[match.end() :]
    return transformed, transformed != str(text)


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "n_examples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "negative_precision": float(p[0]),
        "negative_recall": float(r[0]),
        "negative_f1": float(f[0]),
        "negative_support": int(s[0]),
        "positive_precision": float(p[1]),
        "positive_recall": float(r[1]),
        "positive_f1": float(f[1]),
        "positive_support": int(s[1]),
    }


def run(
    protocol: str,
    splits_dir: Path,
    model_dir: Path,
    output_dir: Path,
    max_examples: int | None,
    rates: list[float],
):
    test_path = splits_dir / protocol / "test.parquet"
    vec_path = model_dir / protocol / "tfidf_vectorizer.joblib"
    clf_path = model_dir / protocol / "logistic_regression.joblib"
    for path in (test_path, vec_path, clf_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.resolve()}")
    test = pd.read_parquet(test_path)
    if max_examples and len(test) > max_examples:
        # Deterministic stratified sample; preserves both classes for a cheaper pilot.
        test = (
            test.groupby("label", group_keys=False)
            .apply(
                lambda x: x.sample(
                    n=max(1, round(max_examples * len(x) / len(test))), random_state=42
                )
            )
            .reset_index(drop=True)
        )
    texts = test["Text"].astype(str).tolist()
    # Resolve the ground-truth sentiment labels.
    if "label" in test.columns:
        label_col = "label"
    elif "sentiment" in test.columns:
        label_col = "sentiment"
    elif "Score" in test.columns:
        test = test[test["Score"].isin([1, 2, 4, 5])].copy()
        test["label"] = test["Score"].map({1: 0, 2: 0, 4: 1, 5: 1})
        label_col = "label"
    elif "score" in test.columns:
        test = test[test["score"].isin([1, 2, 4, 5])].copy()
        test["label"] = test["score"].map({1: 0, 2: 0, 4: 1, 5: 1})
        label_col = "label"
    else:
        raise ValueError(
            f"Cannot find sentiment labels. Available columns: "
            f"{test.columns.tolist()}"
        )

    y = test[label_col].astype(int).to_numpy()
    vectorizer, model = joblib.load(vec_path), joblib.load(clf_path)
    out = output_dir / protocol
    out.mkdir(parents=True, exist_ok=True)
    clean_pred = model.predict(vectorizer.transform(texts)).astype(int)
    results = {
        "protocol": protocol,
        "perturbation": "one deterministic local character typo at most per review",
        "random_seed_base": 42,
        "sampled_test_examples": int(len(test)),
        "clean": metrics(y, clean_pred),
        "rates": {},
    }
    rows = []
    for rate in rates:
        transformed, changed = zip(
            *(
                perturb_text(t, rate, 42 + int(test.iloc[i]["Id"]))
                for i, t in enumerate(texts)
            )
        )
        pred = model.predict(vectorizer.transform(list(transformed))).astype(int)
        changed_arr = np.asarray(changed, dtype=bool)
        consistency = pred == clean_pred
        clean_correct = clean_pred == y
        key = f"{rate:.2f}"
        results["rates"][key] = {
            **metrics(y, pred),
            "actual_fraction_of_reviews_modified": float(changed_arr.mean()),
            "prediction_consistency_all": float(consistency.mean()),
            "prediction_consistency_on_clean_correct_examples": (
                float(consistency[clean_correct].mean())
                if clean_correct.any()
                else None
            ),
            "clean_to_perturbed_macro_f1_delta": float(
                f1_score(y, pred, average="macro")
                - f1_score(y, clean_pred, average="macro")
            ),
        }
        rows.append(
            pd.DataFrame(
                {
                    "Id": test["Id"].to_numpy(),
                    "y_true": y,
                    "clean_prediction": clean_pred,
                    "perturbed_prediction": pred,
                    "modified": changed_arr,
                    "prediction_consistent": consistency,
                    "perturbation_probability": rate,
                }
            )
        )
        print(
            f"{protocol} rate={rate:.2f}: Macro-F1={results['rates'][key]['macro_f1']:.4f}, "
            f"consistency={results['rates'][key]['prediction_consistency_all']:.4f}, "
            f"modified={results['rates'][key]['actual_fraction_of_reviews_modified']:.4f}"
        )
    (out / "typo_robustness_metrics.json").write_text(json.dumps(results, indent=2))
    pd.concat(rows, ignore_index=True).to_parquet(
        out / "typo_robustness_predictions.parquet", index=False
    )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate TF-IDF/LR under deterministic synthetic typo perturbations."
    )
    parser.add_argument(
        "--protocols", nargs="+", default=["standard_text_grouped"], choices=PROTOCOLS
    )
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--model-dir", default="results/baseline")
    parser.add_argument("--output-dir", default="results/robustness/typos")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional deterministic pilot sample; omit to use full test set.",
    )
    parser.add_argument("--rates", type=float, nargs="+", default=[0.10, 0.20, 0.40])
    args = parser.parse_args()
    all_results = {
        p: run(
            p,
            Path(args.splits_dir),
            Path(args.model_dir),
            Path(args.output_dir),
            args.max_examples,
            args.rates,
        )
        for p in args.protocols
    }
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "all_typo_robustness_metrics.json").write_text(
        json.dumps(all_results, indent=2)
    )


if __name__ == "__main__":
    main()
