import argparse, json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from src.evaluation.bilstm_inference import load_bilstm, predict_texts


def mf(y, p):
    return float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--protocol", default="standard_text_grouped")
    ap.add_argument("--model-dir", default="results/bilstm")
    ap.add_argument("--output-dir", default="results/robustness/bilstm/semantic")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--include-ai-reviewed", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    req = [
        "original_text",
        "transformed_text",
        "original_label",
        "transformed_label",
        "transformation_type",
        "validation_status",
    ]
    missing = [x for x in req if x not in df]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    st = df.validation_status.fillna("").astype(str).str.lower().str.strip()
    keep = st.isin(["human_validated", "validated"])
    if a.include_ai_reviewed and "ai_review_status" in df:
        keep |= df.ai_review_status.fillna("").astype(str).str.lower().eq("ai_accepted")
    df = df[keep].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("No eligible rows. Default requires human-validated rows.")
    for c in ["original_label", "transformed_label"]:
        df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
    kind = df.transformation_type.astype(str).str.lower()
    bad = ((kind == "paraphrase") & (df.original_label != df.transformed_label)) | (
        (kind == "counterfactual") & (df.original_label == df.transformed_label)
    )
    if bad.any():
        raise ValueError(
            f"{bad.sum()} rows violate paraphrase/counterfactual label rules"
        )
    m, v, c, d = load_bilstm(Path(a.model_dir) / a.protocol, a.device)
    n = len(df)
    texts = (
        df.original_text.fillna("").astype(str).tolist()
        + df.transformed_text.fillna("").astype(str).tolist()
    )
    p, pr = predict_texts(texts, m, v, c["max_length"], d, a.batch_size)
    p0, p1 = p[:n], p[n:]
    df["original_prediction"] = p0
    df["transformed_prediction"] = p1
    df["original_probability_positive"] = pr[:n]
    df["transformed_probability_positive"] = pr[n:]
    df["prediction_consistent"] = p0 == p1
    df["original_correct"] = p0 == df.original_label
    df["transformed_correct"] = p1 == df.transformed_label
    by = {}
    for k, g in df.groupby(df.transformation_type.astype(str).str.lower()):
        y0 = g.original_label.to_numpy()
        y1 = g.transformed_label.to_numpy()
        q0 = g.original_prediction.to_numpy()
        q1 = g.transformed_prediction.to_numpy()
        same = q0 == q1
        item = {
            "n_pairs": len(g),
            "original_accuracy": float(accuracy_score(y0, q0)),
            "transformed_accuracy": float(accuracy_score(y1, q1)),
            "original_macro_f1": mf(y0, q0),
            "transformed_macro_f1": mf(y1, q1),
            "prediction_consistency": float(same.mean()),
        }
        if k == "paraphrase":
            item["semantic_consistency_rate"] = float(same.mean())
            ok = q0 == y0
            item["conditional_consistency_given_original_correct"] = (
                float(same[ok].mean()) if ok.any() else None
            )
        elif k == "counterfactual":
            item["prediction_flip_rate"] = float((q0 != q1).mean())
            item["counterfactual_target_accuracy"] = float((q1 == y1).mean())
            item["target_directed_success"] = float(((q0 == y0) & (q1 == y1)).mean())
        by[k] = item
    summary = {
        "model": "BiLSTM",
        "protocol": a.protocol,
        "n_pairs": n,
        "annotation_basis": (
            "includes_ai_screened" if a.include_ai_reviewed else "human_validated_only"
        ),
        "metrics_by_transformation_type": by,
    }
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.protocol}_bilstm_semantic_metrics.json").write_text(
        json.dumps(summary, indent=2)
    )
    df.to_csv(out / f"{a.protocol}_bilstm_semantic_predictions.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
