#!/usr/bin/env python3
"""
Phase 9 — Statistical Analysis and Uncertainty Quantification.

Uses held-out test predictions to estimate bootstrap confidence intervals and
paired model-comparison tests. It does not retrain models.

Recommended prediction CSV columns:
  true_label, predicted_label
Optional row-identity columns (preferred):
  review_id, Id, source_review_id, example_id, row_id

If there is no shared identity column, paired comparisons use row order only
when the files have the same number of rows and identical true-label sequences.
The script records this limitation in the output report.

Outputs:
  results/phase9_statistics/
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(kwargs.get('total', 0))

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]
MODEL_DIRS = {
    "TF-IDF + Logistic Regression": "baseline",
    "BiLSTM": "bilstm",
    "DistilBERT": "distilbert",
}
ID_CANDIDATES = ["review_id", "Id", "id", "source_review_id", "example_id", "row_id"]
TRUE_CANDIDATES = ["true_label", "y_true", "label", "actual_label"]
PRED_CANDIDATES = ["predicted_label", "y_pred", "prediction", "pred"]
PROB_CANDIDATES = ["positive_probability", "probability", "prob", "score"]


def find_col(df, candidates):
    return next((c for c in candidates if c in df.columns), None)


def load_predictions(path: Path):
    df = pd.read_csv(path)
    ycol = find_col(df, TRUE_CANDIDATES)
    pcol = find_col(df, PRED_CANDIDATES)
    if ycol is None or pcol is None:
        raise ValueError(
            f"{path}: expected true-label column in {TRUE_CANDIDATES} and "
            f"prediction column in {PRED_CANDIDATES}; found {list(df.columns)}"
        )
    out = pd.DataFrame({
        "y_true": pd.to_numeric(df[ycol], errors="raise").astype(int),
        "y_pred": pd.to_numeric(df[pcol], errors="raise").astype(int),
    })
    probcol = find_col(df, PROB_CANDIDATES)
    if probcol:
        out["positive_probability"] = pd.to_numeric(df[probcol], errors="coerce")
    idcol = find_col(df, ID_CANDIDATES)
    if idcol:
        out["example_id"] = df[idcol].astype(str)
    if not set(out.y_true.unique()).issubset({0, 1}):
        raise ValueError(f"{path}: y_true must use binary labels 0 and 1.")
    if not set(out.y_pred.unique()).issubset({0, 1}):
        raise ValueError(f"{path}: y_pred must use binary labels 0 and 1.")
    return out


def metric_values(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "negative_f1": float(f1_score(y, pred, pos_label=0, average="binary", zero_division=0)),
        "positive_f1": float(f1_score(y, pred, pos_label=1, average="binary", zero_division=0)),
        "negative_precision": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "negative_recall": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "positive_precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "positive_recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
    }


def stratified_bootstrap_ci(y, pred, n_boot, seed, alpha=0.05, progress_desc=None):
    """Class-stratified row bootstrap; preserves observed class counts."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pred = np.asarray(pred)
    class_indices = [np.flatnonzero(y == c) for c in [0, 1]]
    if any(len(ix) == 0 for ix in class_indices):
        raise ValueError("Both classes must be present for stratified bootstrap.")
    samples = {k: [] for k in metric_values(y, pred)}
    boot_iter = tqdm(range(n_boot), total=n_boot, desc=progress_desc or 'Bootstrap', leave=False, mininterval=1.0)
    for _ in boot_iter:
        ix = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        vals = metric_values(y[ix], pred[ix])
        for k, v in vals.items():
            samples[k].append(v)
    point = metric_values(y, pred)
    rows = []
    for metric, values in samples.items():
        lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        rows.append({
            "metric": metric, "estimate": point[metric],
            "ci_lower": float(lo), "ci_upper": float(hi),
            "confidence_level": 1 - alpha, "bootstrap_replicates": n_boot,
            "bootstrap_method": "class-stratified percentile bootstrap",
        })
    return rows


def holm_adjust(pvalues):
    """Holm family-wise error correction; preserves NaN positions."""
    p = np.asarray(pvalues, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    adjusted = np.full(len(p), np.nan)
    if len(valid) == 0:
        return adjusted
    order = valid[np.argsort(p[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def paired_bootstrap_delta(y, pred_a, pred_b, n_boot, seed, alpha=0.05, progress_desc=None):
    """Bootstrap CI for paired difference metric(B - A), resampling same rows."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    class_indices = [np.flatnonzero(y == c) for c in [0, 1]]
    deltas = {m: [] for m in ["accuracy", "macro_f1"]}
    boot_iter = tqdm(range(n_boot), total=n_boot, desc=progress_desc or 'Paired bootstrap', leave=False, mininterval=1.0)
    for _ in boot_iter:
        ix = np.concatenate([
            rng.choice(indices, size=len(indices), replace=True)
            for indices in class_indices
        ])
        ma = metric_values(y[ix], a[ix])
        mb = metric_values(y[ix], b[ix])
        for metric in deltas:
            deltas[metric].append(mb[metric] - ma[metric])
    ma = metric_values(y, a)
    mb = metric_values(y, b)
    result = {}
    for metric, values in deltas.items():
        lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        result[metric] = {
            "delta_b_minus_a": mb[metric] - ma[metric],
            "ci_lower": float(lo), "ci_upper": float(hi),
            "confidence_level": 1 - alpha,
        }
    return result


def mcnemar_exact(y, pred_a, pred_b):
    """Exact two-sided McNemar test on paired correctness disagreements."""
    y = np.asarray(y)
    ca = np.asarray(pred_a) == y
    cb = np.asarray(pred_b) == y
    b = int(np.sum(ca & ~cb))  # A correct, B wrong
    c = int(np.sum(~ca & cb))  # A wrong, B correct
    n = b + c
    p = float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue) if n else 1.0
    return {"a_correct_b_wrong": b, "a_wrong_b_correct": c,
            "discordant_pairs": n, "mcnemar_exact_p": p}


def discover_prediction(project, folder, protocol):
    base = project / "results" / folder / protocol
    candidates = [
        base / "test_predictions.csv",
        base / "predictions.csv",
    ]
    return next((p for p in candidates if p.exists()), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--output-dir", default="results/phase9_statistics")
    ap.add_argument("--bootstrap-replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--models", default="all",
                    help="all or comma-separated: tfidf,bilstm,distilbert")
    args = ap.parse_args()
    if args.bootstrap_replicates < 100:
        raise ValueError("--bootstrap-replicates should be at least 100.")
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must be between 0 and 1.")

    project = Path(args.project_root).resolve()
    out = (project / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    model_aliases = {
        "tfidf": "TF-IDF + Logistic Regression",
        "bilstm": "BiLSTM",
        "distilbert": "DistilBERT",
    }
    selected = list(MODEL_DIRS.items())
    if args.models != "all":
        wanted = {x.strip().lower() for x in args.models.split(",")}
        selected = [(name, folder) for name, folder in MODEL_DIRS.items()
                    if any(alias in wanted for alias, full in model_aliases.items() if full == name)]

    metric_rows, prediction_cache, missing = [], {}, []
    total_sets = len(selected) * len(PROTOCOLS)
    print(f'PHASE 9 — STATISTICAL ANALYSIS | {args.bootstrap_replicates:,} bootstrap replicates', flush=True)
    print(f'Project: {project}', flush=True)
    print(f'Output:  {out}', flush=True)
    print(f'Checking up to {total_sets} model/protocol prediction sets...', flush=True)
    for model, folder in selected:
        print(f'\n[{model}]', flush=True)
        for protocol in PROTOCOLS:
            print(f'  {protocol}: locating and loading predictions...', flush=True)
            path = discover_prediction(project, folder, protocol)
            if path is None:
                missing.append({"model": model, "protocol": protocol,
                                "expected": f"results/{folder}/{protocol}/test_predictions.csv"})
                continue
            try:
                df = load_predictions(path)
                prediction_cache[(model, protocol)] = (df, path)
                rows = stratified_bootstrap_ci(
                    df.y_true.to_numpy(), df.y_pred.to_numpy(),
                    args.bootstrap_replicates,
                    args.seed + len(metric_rows),
                    args.alpha,
                    progress_desc=f'{model[:18]} | {protocol[:18]}',
                )
                print(f'    completed: {len(df):,} test predictions; confidence intervals calculated', flush=True)
                for row in rows:
                    metric_rows.append({
                        "model": model, "protocol": protocol,
                        "prediction_file": str(path.relative_to(project)),
                        "n_test": len(df), **row,
                    })
            except Exception as exc:
                missing.append({"model": model, "protocol": protocol,
                                "expected": str(path.relative_to(project)),
                                "error": str(exc)})

    pd.DataFrame(metric_rows).to_csv(out / "metric_confidence_intervals.csv", index=False)
    pd.DataFrame(missing).to_csv(out / "missing_prediction_artifacts.csv", index=False)

    print(f'\nFinished individual confidence intervals for {len(prediction_cache)} prediction sets.', flush=True)
    print('Running paired model comparisons...', flush=True)
    comparison_rows = []
    pairing_notes = []
    for protocol in PROTOCOLS:
        available = [(m, prediction_cache[(m, protocol)]) for m, _ in selected
                     if (m, protocol) in prediction_cache]
        pairs = list(itertools.combinations(available, 2))
        if pairs:
            print(f'  {protocol}: checking {len(pairs)} model pairs...', flush=True)
        for (model_a, (a, path_a)), (model_b, (b, path_b)) in pairs:
            # Prefer exact example-ID alignment. Otherwise allow same-order pairing
            # only if the complete true-label sequence is identical.
            if "example_id" in a.columns and "example_id" in b.columns:
                if a.example_id.duplicated().any() or b.example_id.duplicated().any():
                    pairing_notes.append({"protocol": protocol, "model_a": model_a,
                        "model_b": model_b, "status": "not_paired",
                        "reason": "Duplicate example IDs prevent unambiguous one-to-one pairing."})
                    continue
                merged = a.merge(b, on="example_id", suffixes=("_a", "_b"), how="inner", validate="one_to_one")
                if len(merged) != len(a) or len(merged) != len(b):
                    pairing_notes.append({"protocol": protocol, "model_a": model_a,
                        "model_b": model_b, "status": "not_paired",
                        "reason": "Prediction files have different example ID sets."})
                    continue
                ya = merged.y_true_a.to_numpy()
                yb = merged.y_true_b.to_numpy()
                pa = merged.y_pred_a.to_numpy()
                pb = merged.y_pred_b.to_numpy()
                if not np.array_equal(ya, yb):
                    pairing_notes.append({"protocol": protocol, "model_a": model_a,
                        "model_b": model_b, "status": "not_paired",
                        "reason": "True labels differ after joining IDs."})
                    continue
                y = ya
                alignment = "matched by example_id"
            else:
                if len(a) != len(b) or not np.array_equal(a.y_true.to_numpy(), b.y_true.to_numpy()):
                    pairing_notes.append({"protocol": protocol, "model_a": model_a,
                        "model_b": model_b, "status": "not_paired",
                        "reason": "No common ID column and row counts/true-label sequences differ."})
                    continue
                y = a.y_true.to_numpy()
                pa, pb = a.y_pred.to_numpy(), b.y_pred.to_numpy()
                alignment = "row-order pairing; verify identical test ordering"
            delta = paired_bootstrap_delta(
                y, pa, pb, args.bootstrap_replicates,
                args.seed + len(comparison_rows) + 1000, args.alpha,
                progress_desc=f'Paired | {protocol[:12]} | {model_a[:8]} vs {model_b[:8]}',
            )
            mc = mcnemar_exact(y, pa, pb)
            for metric, d in delta.items():
                comparison_rows.append({
                    "protocol": protocol, "model_a": model_a, "model_b": model_b,
                    "metric": metric, **d, **mc,
                    "alignment": alignment, "n_paired": len(y),
                    "prediction_a": str(path_a.relative_to(project)),
                    "prediction_b": str(path_b.relative_to(project)),
                })
            print(f'    paired: {model_a} vs {model_b} ({alignment}; n={len(y):,})', flush=True)
            pairing_notes.append({"protocol": protocol, "model_a": model_a,
                "model_b": model_b, "status": "paired", "reason": alignment,
                "n_paired": len(y)})

    comp = pd.DataFrame(comparison_rows)
    if not comp.empty:
        comp["mcnemar_holm_p"] = np.nan
        for protocol, idx in comp.groupby("protocol").groups.items():
            # Correct across model pairs once per protocol (McNemar p repeats for
            # accuracy and Macro-F1, so correct unique pair p-values then map back).
            subset = comp.loc[idx]
            unique = subset.drop_duplicates(["model_a", "model_b"])
            adj = holm_adjust(unique["mcnemar_exact_p"].to_numpy())
            mapping = dict(zip(zip(unique.model_a, unique.model_b), adj))
            comp.loc[idx, "mcnemar_holm_p"] = [
                mapping[(r.model_a, r.model_b)] for r in comp.loc[idx].itertuples()
            ]
    comp.to_csv(out / "paired_model_comparisons.csv", index=False)
    pd.DataFrame(pairing_notes).to_csv(out / "pairing_audit.csv", index=False)

    print('\nWriting Phase 9 reports and CSV outputs...', flush=True)
    # Compact readable report and machine-readable run metadata.
    meta = {
        "phase": 9, "method": "class-stratified percentile bootstrap",
        "bootstrap_replicates": args.bootstrap_replicates,
        "confidence_level": 1 - args.alpha, "seed": args.seed,
        "selected_models": [m for m, _ in selected],
        "protocols": PROTOCOLS,
        "paired_test": "exact two-sided McNemar; Holm correction across model pairs within protocol",
        "pairing_policy": "match by common example ID; otherwise same row order only when true-label sequences match",
        "caveats": [
            "Bootstrap intervals quantify test-set sampling uncertainty, not training-seed variability.",
            "McNemar comparisons require paired predictions on the same examples.",
            "Row-order pairing must be independently verified when no example ID is available.",
            "Statistical significance does not imply practical significance or causal superiority.",
        ],
    }
    (out / "phase9_analysis_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = [
        "PHASE 9 — STATISTICAL ANALYSIS",
        "",
        f"Bootstrap replicates: {args.bootstrap_replicates}",
        f"Confidence level: {1-args.alpha:.1%}",
        f"Prediction sets analyzed: {len(prediction_cache)}",
        f"Metric confidence-interval rows: {len(metric_rows)}",
        f"Paired comparison rows: {len(comp)}",
        f"Missing/unreadable prediction artifacts: {len(missing)}",
        "",
        "Interpretation:",
        "- Confidence intervals use a class-stratified bootstrap over held-out test rows.",
        "- Paired model tests use exact two-sided McNemar tests on correctness disagreements.",
        "- Holm adjustment controls family-wise error across model pairs within each protocol.",
        "- Bootstrap intervals do not capture variation from random initialization or training seeds.",
        "- If pairing audit says row-order pairing, verify identical test-row ordering before citing tests.",
        "- If prediction CSVs lack example IDs, add a stable ID column and regenerate evaluations where possible.",
        "",
        "Do not claim a model is statistically superior solely from point estimates.",
        "Report effect sizes, confidence intervals, adjusted p-values, and the exact paired sample.",
    ]
    (out / "phase9_statistical_analysis_report.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))
    print("\nGenerated files:")
    for p in sorted(out.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    main()
