#!/usr/bin/env python3
"""
Phase 8 — Comparative Model Analysis

Compares TF-IDF + Logistic Regression, BiLSTM, and DistilBERT across the
standard_text_grouped, product_disjoint, and chronological protocols.

Inputs are Phase 7 outputs under results/final_paper/ by default.
Outputs are publication-oriented CSV tables, PNG figures, and a concise report.

This phase does not retrain models, infer missing values, or perform statistical
significance testing (reserved for a subsequent statistical-analysis phase).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROTOCOL_ORDER = ["standard_text_grouped", "product_disjoint", "chronological"]
MODEL_ORDER = ["TF-IDF + Logistic Regression", "BiLSTM", "DistilBERT"]
METRICS = ["accuracy", "macro_f1", "negative_f1", "positive_f1"]
DISPLAY = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "negative_f1": "Negative-class F1",
    "positive_f1": "Positive-class F1",
}
COLORS = None  # Matplotlib defaults; no hard-coded palette.


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        warnings.warn(f"Could not read {path}: {exc}")
        return pd.DataFrame()


def normalize_model(value):
    if pd.isna(value):
        return value
    s = str(value).lower()
    if "distil" in s:
        return "DistilBERT"
    if "bilstm" in s or "lstm" in s:
        return "BiLSTM"
    if "tf" in s or "logistic" in s or "baseline" in s:
        return "TF-IDF + Logistic Regression"
    return str(value)


def load_clean(input_dir: Path) -> pd.DataFrame:
    df = read_csv(input_dir / "model_performance_comparison.csv")
    if df.empty:
        raise FileNotFoundError(
            f"No rows found in {input_dir/'model_performance_comparison.csv'}. "
            "Run Phase 7 after placing the model result files in results/."
        )
    if "model" not in df or "protocol" not in df:
        raise ValueError("Clean comparison CSV must contain model and protocol columns.")
    df["model"] = df["model"].map(normalize_model)
    for col in METRICS:
        if col not in df:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["protocol"].isin(PROTOCOL_ORDER)].copy()
    return df


def save_metric_tables(df: pd.DataFrame, out: Path):
    df.to_csv(out / "clean_performance_long.csv", index=False)
    for metric in METRICS:
        pivot = df.pivot_table(index="protocol", columns="model", values=metric, aggfunc="first")
        pivot = pivot.reindex(PROTOCOL_ORDER)
        pivot = pivot.reindex(columns=[m for m in MODEL_ORDER if m in pivot.columns])
        pivot.to_csv(out / f"{metric}_comparison_by_protocol.csv")

    available = [m for m in METRICS if df[m].notna().any()]
    rows = []
    for protocol in PROTOCOL_ORDER:
        part = df[df.protocol == protocol]
        for metric in available:
            valid = part.dropna(subset=[metric]).sort_values(metric, ascending=False)
            if valid.empty:
                continue
            best = valid.iloc[0]
            for _, r in valid.iterrows():
                rows.append({
                    "protocol": protocol, "metric": metric, "model": r["model"],
                    "value": r[metric], "rank": int(valid[metric].rank(
                        ascending=False, method="min").loc[r.name]),
                    "best_model": best["model"], "gap_to_best": best[metric] - r[metric],
                })
    pd.DataFrame(rows).to_csv(out / "model_metric_ranking.csv", index=False)

    # Macro-F1 differences relative to TF-IDF baseline, only where both exist.
    deltas = []
    for protocol in PROTOCOL_ORDER:
        p = df[df.protocol == protocol].set_index("model")
        base = p["macro_f1"].get("TF-IDF + Logistic Regression", np.nan)
        for model in MODEL_ORDER:
            value = p["macro_f1"].get(model, np.nan)
            deltas.append({
                "protocol": protocol, "model": model,
                "macro_f1": value, "tfidf_macro_f1": base,
                "delta_vs_tfidf": value - base if pd.notna(value) and pd.notna(base) else np.nan,
                "delta_percentage_points": (value - base) * 100
                if pd.notna(value) and pd.notna(base) else np.nan,
            })
    pd.DataFrame(deltas).to_csv(out / "macro_f1_delta_vs_tfidf.csv", index=False)


def plot_metric_by_protocol(df: pd.DataFrame, metric: str, out: Path):
    data = df.pivot_table(index="protocol", columns="model", values=metric, aggfunc="first")
    data = data.reindex(PROTOCOL_ORDER)
    cols = [m for m in MODEL_ORDER if m in data.columns and data[m].notna().any()]
    if not cols or data[cols].dropna(how="all").empty:
        return
    ax = data[cols].plot(kind="bar", figsize=(10, 5), width=0.78)
    ax.set_title(f"{DISPLAY[metric]} by evaluation protocol")
    ax.set_xlabel("Evaluation protocol")
    ax.set_ylabel(DISPLAY[metric])
    ax.set_ylim(0, 1)
    ax.set_xticklabels([x.replace("_", "\n") for x in data.index], rotation=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Model", loc="best")
    plt.tight_layout()
    plt.savefig(out / f"figure_{metric}_by_protocol.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_model_heatmap(df: pd.DataFrame, out: Path):
    if df.empty or not df["macro_f1"].notna().any():
        return
    p = df.pivot_table(index="model", columns="protocol", values="macro_f1", aggfunc="first")
    p = p.reindex(index=[m for m in MODEL_ORDER if m in p.index],
                  columns=PROTOCOL_ORDER)
    if p.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(p.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(p.columns)), [x.replace("_", "\n") for x in p.columns])
    ax.set_yticks(range(len(p.index)), p.index)
    ax.set_title("Macro-F1 across models and evaluation protocols")
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.iloc[i, j]
            ax.text(j, i, f"{v:.3f}" if pd.notna(v) else "N/A",
                    ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Macro-F1")
    fig.tight_layout()
    fig.savefig(out / "figure_macro_f1_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_robustness(typo: pd.DataFrame, out: Path):
    if typo.empty:
        return
    # Supports common output column names; preserve source fields in CSV.
    rate_col = next((c for c in ["perturbation_rate", "rate", "typo_rate"] if c in typo), None)
    score_col = next((c for c in ["macro_f1", "perturbed_macro_f1", "typo_macro_f1"] if c in typo), None)
    model_col = next((c for c in ["model", "model_name"] if c in typo), None)
    protocol_col = next((c for c in ["protocol", "split_protocol"] if c in typo), None)
    if not all([rate_col, score_col, model_col]):
        return
    d = typo.copy()
    d[rate_col] = pd.to_numeric(d[rate_col], errors="coerce")
    d[score_col] = pd.to_numeric(d[score_col], errors="coerce")
    d[model_col] = d[model_col].map(normalize_model)
    d = d.dropna(subset=[rate_col, score_col])
    if d.empty:
        return
    group = [model_col, rate_col] + ([protocol_col] if protocol_col else [])
    agg = d.groupby(group, dropna=False)[score_col].mean().reset_index()
    agg.to_csv(out / "typo_robustness_plot_data.csv", index=False)
    if protocol_col:
        protocols = [p for p in PROTOCOL_ORDER if p in agg[protocol_col].astype(str).unique()]
        fig, axes = plt.subplots(1, max(1, len(protocols)), figsize=(5*max(1,len(protocols)),4), squeeze=False)
        for ax, protocol in zip(axes[0], protocols):
            sub = agg[agg[protocol_col] == protocol]
            for model in MODEL_ORDER:
                line = sub[sub[model_col] == model].sort_values(rate_col)
                if not line.empty:
                    ax.plot(line[rate_col], line[score_col], marker="o", label=model)
            ax.set_title(protocol.replace("_", " "))
            ax.set_xlabel("Perturbation rate")
            ax.set_ylabel("Macro-F1")
            ax.set_ylim(0,1)
            ax.grid(alpha=.25)
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/"figure_typo_robustness.png",dpi=300,bbox_inches="tight")
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(7,4.5))
        for model in MODEL_ORDER:
            line=agg[agg[model_col]==model].sort_values(rate_col)
            if not line.empty: ax.plot(line[rate_col],line[score_col],marker="o",label=model)
        ax.set(title="Typo robustness by model",xlabel="Perturbation rate",ylabel="Macro-F1",ylim=(0,1))
        ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(out/"figure_typo_robustness.png",dpi=300,bbox_inches="tight")
        plt.close(fig)


def summarize_semantic(semantic: pd.DataFrame, out: Path):
    if semantic.empty:
        return
    semantic.to_csv(out / "semantic_comparison_source.csv", index=False)
    # No universal metric naming convention: export source rows intact, and do not
    # merge semantically different fields into invented aggregate scores.


def write_report(df: pd.DataFrame, typo: pd.DataFrame, semantic: pd.DataFrame, out: Path):
    lines = [
        "PHASE 8 — COMPARATIVE MODEL ANALYSIS",
        "",
        f"Clean performance records: {len(df)}",
        f"Typo robustness records: {len(typo)}",
        f"Semantic evaluation records: {len(semantic)}",
        "",
        "Macro-F1 observations from available records:",
    ]
    if not df.empty and df["macro_f1"].notna().any():
        for protocol in PROTOCOL_ORDER:
            part = df[(df.protocol == protocol) & df.macro_f1.notna()].sort_values("macro_f1",ascending=False)
            if part.empty:
                lines.append(f"- {protocol}: no Macro-F1 records found")
            else:
                top=part.iloc[0]
                lines.append(f"- {protocol}: highest observed Macro-F1 is {top['macro_f1']:.4f} ({top['model']}).")
    else:
        lines.append("- No usable clean Macro-F1 values were found.")
    lines += [
        "",
        "Interpretation cautions:",
        "- Rankings are descriptive, not statistically significant claims.",
        "- Compare models only when they use the same test split and label mapping.",
        "- Robustness comparisons require the same source examples and identical perturbations.",
        "- Semantic results should use human-validated transformations for primary claims.",
        "- Missing cells are left missing; no results are imputed.",
        "",
        "See the CSV tables and PNG figures in this directory for source-backed comparisons.",
    ]
    (out/"phase8_comparative_analysis_report.txt").write_text("\n".join(lines),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",default=".")
    ap.add_argument("--input-dir",default="results/final_paper")
    ap.add_argument("--output-dir",default="results/phase8_comparison")
    args=ap.parse_args()
    root=Path(args.project_root).resolve()
    inp=(root/args.input_dir).resolve()
    out=(root/args.output_dir).resolve()
    out.mkdir(parents=True,exist_ok=True)

    clean=load_clean(inp)
    save_metric_tables(clean,out)
    for metric in METRICS:
        plot_metric_by_protocol(clean,metric,out)
    plot_model_heatmap(clean,out)

    typo=read_csv(inp/"typo_robustness_comparison.csv")
    typo.to_csv(out/"typo_robustness_comparison_source.csv",index=False)
    plot_robustness(typo,out)

    semantic=read_csv(inp/"semantic_consistency_comparison.csv")
    summarize_semantic(semantic,out)
    write_report(clean,typo,semantic,out)

    print(f"Phase 8 complete. Output: {out}")
    for p in sorted(out.iterdir()):
        print(" -",p.name)
    if clean.empty:
        print("WARNING: no clean metrics found; run Phase 7 after model runs finish.")
    if typo.empty:
        print("WARNING: no typo robustness rows found; robustness comparison figure not generated.")
    if semantic.empty:
        print("WARNING: no semantic evaluation rows found; semantic source table is unavailable.")

if __name__=="__main__":
    main()
