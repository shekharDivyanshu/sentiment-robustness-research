from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a human-annotation CSV from held-out review examples."
    )
    parser.add_argument(
        "--protocol", default="standard_text_grouped", choices=PROTOCOLS
    )
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument(
        "--output", default="data/challenge/semantic_challenge_to_annotate.csv"
    )
    parser.add_argument(
        "--pairs-per-class",
        type=int,
        default=100,
        help="Number of original reviews sampled per sentiment class.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.pairs_per_class < 1:
        parser.error("--pairs-per-class must be at least 1")

    test_path = Path(args.splits_dir) / args.protocol / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing held-out test split: {test_path.resolve()}")

    test = pd.read_parquet(test_path)
    required = {"Id", "Text", "label"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(
            f"Test split missing columns {sorted(missing)}; found {test.columns.tolist()}"
        )

    test = test.dropna(subset=["Text", "label"]).copy()
    test["Text"] = test["Text"].astype(str).str.strip()
    test = test[test["Text"].ne("")].copy()
    test["label"] = pd.to_numeric(test["label"], errors="raise").astype(int)
    if not test["label"].isin([0, 1]).all():
        raise ValueError("Expected label encoding 0=negative, 1=positive.")

    counts = test["label"].value_counts().to_dict()
    insufficient = {
        label: args.pairs_per_class - int(counts.get(label, 0))
        for label in (0, 1)
        if counts.get(label, 0) < args.pairs_per_class
    }
    if insufficient:
        raise ValueError(
            f"Not enough test examples for requested sample: {insufficient}"
        )

    sampled = (
        test.groupby("label", group_keys=False)
        .sample(n=args.pairs_per_class, random_state=args.seed)
        .sort_values(["label", "Id"])
        .reset_index(drop=True)
    )

    rows = []
    for _, review in sampled.iterrows():
        source_id = str(review["Id"])
        original_text = str(review["Text"])
        original_label = int(review["label"])

        # One meaning-preserving paraphrase row.
        rows.append(
            {
                "source_review_id": source_id,
                "original_text": original_text,
                "transformed_text": "",
                "original_label": original_label,
                "transformed_label": original_label,
                "transformation_type": "paraphrase",
                "reviewer_1_decision": "pending",
                "reviewer_2_decision": "pending",
                "validation_status": "pending",
                "annotator_notes": "Write a meaning-preserving paraphrase. Preserve sentiment and factual content.",
            }
        )

        # One sentiment-changing counterfactual row.
        rows.append(
            {
                "source_review_id": source_id,
                "original_text": original_text,
                "transformed_text": "",
                "original_label": original_label,
                "transformed_label": "",
                "transformation_type": "counterfactual",
                "reviewer_1_decision": "pending",
                "reviewer_2_decision": "pending",
                "validation_status": "pending",
                "annotator_notes": "Rewrite the opinion so its sentiment genuinely reverses while retaining the product/topic where possible. Do not merely insert 'not'. Set transformed_label only after review.",
            }
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)

    metadata = {
        "protocol_source": args.protocol,
        "source_test_split": str(test_path),
        "random_seed": args.seed,
        "source_reviews_sampled": int(len(sampled)),
        "rows_to_annotate": int(len(rows)),
        "paraphrase_rows": int(
            sum(r["transformation_type"] == "paraphrase" for r in rows)
        ),
        "counterfactual_rows": int(
            sum(r["transformation_type"] == "counterfactual" for r in rows)
        ),
        "source_review_counts_by_label": {
            str(k): int(v)
            for k, v in sampled["label"].value_counts().sort_index().items()
        },
        "label_encoding": {"0": "negative", "1": "positive"},
        "status": "annotation_scaffold_only_not_research_results",
    }
    metadata_path = out.with_name(out.stem + "_metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))
    print(f"\nAnnotation CSV: {out.resolve()}")
    print(f"Metadata: {metadata_path.resolve()}")
    print("\nNo transformed text is generated or marked validated automatically.")


if __name__ == "__main__":
    main()
