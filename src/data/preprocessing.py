from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["Id", "ProductId", "Score", "Time", "Text"]


def normalize_for_grouping(text: str) -> str:
    """Conservative normalization used only to identify exact-text duplicates.

    This does not replace the original text used by NLP models.
    """
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def stable_text_hash(text: str) -> str:
    normalized = normalize_for_grouping(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_and_prepare(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path.resolve()}")

    # Read only columns needed for this research; preserve raw review text.
    df = pd.read_csv(
        input_path,
        usecols=lambda c: c in REQUIRED_COLUMNS + ["Summary", "UserId"],
        low_memory=False,
    )

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    initial_rows = len(df)

    # Remove duplicate review IDs, keeping the first occurrence.
    df = df.drop_duplicates(subset=["Id"], keep="first").copy()

    df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce")
    df["Text"] = df["Text"].fillna("").astype(str)
    df["ProductId"] = df["ProductId"].fillna("").astype(str)

    # Keep only binary sentiment labels; neutral rating 3 is excluded.
    df = df[df["Score"].isin([1, 2, 4, 5])].copy()

    # Remove records without usable text, product ID, or timestamp.
    df = df[
        df["Text"].str.strip().ne("")
        & df["ProductId"].str.strip().ne("")
        & df["Time"].notna()
    ].copy()

    df["label"] = df["Score"].map({1: 0, 2: 0, 4: 1, 5: 1}).astype("int8")
    df["timestamp"] = pd.to_datetime(
        df["Time"], unit="s", errors="coerce", utc=True
    )
    df = df[df["timestamp"].notna()].copy()

    # Keep original Text unchanged for model input.
    # Normalized text and hash are metadata for leakage audits/grouping only.
    df["text_group_hash"] = df["Text"].map(stable_text_hash)

    df = df.reset_index(drop=True)

    metadata = {
        "input_path": str(input_path),
        "initial_rows": int(initial_rows),
        "prepared_rows": int(len(df)),
        "removed_rows": int(initial_rows - len(df)),
        "rating_counts_retained": {
            str(k): int(v)
            for k, v in df["Score"].value_counts().sort_index().items()
        },
        "label_counts": {
            str(k): int(v)
            for k, v in df["label"].value_counts().sort_index().items()
        },
        "unique_products": int(df["ProductId"].nunique()),
        "unique_text_groups": int(df["text_group_hash"].nunique()),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "neutral_rating_3_excluded": True,
        "original_text_preserved": True,
    }
    return df, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/Reviews.csv")
    parser.add_argument("--output", default="data/processed/reviews.parquet")
    parser.add_argument("--metadata", default="data/processed/preprocessing_metadata.json")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df, metadata = load_and_prepare(Path(args.input))
    df.to_parquet(output_path, index=False)

    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2))

    print(json.dumps(metadata, indent=2))
    print(f"\nSaved processed data to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
