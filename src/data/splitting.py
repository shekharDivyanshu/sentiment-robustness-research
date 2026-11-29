from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


RANDOM_STATE = 42


def stratified_group_70_15_15(
    df: pd.DataFrame,
    group_column: str,
    random_state: int = RANDOM_STATE,
):
    """Approximate 70/15/15 split without splitting groups across partitions.

    First, 3 of 10 grouped folds form the 30% temporary pool.
    Then the temporary pool is divided into approximately equal validation
    and test partitions using 2-fold StratifiedGroupKFold.
    """
    y = df["label"].to_numpy()
    groups = df[group_column].astype(str).to_numpy()
    all_indices = np.arange(len(df))

    outer = StratifiedGroupKFold(
        n_splits=10, shuffle=True, random_state=random_state
    )

    fold_assignment = np.full(len(df), -1, dtype=np.int8)
    for fold_id, (_, test_idx) in enumerate(
        outer.split(np.zeros(len(df)), y, groups)
    ):
        fold_assignment[test_idx] = fold_id

    temp_mask = np.isin(fold_assignment, [0, 1, 2])
    train_idx = all_indices[~temp_mask]
    temp_idx = all_indices[temp_mask]

    temp = df.iloc[temp_idx].reset_index(drop=True)
    temp_y = temp["label"].to_numpy()
    temp_groups = temp[group_column].astype(str).to_numpy()

    inner = StratifiedGroupKFold(
        n_splits=2, shuffle=True, random_state=random_state + 1
    )
    val_local, test_local = next(
        inner.split(np.zeros(len(temp)), temp_y, temp_groups)
    )

    val_idx = temp_idx[val_local]
    test_idx = temp_idx[test_local]

    return train_idx, val_idx, test_idx


def chronological_split(df: pd.DataFrame):
    """Split by timestamp quantiles; equal timestamps stay in one partition."""
    times = pd.to_datetime(df["timestamp"], utc=True)
    cutoff_70 = times.quantile(0.70)
    cutoff_85 = times.quantile(0.85)

    train_idx = np.flatnonzero((times <= cutoff_70).to_numpy())
    val_idx = np.flatnonzero(
        ((times > cutoff_70) & (times <= cutoff_85)).to_numpy()
    )
    test_idx = np.flatnonzero((times > cutoff_85).to_numpy())

    return train_idx, val_idx, test_idx, cutoff_70, cutoff_85


def split_stats(partitions: dict[str, pd.DataFrame]) -> dict:
    stats = {}
    for name, part in partitions.items():
        stats[name] = {
            "rows": int(len(part)),
            "positive": int((part["label"] == 1).sum()),
            "negative": int((part["label"] == 0).sum()),
            "positive_rate": float(part["label"].mean()) if len(part) else None,
            "unique_products": int(part["ProductId"].nunique()),
            "unique_text_groups": int(part["text_group_hash"].nunique()),
            "min_timestamp": str(part["timestamp"].min()) if len(part) else None,
            "max_timestamp": str(part["timestamp"].max()) if len(part) else None,
        }
    return stats


def save_protocol(
    df: pd.DataFrame,
    indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    output_root: Path,
    protocol: str,
    extra_metadata: dict | None = None,
):
    train_idx, val_idx, test_idx = indices
    partitions = {
        "train": df.iloc[train_idx].copy(),
        "validation": df.iloc[val_idx].copy(),
        "test": df.iloc[test_idx].copy(),
    }

    protocol_dir = output_root / protocol
    protocol_dir.mkdir(parents=True, exist_ok=True)

    for name, part in partitions.items():
        part.to_parquet(protocol_dir / f"{name}.parquet", index=False)

    metadata = {
        "protocol": protocol,
        "split_ratios_target": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "random_state": RANDOM_STATE,
        "partition_stats": split_stats(partitions),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    (protocol_dir / "split_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/reviews.parquet")
    parser.add_argument("--output-dir", default="data/splits")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {input_path.resolve()}. "
            "Run preprocessing.py first."
        )

    df = pd.read_parquet(input_path)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(df):,} prepared reviews.")

    # Protocol 1: random split grouped by exact normalized review text.
    standard_indices = stratified_group_70_15_15(
        df, group_column="text_group_hash"
    )
    standard_meta = save_protocol(
        df, standard_indices, output_root, "standard_text_grouped"
    )

    # Protocol 2: product-disjoint split. Products cannot cross partitions.
    product_indices = stratified_group_70_15_15(
        df, group_column="ProductId"
    )
    product_meta = save_protocol(
        df,
        product_indices,
        output_root,
        "product_disjoint",
        extra_metadata={
            "grouping_variable": "ProductId",
            "text_overlap_across_partitions_is_audited_separately": True,
        },
    )

    # Protocol 3: chronological split. All equal timestamps remain together.
    train_idx, val_idx, test_idx, cutoff_70, cutoff_85 = chronological_split(df)
    temporal_meta = save_protocol(
        df,
        (train_idx, val_idx, test_idx),
        output_root,
        "chronological",
        extra_metadata={
            "cutoff_70": str(cutoff_70),
            "cutoff_85": str(cutoff_85),
            "ordering_variable": "timestamp",
        },
    )

    summary = {
        "standard_text_grouped": standard_meta,
        "product_disjoint": product_meta,
        "chronological": temporal_meta,
    }
    (output_root / "all_split_metadata.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nSplit generation complete.")
    for protocol, metadata in summary.items():
        print(f"\n{protocol}")
        for partition, stats in metadata["partition_stats"].items():
            print(
                f"  {partition:10s}: {stats['rows']:>8,} rows | "
                f"positive={stats['positive']:,} | "
                f"negative={stats['negative']:,}"
            )
    print(f"\nSaved splits under: {output_root.resolve()}")


if __name__ == "__main__":
    main()
