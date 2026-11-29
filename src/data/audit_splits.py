from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PARTITIONS = ["train", "validation", "test"]

def load_partitions(protocol_dir: Path):
    return {
        name: pd.read_parquet(protocol_dir / f"{name}.parquet")
        for name in PARTITIONS
    }

def overlap_count(a: set, b: set) -> int:
    return len(a.intersection(b))

def audit_protocol(protocol_dir: Path) -> dict:
    partitions = load_partitions(protocol_dir)
    names = list(partitions)
    report = {"protocol": protocol_dir.name, "partitions": {}}

    for name, df in partitions.items():
        report["partitions"][name] = {
            "rows": int(len(df)),
            "label_counts": {
                str(k): int(v)
                for k, v in df["label"].value_counts().sort_index().items()
            },
            "positive_rate": float(df["label"].mean()) if len(df) else None,
        }

    pairwise = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a, b = partitions[a_name], partitions[b_name]

            text_a = set(a["text_group_hash"])
            text_b = set(b["text_group_hash"])
            product_a = set(a["ProductId"].astype(str))
            product_b = set(b["ProductId"].astype(str))

            pairwise[f"{a_name}_vs_{b_name}"] = {
                "text_group_overlap": overlap_count(text_a, text_b),
                "product_overlap": overlap_count(product_a, product_b),
            }

    report["pairwise_overlap"] = pairwise

    if protocol_dir.name == "standard_text_grouped":
        report["expected_invariant"] = "text_group_overlap == 0"
        report["passed"] = all(
            x["text_group_overlap"] == 0 for x in pairwise.values()
        )

    elif protocol_dir.name == "product_disjoint":
        report["expected_invariant"] = "product_overlap == 0"
        report["passed"] = all(
            x["product_overlap"] == 0 for x in pairwise.values()
        )

    elif protocol_dir.name == "chronological":
        train_max = partitions["train"]["timestamp"].max()
        val_min = partitions["validation"]["timestamp"].min()
        val_max = partitions["validation"]["timestamp"].max()
        test_min = partitions["test"]["timestamp"].min()

        report["chronology"] = {
            "train_max_timestamp": str(train_max),
            "validation_min_timestamp": str(val_min),
            "validation_max_timestamp": str(val_max),
            "test_min_timestamp": str(test_min),
            "train_before_validation": bool(train_max <= val_min),
            "validation_before_test": bool(val_max <= test_min),
        }
        report["expected_invariant"] = (
            "train timestamps <= validation timestamps <= test timestamps"
        )
        report["passed"] = (
            report["chronology"]["train_before_validation"]
            and report["chronology"]["validation_before_test"]
        )

    # Cross-protocol text/product overlaps are diagnostics, not necessarily errors.
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", default="data/splits")
    args = parser.parse_args()

    root = Path(args.splits_dir)
    protocols = [
        "standard_text_grouped",
        "product_disjoint",
        "chronological",
    ]

    all_reports = []
    for protocol in protocols:
        protocol_dir = root / protocol
        if not protocol_dir.exists():
            raise FileNotFoundError(f"Missing split directory: {protocol_dir}")
        report = audit_protocol(protocol_dir)
        all_reports.append(report)
        print("\n" + "=" * 65)
        print(json.dumps(report, indent=2))

    output = root / "audit_report.json"
    output.write_text(json.dumps(all_reports, indent=2))
    print(f"\nAudit report saved to: {output.resolve()}")

    failed = [
        r["protocol"] for r in all_reports if not r.get("passed", False)
    ]
    if failed:
        raise SystemExit(f"Split audit failed for: {failed}")

    print("\nAll protocol-specific leakage invariants passed.")


if __name__ == "__main__":
    main()
