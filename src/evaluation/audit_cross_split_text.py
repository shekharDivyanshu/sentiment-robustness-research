from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

PROTOCOLS = ["product_disjoint", "chronological"]
PARTITIONS = ["train", "validation", "test"]


def load_split(root: Path, protocol: str, partition: str) -> pd.DataFrame:
    path = root / protocol / f"{partition}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.resolve()}")
    df = pd.read_parquet(path)
    if "text_group_hash" not in df:
        raise ValueError(
            f"{path} has no text_group_hash. Re-run Phase 2 preprocessing/splitting."
        )
    return df


def audit_protocol(root: Path, protocol: str, output: Path) -> dict:
    frames = {p: load_split(root, protocol, p) for p in PARTITIONS}
    hashes = {
        p: set(frames[p]["text_group_hash"].dropna().astype(str)) for p in PARTITIONS
    }
    pairwise = {}
    for i, left in enumerate(PARTITIONS):
        for right in PARTITIONS[i + 1 :]:
            shared = hashes[left] & hashes[right]
            left_rows = int(
                frames[left]["text_group_hash"].astype(str).isin(shared).sum()
            )
            right_rows = int(
                frames[right]["text_group_hash"].astype(str).isin(shared).sum()
            )
            pairwise[f"{left}__{right}"] = {
                "shared_unique_text_groups": len(shared),
                "left_rows_with_shared_text": left_rows,
                "right_rows_with_shared_text": right_rows,
                "shared_hashes": sorted(shared),
            }
    all_hashes = set.union(*hashes.values())
    membership = {}
    for p in PARTITIONS:
        for h in hashes[p]:
            membership.setdefault(h, []).append(p)
    cross_partition = {h: ps for h, ps in membership.items() if len(ps) > 1}
    report = {
        "protocol": protocol,
        "partition_rows": {p: int(len(frames[p])) for p in PARTITIONS},
        "unique_text_groups": {p: len(hashes[p]) for p in PARTITIONS},
        "cross_partition_unique_text_groups": len(cross_partition),
        "cross_partition_hashes_by_partition": {
            "__".join(ps): sum(1 for v in cross_partition.values() if v == ps)
            for ps in [
                list(x)
                for x in [
                    ("train", "validation"),
                    ("train", "test"),
                    ("validation", "test"),
                    ("train", "validation", "test"),
                ]
            ]
        },
        "pairwise": pairwise,
        "leakage_free_exact_normalized_text": len(cross_partition) == 0,
        "note": "Exact normalized text groups only; semantically similar but non-identical reviews are not detected. Hashes are not raw review text.",
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{protocol}_text_overlap_audit.json").write_text(
        json.dumps(report, indent=2)
    )
    for key, info in pairwise.items():
        if info["shared_hashes"]:
            pd.DataFrame({"text_group_hash": info["shared_hashes"]}).to_csv(
                output / f"{protocol}_{key}_shared_hashes.csv", index=False
            )
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Audit exact normalized review-text overlap across split partitions."
    )
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--output-dir", default="results/robustness/leakage_audit")
    parser.add_argument("--protocols", nargs="+", default=PROTOCOLS, choices=PROTOCOLS)
    args = parser.parse_args()
    root, out = Path(args.splits_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    reports = {p: audit_protocol(root, p, out) for p in args.protocols}
    (out / "all_overlap_audits.json").write_text(json.dumps(reports, indent=2))
    for p, r in reports.items():
        print(
            f"{p}: cross-partition exact text groups={r['cross_partition_unique_text_groups']:,}; "
            f"leakage-free={r['leakage_free_exact_normalized_text']}"
        )
    print(f"Saved audit to {out.resolve()}")


if __name__ == "__main__":
    main()
