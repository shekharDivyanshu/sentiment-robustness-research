import argparse, json
from pathlib import Path
import pandas as pd

PROTOCOLS = ["standard_text_grouped", "product_disjoint", "chronological"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilstm-dir", default="results/bilstm")
    ap.add_argument("--tfidf-dir", default="results/baseline")
    ap.add_argument(
        "--output", default="results/robustness/bilstm/model_comparison.csv"
    )
    a = ap.parse_args()
    rows = []
    for p in PROTOCOLS:
        row = {"protocol": p}
        bp = Path(a.bilstm_dir) / p / "metrics.json"
        if bp.exists():
            t = json.loads(bp.read_text()).get("test", {})
            row.update(
                {
                    f"bilstm_{k}": t.get(k)
                    for k in ["accuracy", "macro_f1", "negative_f1", "positive_f1"]
                }
            )
        else:
            row.update(
                {
                    f"bilstm_{k}": None
                    for k in ["accuracy", "macro_f1", "negative_f1", "positive_f1"]
                }
            )
        found = None
        folder = Path(a.tfidf_dir) / p
        if folder.exists():
            for f in folder.glob("*.json"):
                try:
                    obj = json.loads(f.read_text())
                    found = obj.get("test", obj)
                    if "macro_f1" in found:
                        break
                except Exception:
                    pass
        row.update(
            {
                f"tfidf_{k}": found.get(k) if found else None
                for k in ["accuracy", "macro_f1", "negative_f1", "positive_f1"]
            }
        )
        rows.append(row)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
