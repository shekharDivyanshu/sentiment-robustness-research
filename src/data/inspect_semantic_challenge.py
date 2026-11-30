import argparse, json
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
a = p.parse_args()
path = Path(a.input)
df = pd.read_csv(path)
print("Rows:", len(df))
for col in [
    "transformation_type",
    "validation_status",
    "reviewer_1_decision",
    "reviewer_2_decision",
    "adjudication_decision",
]:
    if col in df:
        print(f"\n{col}:")
        print(df[col].fillna("<blank>").value_counts(dropna=False).to_string())
if "transformed_text" in df:
    print(
        "\nNon-empty transformed_text:",
        int(df.transformed_text.fillna("").astype(str).str.strip().ne("").sum()),
    )
