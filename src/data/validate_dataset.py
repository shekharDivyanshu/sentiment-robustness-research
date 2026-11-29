
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw/Reviews.csv")

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head())

    print("\nRating distribution:")
    print(df["Score"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:", df.duplicated().sum())

    print("\nProduct count:", df["ProductId"].nunique())

    print("\nDate range:")
    print(df["Time"].min(), df["Time"].max())


if __name__ == "__main__":
    main()
