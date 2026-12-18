"""Explore and clean the same Iris dataset from Lab 9."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def main():
    df = pd.read_csv(ROOT / "data/iris.csv")
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print("\nData types and non-null counts:")
    df.info()
    print("\nDescriptive statistics:\n", df.describe().round(2).to_string())
    print("\nMissing values:\n", df.isna().sum().to_string())
    print("Exact duplicate rows:", df.duplicated().sum())
    print("\nSpecies counts:\n", df.species.value_counts().to_string())

    # Preserve original data; remove exact duplicates to avoid identical
    # feature/label rows appearing in both train and test partitions.
    clean = df.drop_duplicates().copy()
    clean = clean.dropna(subset=["species"])
    for feature in FEATURES:
        clean[feature] = pd.to_numeric(clean[feature], errors="coerce")
        # No missing values in this dataset; median is a documented fallback.
        if clean[feature].isna().any():
            clean[feature] = clean[feature].fillna(clean[feature].median())
    clean["species"] = clean["species"].str.strip()
    # Keep labels as strings: scikit-learn classifiers accept them.
    assert clean[FEATURES].notna().all().all()
    assert (clean[FEATURES] > 0).all().all()
    clean.to_csv(ROOT / "data/iris_processed.csv", index=False)
    print("\nBefore:", len(df), "After:", len(clean))
    print("Missing values after cleaning:", clean.isna().sum().sum())
    print("Duplicates after cleaning:", clean.duplicated().sum())
    print("Saved data/iris_processed.csv")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name, group in clean.groupby("species"):
        ax.scatter(group["petal_length"], group["petal_width"], label=name, alpha=.75)
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)", title="Iris petal measurements by species")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / "iris_eda.png", dpi=150)
    print("Saved iris_eda.png")

if __name__ == "__main__":
    main()
