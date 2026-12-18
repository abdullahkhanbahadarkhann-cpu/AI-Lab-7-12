"""Inspect the Iris dataset without training a model."""
from pathlib import Path
import pandas as pd

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"

def main():
    df = pd.read_csv(Path(__file__).parent / "data/iris.csv")
    print("First five rows:\n", df.head().to_string(index=False))
    print("\nLast five rows:\n", df.tail().to_string(index=False))
    print("\nShape:", df.shape)
    print("Columns:", list(df.columns))
    print("Target:", TARGET)
    print("Features:", FEATURES)
    print("Missing values:", df.isna().sum().sum())
    assert set(FEATURES + [TARGET]) == set(df.columns)
    print("Schema check passed. No model was trained.")

if __name__ == "__main__":
    main()
