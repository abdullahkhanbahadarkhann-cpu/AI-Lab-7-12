"""Train and evaluate a reproducible Iris classifier."""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).parent
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def main():
    df = pd.read_csv(ROOT / "data/iris_processed.csv")
    X, y = df[FEATURES], df["species"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Model: DecisionTreeClassifier(max_depth=3)")
    print("Training rows:", len(X_train), "Test rows:", len(X_test))
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("Precision (macro):", round(precision_score(y_test, pred, average="macro", zero_division=0), 4))
    print("Recall (macro):", round(recall_score(y_test, pred, average="macro", zero_division=0), 4))
    print("F1 (macro):", round(f1_score(y_test, pred, average="macro", zero_division=0), 4))
    print("\nLabels:", list(model.classes_))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred, labels=model.classes_))
    print("\nClassification report:\n", classification_report(y_test, pred, zero_division=0))
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": pred}).to_csv(ROOT / "predictions.csv", index=False)
    joblib.dump(model, ROOT / "model.pkl")
    restored = joblib.load(ROOT / "model.pkl")
    assert (restored.predict(X_test) == pred).all()
    print("Model saved and prediction reload check passed.")

if __name__ == "__main__":
    main()
