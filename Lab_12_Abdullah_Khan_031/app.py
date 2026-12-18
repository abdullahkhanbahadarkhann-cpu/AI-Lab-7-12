"""Single-page Flask application using the saved Lab 11 model."""
from pathlib import Path
import math
import joblib
import pandas as pd
from flask import Flask, render_template, request

ROOT = Path(__file__).parent
app = Flask(__name__)
model = joblib.load(ROOT / "model.pkl")
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = ["Sepal length", "Sepal width", "Petal length", "Petal width"]

@app.route("/", methods=["GET", "POST"])
def index():
    values = dict(zip(FEATURES, ["5.1", "3.5", "1.4", "0.2"]))
    prediction, error = None, None
    if request.method == "POST":
        values = {name: request.form.get(name, "") for name in FEATURES}
        try:
            numbers = [float(values[name]) for name in FEATURES]
            if any(not math.isfinite(v) or v <= 0 or v > 20 for v in numbers):
                raise ValueError
            row = pd.DataFrame([numbers], columns=FEATURES)
            prediction = str(model.predict(row)[0])
        except (ValueError, TypeError):
            error = "Enter four finite, positive measurements in centimeters (at most 20 cm)."
    return render_template("index.html", fields=zip(FEATURES, LABELS),
                           values=values, prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
