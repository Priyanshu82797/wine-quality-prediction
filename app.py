from pathlib import Path

import numpy as np
from flask import Flask, render_template, request

from train_model import FEATURE_COLUMNS, load_or_train_model, predict_quality

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
app.template_folder = str(BASE_DIR / "templates")
app.static_folder = str(BASE_DIR / "static")


@app.route("/", methods=["GET"])
def index():
    defaults = {column: 0.0 for column in FEATURE_COLUMNS}
    defaults.update(
        {
            "volatile_acidity": 0.3,
            "chlorides": 0.05,
            "sulphates": 0.6,
            "alcohol": 10.0,
        }
    )
    return render_template("index.html", defaults=defaults)


@app.route("/predict", methods=["POST"])
def predict():
    data = {}
    for column in FEATURE_COLUMNS:
        raw_value = request.form.get(column, "")
        try:
            data[column] = float(raw_value)
        except (TypeError, ValueError):
            data[column] = np.nan

    prediction = predict_quality(data)
    return render_template("index.html", defaults=data, prediction=prediction)


if __name__ == "__main__":
    load_or_train_model()
    app.run(debug=True)
