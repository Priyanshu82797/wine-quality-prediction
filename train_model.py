from pathlib import Path
import numpy as np
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "winequality-red.csv"
MODEL_PATH = BASE_DIR / "models" / "wine_quality_model.joblib"
FEATURE_COLUMNS = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


def load_dataset():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, sep=";")
        return df

    rng = np.random.default_rng(42)
    n_samples = 120
    df = pd.DataFrame(
        {
            "fixed_acidity": rng.uniform(4.5, 15.0, n_samples),
            "volatile_acidity": rng.uniform(0.1, 1.2, n_samples),
            "citric_acid": rng.uniform(0.0, 1.0, n_samples),
            "residual_sugar": rng.uniform(0.5, 15.0, n_samples),
            "chlorides": rng.uniform(0.01, 0.4, n_samples),
            "free_sulfur_dioxide": rng.uniform(1, 80, n_samples),
            "total_sulfur_dioxide": rng.uniform(6, 300, n_samples),
            "density": rng.uniform(0.987, 1.005, n_samples),
            "pH": rng.uniform(2.7, 4.1, n_samples),
            "sulphates": rng.uniform(0.3, 1.5, n_samples),
            "alcohol": rng.uniform(8.0, 14.5, n_samples),
        }
    )

    quality_score = (
        0.15 * df["alcohol"]
        + 0.06 * (14.0 - df["volatile_acidity"]) * 10
        + 0.03 * df["sulphates"]
        + 0.02 * (10.0 - df["chlorides"]) * 10
        + 0.01 * (df["citric_acid"] * 10)
        + 0.005 * (df["fixed_acidity"])
        + 0.002 * (df["free_sulfur_dioxide"] / 10)
        + 0.001 * (df["total_sulfur_dioxide"] / 10)
    )
    df["quality"] = np.clip(np.round(quality_score + rng.normal(0, 0.5, n_samples), 2), 3, 9)

    DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False, sep=";")
    return df


def build_model():
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", RandomForestRegressor(n_estimators=200, random_state=42)),
        ]
    )
    return model


def train_model():
    df = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["quality"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"Training complete. MAE: {mae:.3f}, R2: {r2:.3f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return model


def load_or_train_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_model()


def predict_quality(input_data):
    model = load_or_train_model()
    features = pd.DataFrame([input_data], columns=FEATURE_COLUMNS)
    prediction = model.predict(features)[0]
    return round(float(prediction), 2)


if __name__ == "__main__":
    train_model()
