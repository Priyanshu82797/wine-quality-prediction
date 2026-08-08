is of "good" or "bad" quality.

---

## Features

*   **Exploratory Data Analysis (EDA):** Visualizations and statistical analysis to understand the correlation between different chemical properties and wine quality.
*   **Data Preprocessing:** Handling missing values, scaling features, and addressing class imbalance (if applicable).
*   **Model Training & Evaluation:** Utilizes algorithms like Random Forest, Decision Trees, Support Vector Regression (SVR), or Logistic Regression to predict the target variable.
*   **Structured Pipeline:** Clean, modularized code following best practices for machine learning projects.

---

## Dataset

This project uses the publicly available **Wine Quality Dataset** (commonly sourced from the UCI Machine Learning Repository). It typically contains data for Red and White Portuguese "Vinho Verde" wine.

*   **Input Features:** Fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, and alcohol.
*   **Target Variable:** Quality (a score between 0 and 10).

> **Note:** Place your downloaded `winequality-red.csv` or `winequality-white.csv` inside the `data/` directory before running the scripts.

---

## Project Structure

```text
wine_quality_prediction/
│
├── data/                   # Raw and processed data (ignored in git)
├── models/                 # Saved models (e.g., .pkl or .joblib)
├── notebooks/              # Jupyter notebooks for EDA and prototyping
├── src/                    # Source code for the project
│   ├── train.py            # Script to train the model
│   └── predict.py          # Script to make predictions
│
├── .gitignore              # Files and directories to be ignored by Git
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/wine_quality_prediction.git
cd wine_quality_prediction
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

**1. Training the Model**
Ensure your dataset is in the `data/` folder, then run the training script:
```bash
python src/train.py
```
This script will load the data, train the machine learning model, evaluate its performance, and save the trained model to the `models/` directory.

**2. Making Predictions**
To predict the quality of a new wine sample, you can pass the chemical features to the predict script. (Adjust the arguments based on how you set up `predict.py`):
```bash
python src/predict.py --features "7.4, 0.7, 0, 1.9, 0.076, 11, 34, 0.9978, 3.51, 0.56, 9.4"
```

---

## Future Improvements

*   Combine both Red and White wine datasets to build a generalized model.
*   Deploy the model using Flask or Streamlit to create an interactive web application.
*   Perform hyperparameter tuning to further improve model accuracy.
INTERN ID -:CITS6361
