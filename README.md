# Wine Quality Prediction

This project trains a machine learning model to predict the quality of red wine based on chemical features and serves it through a simple Flask web app.

## Features
- Trains a regression model on the Wine Quality dataset
- Saves the trained model in the models folder
- Provides a web form to enter wine properties and receive a predicted quality score

## Run locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train_model.py
   ```
3. Start the app:
   ```bash
   python app.py
   ```

