import os
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, f1_score, classification_report

from data_preprocessing import preprocess_data
from feature_engineering import add_features

# Path handling
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "student_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "trained_model.pkl")

# Load data
df = pd.read_csv(DATA_PATH)
df = add_features(df)

# Preprocess
X, y, _, _ = preprocess_data(df)

# Load model
model = joblib.load(MODEL_PATH)

# Predict
y_pred = model.predict(X)

# Metrics
print("✅ Model Evaluation Results")
print("Accuracy :", accuracy_score(y, y_pred))
print("F1 Score :", f1_score(y, y_pred, average="weighted"))
print("\nClassification Report:\n")
print(classification_report(y, y_pred, zero_division=0))