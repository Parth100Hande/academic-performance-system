import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from data_preprocessing import preprocess_data
from feature_engineering import add_features

# -------------------------------------------------
# PATH HANDLING (ROBUST & DEPLOYMENT-SAFE)
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "student_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "model")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
df = pd.read_csv(DATA_PATH)

# -------------------------------------------------
# FEATURE ENGINEERING
# -------------------------------------------------
df = add_features(df)

# -------------------------------------------------
# PREPROCESSING (ENCODING + SCALING)
# -------------------------------------------------
X, y, label_encoder, scaler = preprocess_data(df)

# -------------------------------------------------
# TRAIN-TEST SPLIT
# -------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y   # IMPORTANT: keeps class balance
)

# -------------------------------------------------
# LEVEL 3 MODEL (BALANCED RANDOM FOREST)
# -------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced",   # ⭐ LEVEL 3 IMPROVEMENT
    random_state=42
)

# -------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------
model.fit(X_train, y_train)

# -------------------------------------------------
# SAVE MODEL & PREPROCESSING OBJECTS
# -------------------------------------------------
joblib.dump(model, os.path.join(MODEL_DIR, "trained_model.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("✅ Model trained and saved successfully")