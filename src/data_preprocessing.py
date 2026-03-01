import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_data(df):
    df = df.copy()

    # Encode target
    label_encoder = LabelEncoder()
    df["Performance"] = label_encoder.fit_transform(df["Performance"])

    y = df["Performance"]

    # ❌ DROP TARGET FROM FEATURES (THIS IS THE FIX)
    X = df.drop(columns=["Performance"])

    # Encode categorical feature
    X = pd.get_dummies(X, columns=["Participation"], drop_first=True)

    # Scale numeric features ONLY
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Return scaled features with SAME COLUMN NAMES
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

    return X_scaled, y, label_encoder, scaler