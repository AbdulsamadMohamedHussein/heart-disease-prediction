from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ======================================
# LOGISTIC REGRESSION - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Feature Scaling (IMPORTANT)
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# -------------------------------
# Train Logistic Regression model
# -------------------------------
lr_model = LogisticRegression(
    penalty="l2",
    C=1.0,
    max_iter=1000,
    solver="lbfgs"
)

lr_model.fit(X_train_scaled, y_train)

# -------------------------------
# Save model & scaler
# -------------------------------
joblib.dump(lr_model, HERE / "Logistic_Regression_model.pkl")
joblib.dump(scaler, HERE / "Logistic_Regression_scaler.pkl")

print("✅ Logistic Regression model trained and saved successfully.")
