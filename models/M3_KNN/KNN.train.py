from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ================================
# KNN - TRAINING SCRIPT
# ================================

import pandas as pd
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Feature Scaling (VERY IMPORTANT)
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# -------------------------------
# Train KNN model
# -------------------------------
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

# -------------------------------
# Save model & scaler
# -------------------------------
joblib.dump(knn_model, HERE / "KNN_model.pkl")
joblib.dump(scaler, HERE / "KNN_scaler.pkl")

print("✅ KNN model trained and saved successfully.")
