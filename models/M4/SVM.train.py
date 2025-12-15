# ================================
# SVM - TRAINING SCRIPT
# ================================

import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Feature Scaling (VERY IMPORTANT)
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# -------------------------------
# Train SVM model
# -------------------------------
svm_model = SVC(kernel="rbf", C=1)
svm_model.fit(X_train_scaled, y_train)

# -------------------------------
# Save model & scaler
# -------------------------------
joblib.dump(svm_model, "SVM_model.pkl")
joblib.dump(scaler, "SVM_scaler.pkl")

print("✅ SVM model trained and saved successfully.")
