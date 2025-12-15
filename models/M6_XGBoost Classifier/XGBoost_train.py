# ======================================
# XGBOOST - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from xgboost import XGBClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train XGBoost model
# -------------------------------
xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(xgb_model, "XGBoost_model.pkl")

print("✅ XGBoost model trained and saved successfully.")
