# ======================================
# LIGHTGBM - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from lightgbm import LGBMClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train LightGBM model
# -------------------------------
lgbm_model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=-1,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

lgbm_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(lgbm_model, "LightGBM_model.pkl")

print("✅ LightGBM model trained and saved successfully.")
