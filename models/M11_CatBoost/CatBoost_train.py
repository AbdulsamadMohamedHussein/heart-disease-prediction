# ======================================
# CATBOOST - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from catboost import CatBoostClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train CatBoost model
# -------------------------------
cat_model = CatBoostClassifier(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    loss_function="Logloss",
    random_state=42,
    verbose=False
)

cat_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(cat_model, "CatBoost_model.pkl")

print("✅ CatBoost model trained and saved successfully.")
