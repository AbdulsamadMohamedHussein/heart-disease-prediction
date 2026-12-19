from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ======================================
# CATBOOST - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from catboost import CatBoostClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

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
    verbose=False,
    train_dir=str(HERE / "catboost_info")
)

cat_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(cat_model, HERE / "CatBoost_model.pkl")

print("✅ CatBoost model trained and saved successfully.")
