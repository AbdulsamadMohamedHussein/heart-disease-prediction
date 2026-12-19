from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ================================
# RANDOM FOREST - TRAINING SCRIPT
# ================================

import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train Random Forest model
# -------------------------------
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(rf_model, HERE / "Random_Forest_model.pkl")

print("✅ Random Forest model trained and saved successfully.")
