from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ======================================
# EXTRA TREES - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train Extra Trees model
# -------------------------------
et_model = ExtraTreesClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42
)

et_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(et_model, HERE / "Extra_Trees_model.pkl")

print("✅ Extra Trees model trained and saved successfully.")
