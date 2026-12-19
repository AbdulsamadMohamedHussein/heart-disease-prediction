from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ======================================
# ADABOOST - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel(DATA_DIR / "heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Base estimator (weak learner)
# -------------------------------
base_estimator = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)

# -------------------------------
# Train AdaBoost model
# -------------------------------
ada_model = AdaBoostClassifier(
    estimator=base_estimator,
    n_estimators=300,
    learning_rate=0.05,
    random_state=42
)

ada_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(ada_model, HERE / "AdaBoost_model.pkl")

print("✅ AdaBoost model trained and saved successfully.")
