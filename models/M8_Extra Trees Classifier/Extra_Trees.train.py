# ======================================
# EXTRA TREES - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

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
joblib.dump(et_model, "Extra_Trees_model.pkl")

print("✅ Extra Trees model trained and saved successfully.")
