# ======================================
# GRADIENT BOOSTING - TRAINING SCRIPT
# ======================================

import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train Gradient Boosting model
# -------------------------------
gb_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(gb_model, "Gradient_Boosting_model.pkl")

print("✅ Gradient Boosting model trained and saved successfully.")
