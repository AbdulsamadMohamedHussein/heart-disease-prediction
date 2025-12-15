# ================================
# DECISION TREE - TRAINING SCRIPT
# ================================

import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier

# -------------------------------
# Load training data
# -------------------------------
train_data = pd.read_excel("../../Heart.CSV/heart_train.xlsx")

X_train = train_data.drop("target", axis=1)
y_train = train_data["target"]

# -------------------------------
# Train Decision Tree model
# -------------------------------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# -------------------------------
# Save trained model
# -------------------------------
joblib.dump(dt_model, "Decision_Tree_model.pkl")

print("✅ Decision Tree model trained and saved successfully.")
