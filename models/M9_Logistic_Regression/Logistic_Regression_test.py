from pathlib import Path

# Resolve the dataset and output files relative to this script,
# so the model can be run from any working directory.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parents[1]  # repository root

# ======================================
# LOGISTIC REGRESSION - TESTING & RESULTS
# ======================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# Load test data
# -------------------------------
test_data = pd.read_excel(DATA_DIR / "heart_test.xlsx")

X_test = test_data.drop("target", axis=1)
y_test = test_data["target"]

# -------------------------------
# Load scaler & model
# -------------------------------
scaler = joblib.load(HERE / "Logistic_Regression_scaler.pkl")
lr_model = joblib.load(HERE / "Logistic_Regression_model.pkl")

# -------------------------------
# Scale test data
# -------------------------------
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# Make predictions
# -------------------------------
y_pred = lr_model.predict(X_test_scaled)

# -------------------------------
# Evaluation
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

# -------------------------------
# Save results to text file
# -------------------------------
with open(HERE / "results.txt", "w") as f:
    f.write("MODEL: Logistic Regression (M9)\n")
    f.write("===============================\n\n")
    f.write(f"Accuracy: {accuracy:.4f}\n\n")
    f.write("Classification Report:\n")
    f.write(report)

# -------------------------------
# Save confusion matrix plot
# -------------------------------
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(HERE / "confusion_matrix.png")
plt.close()

print("✅ Results generated automatically!")
print("📄 results.txt saved")
print("📊 confusion_matrix.png saved")
