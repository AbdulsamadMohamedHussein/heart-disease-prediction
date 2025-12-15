import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create plots directory
os.makedirs("plots", exist_ok=True)

# Load full dataset (use train OR full exams.csv)
df = pd.read_excel("../Exams CSV/train_data.xlsx")

# ===============================
# Target Distribution
# ===============================
plt.figure()
sns.histplot(df["math score"], kde=True)
plt.title("Distribution of Math Score")
plt.savefig("plots/target_distribution.png")
plt.show()

# ===============================
# Math Score by Gender
# ===============================
plt.figure()
sns.boxplot(x="gender", y="math score", data=df)
plt.title("Math Score by Gender")
plt.savefig("plots/math_by_gender.png")
plt.show()

# ===============================
# Math Score by Race/Ethnicity
# ===============================
plt.figure(figsize=(8,5))
sns.boxplot(x="race/ethnicity", y="math score", data=df)
plt.title("Math Score by Race/Ethnicity")
plt.savefig("plots/math_by_race.png")
plt.show()

# ===============================
# Math Score by Parental Education
# ===============================
plt.figure(figsize=(10,5))
sns.boxplot(x="parental level of education", y="math score", data=df)
plt.xticks(rotation=30)
plt.title("Math Score by Parental Education")
plt.savefig("plots/math_by_parent_edu.png")
plt.show()

# ===============================
# Math Score by Lunch
# ===============================
plt.figure()
sns.boxplot(x="lunch", y="math score", data=df)
plt.title("Math Score by Lunch")
plt.savefig("plots/math_by_lunch.png")
plt.show()

# ===============================
# Correlation Heatmap
# ===============================
plt.figure()
sns.heatmap(df[["math score", "reading score", "writing score"]].corr(),
            annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("plots/correlation_heatmap.png")
plt.show()

print("✅ EDA completed. All plots saved in EDA/plots/")
