"""Exploratory data analysis for the heart-disease dataset.

Reads the training split from the repository root and writes every figure into
Plots/. Run with:  python eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE
PLOT_DIR = HERE / "Plots"
PLOT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 150

train = pd.read_excel(DATA_DIR / "heart_train.xlsx")
test = pd.read_excel(DATA_DIR / "heart_test.xlsx")

print(f"Train: {train.shape[0]} rows x {train.shape[1]} columns")
print(f"Test : {test.shape[0]} rows x {test.shape[1]} columns")
print(f"Missing values: {train.isna().sum().sum()}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOT_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------- single variables
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(train["age"], kde=True, ax=ax, color="#4c72b0")
ax.set_title("Age distribution")
ax.set_xlabel("Age (years)")
save(fig, "age_distribution.png")

fig, ax = plt.subplots(figsize=(7, 5))
sns.histplot(train["thalach"], kde=True, ax=ax, color="#c44e52")
ax.set_title("Maximum heart rate achieved")
ax.set_xlabel("thalach (bpm)")
save(fig, "thalach_distribution.png")

fig, ax = plt.subplots(figsize=(7, 5))
sns.histplot(train["chol"], kde=True, ax=ax, color="#55a868")
ax.set_title("Serum cholesterol distribution")
ax.set_xlabel("Cholesterol (mg/dl)")
save(fig, "chol_distribution.png")

fig, ax = plt.subplots(figsize=(6, 4.5))
sns.countplot(x="sex", data=train, ax=ax)
ax.set_title("Sex distribution")
ax.set_xlabel("Sex (0 = female, 1 = male)")
save(fig, "sex_distribution.png")

fig, ax = plt.subplots(figsize=(6, 4.5))
sns.countplot(x="cp", data=train, ax=ax)
ax.set_title("Chest pain type distribution")
ax.set_xlabel("cp (0-3)")
save(fig, "cp_distribution.png")

fig, ax = plt.subplots(figsize=(6, 4.5))
sns.countplot(x="target", data=train, ax=ax)
ax.set_title("Target distribution")
ax.set_xlabel("target (0 = no disease, 1 = disease)")
save(fig, "target_distribution.png")

# ------------------------------------------------------- variables vs target
fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(x="sex", hue="target", data=train, ax=ax)
ax.set_title("Sex vs target")
ax.set_xlabel("Sex (0 = female, 1 = male)")
save(fig, "sex_vs_target.png")

fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(x="cp", hue="target", data=train, ax=ax)
ax.set_title("Chest pain type vs target")
ax.set_xlabel("cp (0-3)")
save(fig, "cp_vs_target.png")

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(x="target", y="thalach", data=train, ax=ax)
ax.set_title("Maximum heart rate vs target")
ax.set_ylabel("thalach (bpm)")
save(fig, "thalach_vs_target.png")

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(x="target", y="oldpeak", data=train, ax=ax)
ax.set_title("ST depression (oldpeak) vs target")
ax.set_ylabel("oldpeak")
save(fig, "oldpeak_vs_target.png")

# ---------------------------------------------------------------- outliers
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.boxplot(x=train["chol"], ax=ax, color="#55a868")
ax.set_title("Cholesterol outliers")
ax.set_xlabel("Cholesterol (mg/dl)")
save(fig, "chol_outliers.png")

fig, ax = plt.subplots(figsize=(7, 4.5))
sns.boxplot(x=train["oldpeak"], ax=ax, color="#c44e52")
ax.set_title("oldpeak outliers")
ax.set_xlabel("oldpeak")
save(fig, "oldpeak_outliers.png")

# ------------------------------------------------------------- correlation
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(train.corr(), annot=True, fmt=".2f", cmap="coolwarm",
            square=True, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlation heatmap (training split)")
save(fig, "correlation_heatmap.png")

print("\nEDA completed - all figures written to", PLOT_DIR)
