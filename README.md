<div align="center">
  <img src="assets/banner.png" alt="Heart Disease Prediction — eleven classifiers compared on 303 patient records" width="100%" />
</div>

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.9%2B-ff5e6c?style=flat-square&logo=python&logoColor=0b1220)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-f2b33d?style=flat-square&logo=scikitlearn&logoColor=0b1220)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189fdd?style=flat-square)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-7ac143?style=flat-square)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-ffcc00?style=flat-square)](https://catboost.ai/)
[![PRs](https://img.shields.io/badge/PRs-welcome-ff5e6c?style=flat-square)](https://github.com/AbdulsamadMohamedHussein/heart-disease-prediction/pulls)

</div>

---

## Overview

This repository compares **eleven classification algorithms** on a clinical dataset for predicting
the presence of heart disease from routine patient measurements.

Every model is trained and evaluated with its **own scripts and its own saved artefacts**, so the results
can be reproduced one model at a time:

| Aspect | Details |
|---|---|
| **Task** | Binary classification — `target` 0 = no disease, 1 = disease |
| **Dataset** | UCI Cleveland heart disease data (303 patients, 13 clinical features) |
| **Split** | 242 train / 61 test (80 / 20), no missing values |
| **Models** | Decision Tree, Random Forest, KNN, SVM, Gradient Boosting, XGBoost, AdaBoost, Extra Trees, Logistic Regression, LightGBM, CatBoost |
| **Best result** | **AdaBoost — 85.25%** accuracy, 0.85 macro F1 |
| **Per model output** | Trained `.pkl`, `results.txt`, `confusion_matrix.png` |

---

## Results

<div align="center">
  <img src="assets/results.png" alt="Accuracy of all eleven models" width="100%" />
</div>

| # | Model | Accuracy | Precision (0 / 1) | Recall (0 / 1) | Macro F1 |
|---|---|---|---|---|---|
| M7 | **AdaBoost** | **85.25%** | 0.95 / 0.80 | 0.71 / 0.97 | **0.85** |
| M8 | Extra Trees | 83.61% | 0.91 / 0.79 | 0.71 / 0.94 | 0.83 |
| M2 | Random Forest | 81.97% | 0.95 / 0.76 | 0.64 / 0.97 | 0.81 |
| M10 | LightGBM | 81.97% | 0.87 / 0.79 | 0.71 / 0.91 | 0.81 |
| M4 | SVM (RBF) | 81.97% | 0.90 / 0.78 | 0.68 / 0.94 | 0.81 |
| M5 | Gradient Boosting | 81.97% | 0.87 / 0.79 | 0.71 / 0.91 | 0.81 |
| M3 | KNN (k = 5) | 80.33% | 0.86 / 0.77 | 0.68 / 0.91 | 0.80 |
| M9 | Logistic Regression | 80.33% | 0.86 / 0.77 | 0.68 / 0.91 | 0.80 |
| M11 | CatBoost | 78.69% | 0.86 / 0.75 | 0.64 / 0.91 | 0.78 |
| M6 | XGBoost | 77.05% | 0.85 / 0.73 | 0.61 / 0.91 | 0.76 |
| M1 | Decision Tree | 70.49% | 0.71 / 0.70 | 0.61 / 0.79 | 0.70 |

All values are taken from each model's committed `results.txt` (61 test patients: 28 healthy, 33 with disease).

**What stands out**

- **Boosting helps, but only with shallow learners.** AdaBoost with depth-1 stumps reaches 85.25%,
  the best score, while deeper boosted models (XGBoost, CatBoost) sit lower — with only 303 rows they
  overfit quickly.
- **Recall matters more than accuracy here.** Every model detects disease well (0.91–0.97 recall),
  but misses 3–11 of the 28 healthy patients. For screening, that trade-off is the number to watch,
  not the headline accuracy.
- **A single decision tree is the floor** at 70.49%; averaging many trees (Random Forest, Extra Trees)
  buys 10–13 points for free.

---

## Dataset

The dataset is the well-known **Cleveland** subset used in the UCI Heart Disease repository, distributed
as `heart.csv` on Kaggle. This repo keeps a fixed split as Excel files at the root:

```text
heart_train.xlsx    # 242 rows
heart_test.xlsx     #  61 rows
```

| Feature | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (0–3) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting ECG result (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | Thalassemia / defect type (0–3) |
| `target` | **Label** — 1 = disease present, 0 = absent |

---

## Exploratory data analysis

Run `python eda.py` to regenerate every figure in [`Plots/`](Plots):

<div align="center">

| Correlation heatmap | Target balance |
|---|---|
| <img src="Plots/correlation_heatmap.png" alt="Correlation heatmap" width="420" /> | <img src="Plots/target_distribution.png" alt="Target distribution" width="360" /> |

| Maximum heart rate vs target | Chest pain type vs target |
|---|---|
| <img src="Plots/thalach_vs_target.png" alt="Heart rate vs target" width="360" /> | <img src="Plots/cp_vs_target.png" alt="Chest pain type vs target" width="360" /> |

</div>

The EDA covers age, cholesterol and heart-rate distributions, sex / chest-pain breakdowns, outliers in
`chol` and `oldpeak`, per-feature comparisons against the target, and a full correlation heatmap.
`cp`, `thalach`, `oldpeak`, `exang` and `slope` show the strongest relationship with the target.

---

## Models

Every model lives in its own folder under [`models/`](models), named `M<n>_<Model>`, and always holds a
`<Model>_train.py` / `<Model>_test.py` pair.

| ID | Folder | Estimator configuration | Scaling |
|---|---|---|---|
| M1 | `M1_Decision_Tree` | `DecisionTreeClassifier(random_state=42)` | — |
| M2 | `M2_Random_Forest` | `n_estimators=200, max_depth=10` | — |
| M3 | `M3_KNN` | `KNeighborsClassifier(n_neighbors=5)` | StandardScaler |
| M4 | `M4_SVM` | `SVC(kernel="rbf", C=1)` | StandardScaler |
| M5 | `M5_Gradient_Boosting` | `n_estimators=200, learning_rate=0.05, max_depth=3` | — |
| M6 | `M6_XGBoost` | `n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8` | — |
| M7 | `M7_AdaBoost` | `n_estimators=300, learning_rate=0.05`, depth-1 stumps | — |
| M8 | `M8_Extra_Trees` | `n_estimators=500, max_depth=None` | — |
| M9 | `M9_Logistic_Regression` | `LogisticRegression(C=1.0)` | StandardScaler |
| M10 | `M10_LightGBM` | `n_estimators=500, learning_rate=0.05, subsample=0.8` | — |
| M11 | `M11_CatBoost` | `iterations=500, learning_rate=0.05, depth=6` | — |

Scalers are fitted on the training split only and saved next to the model (`*_scaler.pkl`), so the test
scripts transform unseen data correctly.

<div align="center">
  <img src="models/M7_AdaBoost/confusion_matrix.png" alt="AdaBoost confusion matrix" width="360" />
  <br />
  <sub>AdaBoost — the best model: 32 of 33 disease cases found, 8 false alarms out of 28 healthy patients.</sub>
</div>

---

## Repository structure

```text
heart-disease-prediction/
├── assets/                      # README banner, comparison chart, footer
├── models/
│   ├── M1_Decision_Tree/
│   │   ├── Decision_Tree_train.py
│   │   ├── Decision_Tree_test.py
│   │   ├── Decision_Tree_model.pkl
│   │   ├── confusion_matrix.png
│   │   └── results.txt
│   └── ... (M2 – M11, same layout)
├── Plots/                       # 13 EDA figures
├── eda.py                       # regenerates Plots/
├── heart_train.xlsx             # 242 rows
├── heart_test.xlsx              # 61 rows
├── requirements.txt
├── LICENSE                      # MIT
└── README.md
```

Every script resolves the dataset from the repository root and writes its outputs into its own folder,
so it can be run from any working directory.

---

## Getting started

```bash
git clone https://github.com/AbdulsamadMohamedHussein/heart-disease-prediction.git
cd heart-disease-prediction

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Regenerate the EDA figures

```bash
python eda.py
```

### Train and evaluate a model

```bash
# AdaBoost — the best model
python models/M7_AdaBoost/AdaBoost_train.py
python models/M7_AdaBoost/AdaBoost_test.py

# A scaled model
python models/M3_KNN/KNN_train.py
python models/M3_KNN/KNN_test.py
```

Each `_test.py` overwrites `results.txt` and `confusion_matrix.png` in its own folder. Folder and file
names contain no spaces, so no quoting is needed on Windows.

### Reproduce every model

```bash
for d in models/*/; do
  for s in "$d"*train*.py; do python "$s"; done
  for s in "$d"*test*.py;  do python "$s"; done
done
```

---

## Limitations

- **Small data.** 303 rows and a 61-patient test set: a single misclassification moves accuracy by ~1.6
  points, so differences under ~5 points between models are not meaningful.
- **One fixed split, no cross-validation.** The Excel split is frozen; k-fold CV would give tighter
  estimates and should be the next step.
- **No feature engineering or tuning.** Hyperparameters were chosen by hand, not searched, and raw
  categorical codes (`cp`, `thal`, `slope`) are fed to the models as-is.
- **No probability calibration or risk threshold.** The task is treated as a hard 0/1 prediction;
  a clinical tool would need calibrated probabilities and a tuned operating point.
- **Artefacts are committed.** The `.pkl` files and plots are kept in the repo for convenience rather
  than regenerated in CI.
- **Not a medical device.** This is coursework on a public dataset — it must not be used for real
  diagnosis.

---

## License

Released under the [MIT License](LICENSE) — free to use, modify and share with attribution.

The dataset is redistributed from the public UCI / Kaggle release and keeps its original terms.

---

## Acknowledgements

- **Data:** UCI Machine Learning Repository — *Heart Disease* (Cleveland), via the Kaggle
  `heart.csv` distribution.
- **Libraries:** scikit-learn, XGBoost, LightGBM, CatBoost, pandas, Matplotlib, Seaborn, joblib.

<div align="center">
  <img src="assets/footer.png" alt="Author: Abdulsamad Mohamed Hussein" width="100%" />
</div>
