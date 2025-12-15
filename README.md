# 🎓 Student Performance Prediction using Machine Learning

## 📌 Project Overview
This project aims to predict **students’ mathematics scores** based on demographic, socioeconomic, and academic features using multiple machine learning models.  
The objective is to **analyze factors affecting student performance** and compare the effectiveness of **simple vs advanced regression models**.

A total of **7 regression models** were implemented and evaluated using standard performance metrics.

---

## 📂 Dataset Description
The dataset contains information about **1000 high school students** and includes the following features:

### 🔹 Categorical Features
- `gender`
- `race/ethnicity`
- `parental level of education`
- `lunch`
- `test preparation course`

### 🔹 Numerical Features
- `reading score`
- `writing score`

### 🎯 Target Variable
- `math score`

**Source:**  
http://roycekimmons.com/tools/generated_data/exams

---

## 📊 Exploratory Data Analysis (EDA)

EDA was conducted to understand data distribution, relationships, and patterns before model training.

### Key Insights:
- **Math score follows a near-normal distribution**
- **Reading and writing scores are strongly correlated with math score**
- Students with:
  - **Standard lunch**
  - **Completed test preparation**
  - **Higher parental education**
  tend to score higher in math
- Gender and race/ethnicity show **moderate but noticeable differences**

📌 These observations suggested that **linear relationships dominate the dataset**, guiding model selection.

---

## ⚙️ Data Preprocessing
- Train-test split: **80% training / 20% testing**
- Categorical features encoded using **One-Hot Encoding**
- Numerical features scaled where required
- No missing values were present

---

## 🤖 Models Implemented
Seven regression models were trained and evaluated:

| Model ID | Model Name |
|--------|------------|
| M1 | Linear Regression |
| M2 | Ridge Regression |
| M3 | Lasso Regression |
| M4 | K-Nearest Neighbors (KNN) |
| M5 | Support Vector Regression (SVR) |
| M6 | Random Forest Regression |
| M7 | Gradient Boosting Regression |

---

## 📈 Model Evaluation Metrics
Each model was evaluated using:
- **MAE (Mean Absolute Error)**
- **RMSE (Root Mean Squared Error)**
- **R² Score**

---

## 🏆 Model Performance Comparison

| Model | MAE | RMSE | R² |
|------|-----|------|----|
| Linear Regression | **4.07** | **4.98** | **0.887** |
| Ridge Regression | **4.07** | **4.99** | **0.887** |
| Lasso Regression | 4.09 | 5.04 | 0.885 |
| KNN Regressor | 5.26 | 6.75 | 0.794 |
| SVR | 4.31 | 5.47 | 0.865 |
| Random Forest | 4.59 | 5.68 | 0.854 |
| Gradient Boosting | 4.20 | 5.30 | 0.873 |

---

## 🧠 Key Findings
- **Linear and Ridge Regression performed best**
- Advanced models (Random Forest, Gradient Boosting) did **not outperform linear models**
- Strong linear correlations in the data explain why simpler models generalized better
- Increasing model complexity does **not guarantee better performance**

📌 **Important Insight:**  
> Model selection should be driven by data characteristics, not model complexity.

---

## 📊 Model Diagnostics
For each model:
- **Actual vs Predicted plots** were generated to visualize prediction accuracy
- **Residuals vs Predicted plots** were used to assess bias and variance
- Linear models showed:
  - Tight alignment with the diagonal
  - Random residual distribution
- Tree-based and kernel models showed higher variance

---

## 📁 Project Structure
