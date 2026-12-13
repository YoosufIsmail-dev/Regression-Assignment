# Regression Assignment - Predicting Insurance Charges

## 📌 Project Overview
This project is part of the Artificial Intelligence One Year Project (Assignment 06). The goal is to predict medical insurance charges for individuals based on several parameters such as age, sex, BMI, number of children, smoker status, and region. 

This is a **supervised regression** problem. Multiple machine learning models were trained, evaluated, and compared using the **R² score** to find the best-performing model.

## 📊 Dataset Information
* **File Name:** `insurance.csv`
* **Total Rows:** 1338
* **Total Columns:** 7
* **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
* **Target Variable:** `charges`
* **Missing Values:** 0
* **Duplicate Rows:** 1 (removed during pre-processing)

## ⚙️ Pre-processing Steps
1. **Handling Duplicates:** The 1 duplicate row was dropped to prevent bias.
2. **Encoding Nominal Data:** 
   * Binary columns (`sex`, `smoker`) were mapped to `0` and `1`.
   * The multi-class column (`region`) was One-Hot Encoded using `pd.get_dummies()` with `drop_first=True` to avoid the dummy variable trap.
3. **Feature Scaling:** `StandardScaler` was applied within a pipeline for distance and margin-based models (KNN, SVR, Ridge, Lasso).
4. **Train-Test Split:** The data was split into 80% training and 20% testing sets using `random_state=42`.

## 🤖 Models Evaluated
We trained and compared 9 different regression models:
1. Multiple Linear Regression
2. Polynomial Regression (Degree 2) + Ridge
3. Ridge Regression
4. Lasso Regression
5. Support Vector Regressor (SVR - rbf kernel)
6. K-Nearest Neighbors (KNN - k=5)
7. Decision Tree Regressor
8. Random Forest Regressor
9. Gradient Boosting Regressor

## 🏆 Results Summary (R² Scores)

| Model | Train R² | Test R² | CV R² (5-fold) |
| :--- | :--- | :--- | :--- |
| **Gradient Boosting** | **0.8916** | **0.9009** | **0.8552** |
| Polynomial Regression (deg 2) + Ridge | 0.8340 | 0.8824 | 0.8356 |
| Random Forest | 0.9752 | 0.8816 | 0.8369 |
| SVR (rbf, C=10000) | 0.8257 | 0.8705 | 0.8279 |
| KNN (k=5) | 0.8504 | 0.8371 | 0.7882 |
| Decision Tree | 1.0000 | 0.8189 | 0.6952 |
| Multiple Linear Regression | 0.7299 | 0.8069 | 0.7467 |
| Lasso | 0.7299 | 0.8069 | 0.7467 |
| Ridge | 0.7299 | 0.8067 | 0.7467 |

*(Note: The Gradient Boosting model was further tuned using GridSearchCV. Best params: `learning_rate=0.03, max_depth=2, n_estimators=200`. The Tuned model achieved a Test R² of **0.8974** and CV R² of **0.8432**).*

## 🎯 Final Model & Justification
**Final Model:** **Gradient Boosting Regressor (Default)**

**Why this model?**
1. **Highest Performance:** It achieved the highest Test R² score of **0.9009** and a strong Cross-Validation R² of **0.8552**, outperforming all other models.
2. **No Overfitting:** The gap between Train R² (0.8916) and Test R² (0.9009) is very small, indicating the model generalizes well to unseen data.
3. **Captures Non-linearity:** Feature importance analysis shows that `smoker`, `bmi`, and `age` are the most critical features. Tree-based models easily capture complex non-linear interactions (e.g., a smoker with high BMI paying significantly higher charges), which linear models fail to do.
4. **Feature Importance:** The model identified `smoker` (0.699) as the dominant factor, followed by `bmi` (0.170) and `age` (0.119).

## 📁 Repository Contents
* `Regression_Assignment.ipynb` - Jupyter Notebook containing all the code and visual outputs.
* `Regression_Assignment_Final.pdf` - The final documented report with problem statement, results, and justifications.
* `insurance.csv` - The dataset used for training and testing.
* `README.md` - Project documentation (this file).

## 👨‍💻 Author
**[YOOSUF MOHAMED ISMAIL]**
*Artificial Intelligence One Year Project - Assignment 06*
