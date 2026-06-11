# Holiday Package Purchase Prediction
### Trips & Travel.Com — Wellness Tourism Marketing Intelligence

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Dataset](#dataset)
4. [Project Structure](#project-structure)
5. [Methodology](#methodology)
6. [Models & Results](#models--results)
7. [Hyperparameter Tuning](#hyperparameter-tuning)
8. [Tuned Model Results](#tuned-model-results)
9. [Conclusions](#conclusions)
10. [Recommendations](#recommendations)
11. [Installation & Usage](#installation--usage)
12. [Dependencies](#dependencies)

---

## Project Overview

This project builds a binary classification system to predict whether a customer will purchase a new **Wellness Tourism Package** offered by Trips & Travel.Com. By targeting the right customers using data-driven predictions, the company aims to reduce marketing spend and improve campaign conversion rates.

---

## Business Problem

Trips & Travel.Com currently offers five holiday packages: Basic, Standard, Deluxe, Super Deluxe, and King. Historical data shows that only **18% of customers purchased a package** in the previous year — and marketing costs were high because customers were contacted randomly without any targeting logic.

The company is launching a new **Wellness Tourism Package** and wants to use machine learning to identify customers most likely to purchase it, making the marketing spend significantly more efficient.

---

## Dataset

**Source:** [Kaggle — Holiday Package Purchase Prediction](https://www.kaggle.com/datasets/susant4learning/holiday-package-purchase-prediction)

**File:** `Travel.csv`

**Target Variable:** `ProdTaken` (1 = purchased, 0 = not purchased)

**Class Distribution:**
- Class 0 (not purchased): ~82% — 3,181 train / 787 test
- Class 1 (purchased): ~18% — 729 train / 191 test

This is an **imbalanced classification problem** with a ~4:1 majority/minority ratio.

### Key Features

| Feature | Type | Description |
|---|---|---|
| Age | Continuous | Customer age |
| TypeofContact | Categorical | How the customer was contacted |
| DurationOfPitch | Continuous | Duration of sales pitch (minutes) |
| NumberOfFollowups | Discrete | Number of follow-up calls |
| PreferredPropertyStar | Discrete | Hotel star rating preference |
| NumberOfTrips | Discrete | Trips taken in the past year |
| MonthlyIncome | Continuous | Customer monthly income |
| MaritalStatus | Categorical | Unmarried / Married / Divorced |
| Gender | Categorical | Male / Female |
| TotalVisiting | Engineered | NumberOfPersonVisiting + NumberOfChildrenVisiting |

---

## Project Structure

```
├── Travel.csv                  # Raw dataset
├── Random_forest.ipynb         # Main analysis notebook
└── README.md                   # This file
```

---

## Methodology

### 1. Data Cleaning

- Fixed inconsistent gender label: `'Fe Male'` → `'Female'`
- Standardized marital status: `'Single'` → `'Unmarried'`
- Dropped `CustomerID` (non-informative identifier)

**Missing Value Imputation Strategy:**

| Feature | Strategy | Rationale |
|---|---|---|
| Age | Median | Skew-resistant for age distributions |
| TypeofContact | Mode | Categorical — most frequent class |
| DurationOfPitch | Median | Skew-resistant |
| NumberOfFollowups | Mode | Discrete, low cardinality |
| PreferredPropertyStar | Mode | Discrete, ordinal |
| NumberOfTrips | Median | Skew-resistant |
| NumberOfChildrenVisiting | Mode | Discrete, low cardinality |
| MonthlyIncome | Median | Skew-resistant for income |

### 2. Feature Engineering

Created a composite feature to reduce multicollinearity:

```python
df['TotalVisiting'] = df['NumberOfPersonVisiting'] + df['NumberOfChildrenVisiting']
df.drop(['NumberOfPersonVisiting', 'NumberOfChildrenVisiting'], inplace=True, axis=1)
```

### 3. Preprocessing Pipeline

A `ColumnTransformer` was used to apply different transformations per feature type:

```python
ColumnTransformer([
    ('ohe', OneHotEncoder(drop='first'), cat_features),   # Categorical features
    ('scaler', StandardScaler(),          num_features)    # Numeric features
])
```

The preprocessor was fit on training data only and applied (transform only) to the test set — preventing data leakage.

### 4. Train/Test Split

```python
train_test_split(x, y, test_size=0.2, random_state=42)
# Training: 3,910 samples | Test: 978 samples
```

---

## Models & Results

Five baseline classifiers were trained with default hyperparameters:

### Test Set Performance Summary

| Model | Accuracy | Precision (cl.1) | Recall (cl.1) | F1 (cl.1) | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 92.9% | 96.9% | 66.0% | 78.5% | 82.7% |
| Decision Tree | 91.2% | 77.5% | 77.5% | 77.5% | 86.0% |
| KNN | 88.8% | 81.9% | 54.5% | 65.4% | 75.8% |
| SVM | 86.5% | 84.7% | 37.7% | 52.2% | 68.0% |
| Logistic Regression | 83.6% | 69.1% | 29.3% | 41.2% | 63.1% |

### Model-by-Model Analysis

**Random Forest** — Best accuracy (92.9%), extremely high precision (96.9%) meaning almost every predicted positive is correct. However, recall of 66.0% means it misses 65 out of 191 actual buyers. Both train and test accuracy are 100%/92.9%, confirming severe overfitting — the model has memorised the training set.

**Decision Tree** — Despite slightly lower accuracy (91.2%), DT achieves the highest ROC-AUC (86.0%) and the most balanced precision/recall on class 1 (both 77.5%). Like RF, it perfectly overfits training data. The higher ROC-AUC suggests the probability rankings are better calibrated than RF.

**KNN** — Moderate accuracy (88.8%), precision of 81.9% but recall drops to 54.5%. Train accuracy 94.7% vs test 88.8% indicates moderate overfitting. Computationally expensive at inference time; sensitive to feature scaling.

**SVM** — High precision (84.7%) but recall collapses to 37.7% — only catches 72 of 191 actual buyers. Classic symptom of a model biased toward the majority class. Would benefit significantly from `class_weight='balanced'`.

**Logistic Regression** — Weakest overall: 83.6% accuracy, 29.3% recall on class 1, ROC-AUC of 63.1% (barely above random). Train and test scores are nearly identical (84.6% vs 83.6%), indicating genuine underfitting rather than overfitting — the linear decision boundary is likely too simple for this dataset.

---

## Hyperparameter Tuning

`RandomizedSearchCV` was used on Random Forest with the following search space:

```python
rf_param = {
    'n_estimators':      [100, 200, 300, 400, 500],
    'max_depth':         [5, 8, 15, None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4, 8, 15, 20],
    'max_features':      [5, 7, 8, 'auto', 'sqrt', 'log2']
}

RandomizedSearchCV(n_iter=100, cv=5, random_state=42, n_jobs=-1)
```

**Best parameters found:**
```
n_estimators=400, min_samples_split=2, min_samples_leaf=1,
max_features=7, max_depth=None
```

Note: `max_depth=None` was selected by the search, meaning the trees remain fully unconstrained. This preserves the overfitting issue from the baseline run.

---

## Tuned Model Results

After applying the best RF parameters and applying the same `max_features=7` to Decision Tree:

| Model | Accuracy | Recall (cl.1) | F1 (cl.1) | ROC-AUC | False Negatives |
|---|---|---|---|---|---|
| RF (baseline) | 92.9% | 66.0% | 78.5% | 82.7% | 65 |
| RF (tuned) | 93.1% | 67.5% | 79.4% | 83.5% | 62 |
| DT (baseline) | 91.2% | 77.5% | 77.5% | 86.0% | 43 |
| DT (tuned) | 88.8% | 64.4% | 69.1% | 79.5% | 68 |

**RF (tuned)** improved marginally — false negatives reduced by 3, F1 up by ~1 point. Gains are within noise for a single train/test split.

**DT (tuned)** regressed noticeably — restricting `max_features=7` at each split hurts a single tree significantly. Unlike RF, a single tree cannot compensate with ensemble averaging, so it loses more information than it gains. False negatives increased from 43 to 68.

---

## Conclusions

1. **RF (tuned) is the best model** in this experiment with 93.1% accuracy and 79.4% F1 on class 1. It is the recommended baseline for production consideration.

2. **All tree models still overfit** — 100% train accuracy on both RF and DT means `max_depth=None` with `min_samples_leaf=1` allows fully grown trees. Hyperparameter tuning did not address this because the search selected unconstrained values.

3. **Minority class recall is the biggest unresolved problem.** Even the best model misses 62 out of 191 buyers (33%). In a marketing context, every missed buyer is lost revenue.

4. **The class imbalance (~4:1) is driving recall problems** across all five models. None of the baseline or tuned runs applied any imbalance correction strategy.

5. **Decision Tree performed best on ROC-AUC (86.0%)** in the baseline run, suggesting its probability outputs are better ranked — useful if the task is to rank customers by likelihood to buy rather than make hard binary predictions.

6. **Logistic Regression genuinely underfits** — it's not a data leakage or overfitting problem, the decision boundary is simply too linear.

---

## Recommendations

**Immediate next steps to improve performance:**

1. **Constrain tree depth** — set `max_depth` between 8–15 and increase `min_samples_leaf` to 5–20. This will reduce the 100% train accuracy overfitting and likely improve generalisation.

2. **Address class imbalance** — add `class_weight='balanced'` to RF and DT. This is a single parameter change that can meaningfully improve class-1 recall. Alternatively, apply SMOTE oversampling on the training set before fitting.

3. **Tune the classification threshold** — instead of the default 0.5 cutoff, use `predict_proba` and lower the threshold (e.g., 0.35) to trade some precision for higher recall, which is more valuable in a marketing targeting context.

4. **Use cross-validation scores as the primary metric** — a single train/test split makes it impossible to distinguish real improvement from random variation. The marginal RF improvement between V1 and V2 (0.2% accuracy) could easily be noise.

5. **Evaluate using F1 on class 1 or ROC-AUC** as the primary metric — overall accuracy is misleading with 82/18 class imbalance and will always appear high even for poor models.

---

## Installation & Usage

### Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Running the Notebook

```bash
# Clone or download the project
# Place Travel.csv in the same directory as the notebook
jupyter notebook Random_forest.ipynb
```

### Quick Model Training

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# After preprocessing
model = RandomForestClassifier(
    n_estimators=400,
    max_features=7,
    min_samples_split=2,
    min_samples_leaf=1,
    max_depth=None,
    class_weight='balanced',   # Recommended addition
    random_state=42
)
model.fit(x_train, y_train)
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| numpy | >= 1.21 | Numerical computations |
| pandas | >= 1.3 | Data manipulation |
| matplotlib | >= 3.4 | Visualisation |
| seaborn | >= 0.11 | Statistical visualisation |
| scikit-learn | >= 1.0 | ML models, preprocessing, metrics |
| statistics | stdlib | Descriptive statistics |

---

*Dataset: Kaggle — Holiday Package Purchase Prediction by Susant Kumar*  
*Notebook: Random_forest.ipynb*
