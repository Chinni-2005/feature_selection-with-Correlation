# 🔗 Feature Selection Using Correlation (Filter Method)

This repository demonstrates **correlation-based feature selection**, a filter method used to remove redundant or highly correlated features from datasets. Reducing multicollinearity helps improve model performance, interpretability, and reduces computational overhead.

---

## 📌 Overview

High correlation between features can negatively affect machine learning models, especially linear models. Correlation-based feature selection helps by:

* Detecting highly correlated features
* Removing one of the features in each highly correlated pair
* Simplifying the dataset while preserving predictive power

This method works well for **numeric datasets** and can be applied to both small and large-scale datasets.

---

## 🛠 Features

* Implemented **Pearson correlation** to measure linear relationships between features
* Custom function `correlation(dataset, threshold)` to automatically detect and remove correlated features above a specified threshold
* Works on **small datasets** like Boston Housing and **big datasets** like Santander Customer Satisfaction
* Optional heatmap visualization for correlation analysis using `seaborn`

---

## 🚀 How It Works

### 1. Load Dataset

```python
import pandas as pd

df = pd.read_csv("Boston.csv")  # or any dataset
X = df.drop("medv", axis=1)
y = df["medv"]
```

---

### 2. Split into Train and Test

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0
)
```

---

### 3. Visualize Correlation (Optional)

```python
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,10))
sns.heatmap(X_train.corr(), annot=True, cmap=plt.cm.CMRmap_r)
plt.show()
```

---

### 4. Remove Highly Correlated Features

```python
def correlation(dataset, threshold):
    col_corr = set()
    corr_matrix = dataset.corr()
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                colname = corr_matrix.columns[i]
                col_corr.add(colname)
    return col_corr

corr_features = correlation(X_train, 0.7)  # threshold=0.7
X_train.drop(corr_features, axis=1, inplace=True)
X_test.drop(corr_features, axis=1, inplace=True)
```

---

### 5. Works with Big Datasets

Example using **Santander Customer Satisfaction dataset**:

```python
df = pd.read_csv("santander.csv", nrows=10000)
X = df.drop("TARGET", axis=1)
y = df["TARGET"]

corr_features = correlation(X, 0.9)
X.drop(corr_features, axis=1, inplace=True)
```

> This removed 156 highly correlated features automatically, reducing dimensionality while preserving important information.

---

## 📈 Benefits

* Reduces **multicollinearity**
* Simplifies dataset → **faster training**
* Improves **model interpretability**
* Can handle **both small and large datasets** efficiently

---

## 🧠 Notes

* Choose a **correlation threshold** carefully:

  * High threshold → fewer features removed
  * Low threshold → may remove useful features
* Combine with other **feature selection techniques** (variance threshold, mutual information) for robust pipelines

---

## 📂 Repository Structure

```
feature_selection_with_correlation/
├── Boston.csv
├── santander.csv
├── correlation_feature_selection.ipynb
└── README.md
```

---

## 🔗 References

* [scikit-learn Feature Selection](https://scikit-learn.org/stable/modules/feature_selection.html)
* [Correlation Heatmap Documentation](https://seaborn.pydata.org/generated/seaborn.heatmap.html)
* [Santander Customer Satisfaction Dataset](https://www.kaggle.com/c/santander-customer-satisfaction/data)

---
