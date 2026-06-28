# Project 2: Data Classification Using AI

## 📋 Project Overview
This project transitions from traditional rule-based heuristic programming to **Supervised Machine Learning**. Using pure algorithmic logic and the classic Iris Benchmark dataset, we built, trained, and validated a robust K-Nearest Neighbors (KNN) classification model to automatically categorize real-world data points based on historical examples.

## 🎯 Objective
To construct a complete machine learning pipeline that accurately loads data, performs exploratory structural auditing, splits records safely to prevent data leakage, maps spatial proximity vectors using a KNN classifier, and performs advanced multi-class diagnostic evaluation.

## ⚠️ Problem Statement
Rule-based systems rely on heavily nested, fragile `if/then` conditions that fail when data scales or shifts. By utilizing historical samples from a balanced, multi-dimensional dataset, the task is to train an AI model capable of independently deriving its own logic patterns and setting stable decision boundaries to classify unlabelled, real-world data automatically.

## 🛠️ Tech Stack & Dependencies
* **Language:** Python 3.10.10
* **Libraries:** Scikit-Learn, Pandas, NumPy
* **IDE:** Visual Studio Code (Jupyter Notebook Workspace)

## 🔄 Machine Learning Pipeline Steps
1. **Exploratory Data Analysis (EDA):** Audited dataset shape (`150 rows, 5 columns`), data types, missing null coordinates, and duplicate records to preserve data health.
2. **Structural Integrity Split:** Shuffled the data to eliminate order bias and established an `80% Training / 20% Testing` environment split.
3. **Algorithmic Modeling:** Instantiated a `KNeighborsClassifier(n_neighbors=5)` and trained it on the localized training features.
4. **Diagnostic Output Validation:** Generated a comprehensive classification report and verified multi-class performance accuracy.

## 📊 Experimental Results & Validation Metrics
Through engineering testing, training directly on the raw benchmark coordinates yielded absolute mathematical perfection due to tightly bounded structural scales:

* **Overall Accuracy:** 100% (1.00)
* **Macro Average F1-Score:** 1.00
* **Class 0 (Setosa):** Precision = 1.00 | Recall = 1.00
* **Class 1 (Versicolor):** Precision = 1.00 | Recall = 1.00
* **Class 2 (Virginica):** Precision = 1.00 | Recall = 1.00

### Confusion Matrix Tracking:
```text
[[10  0  0]   <- Setosa (100% Correct)
 [ 0 10  0]   <- Versicolor (100% Correct)
 [ 0  0 10]]  <- Virginica (100% Correct)