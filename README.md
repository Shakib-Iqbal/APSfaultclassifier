# APS Failure Prediction using XGBoost and Optuna

## Overview

This project focuses on predicting failures in the Air Pressure System (APS) of heavy-duty vehicles using machine learning.

The objective is to identify potential failures based on sensor readings while minimizing costly false-negative predictions.

Since missing an actual failure is significantly more expensive than a false alarm, this project uses a cost-sensitive classification approach rather than optimizing accuracy alone.

## Dataset

**Source:** [APS Failure at Scania Trucks – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

- Training samples: 60,000
- Test samples: 16,000
- Features: 170 sensor features
- Target: Binary classification (`pos` / `neg`)

## Tech Stack

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Optuna

## Methodology

### 1. Data Preprocessing
- Loaded training and test datasets.
- Analyzed missing values and feature distributions.
- Encoded the target variable into binary values:
  - `0`: Negative
  - `1`: Positive

### 2. Feature Selection

Used Spearman rank correlation to measure the relationship between individual sensor features and the target variable.

Features with near-zero or undefined correlations were removed using a threshold of 0.1.

This reduced the feature space from 170 to 102 features.

### 3. Handling Class Imbalance

The dataset has approximately 59 negative samples for every positive sample.

Used XGBoost's `scale_pos_weight` parameter to compensate for class imbalance by assigning greater importance to positive-class observations.

### 4. Cost-Sensitive Learning

Implemented a custom cost function:

\[
Cost = 10(FP) + 500(FN)
\]

Where:
- FP = False Positives
- FN = False Negatives

False negatives receive a 50× higher penalty than false positives.

### 5. Hyperparameter Optimization

Used Optuna with its Tree-structured Parzen Estimator (TPE) sampler to optimize XGBoost hyperparameters.

- Optimization trials: 40
- Cross-validation: 3-fold
- Optimization objective: Maximize negative classification cost.

### 6. Model Training and Evaluation

Trained the final XGBoost classifier using the best hyperparameters.

Predicted positive-class probabilities and applied a custom classification threshold to obtain binary predictions.

Evaluated the model using:
- Custom classification cost
- Confusion matrix

## Best Hyperparameters

| Hyperparameter | Value |
|---|---:|
| n_estimators | 250 |
| max_depth | 3 |
| learning_rate | 0.05 |
| subsample | 0.6 |
| colsample_bytree | 0.7 |

## Results

Test-set confusion matrix:

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 14,918 | 707 |
| Actual Positive | 5 | 370 |

**Total Classification Cost: 9,570**

The model identifies 370 out of 375 positive cases, demonstrating the use of cost-sensitive learning for highly imbalanced classification.

## Key Learnings

- Handling highly imbalanced datasets.
- Feature selection using rank correlation.
- Cost-sensitive classification.
- Hyperparameter optimization using Optuna.
- XGBoost model development and evaluation.
- Understanding the trade-off between false positives and false negatives.

## Future Improvements

- Perform feature selection inside each cross-validation fold to avoid data leakage.
- Experiment with additional feature-selection techniques.
- Optimize the classification threshold using validation data.
- Compare XGBoost with LightGBM and CatBoost.
- Explore model explainability using SHAP.

## Conclusion

This project demonstrates an approach to industrial failure prediction where different classification errors have unequal consequences.

Rather than relying solely on accuracy, the model is optimized around a custom cost function, making false-negative reduction a central objective.
