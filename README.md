# APS Failure Prediction Using XGBoost and Optuna

## Overview

This project predicts failures in the Air Pressure System (APS) of Scania trucks using sensor data.

The model focuses on minimizing false negatives because failing to detect an actual failure is significantly more costly than raising a false alarm.

The project includes data analysis, feature reduction, model training, hyperparameter tuning, evaluation, and a locally running Streamlit application for making predictions from CSV files.

## Dataset

The project uses the [APS Failure at Scania Trucks dataset](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks) from the UCI Machine Learning Repository.

- Training samples: 60,000
- Test samples: 16,000
- Original features: 170
- Selected features: 102
- Target classes:
  - `0`: Negative — APS failure does not occur.
  - `1`: Positive — APS failure occurs.

The dataset is highly imbalanced, with approximately 59 negative samples for every positive sample.

## Methodology

### 1. Feature Reduction

Spearman rank correlation was used to reduce the original 170 features to 102 features using a correlation threshold of 0.1.

### 2. Model Training

An XGBoost classifier was trained to predict APS failures.

Class imbalance was handled using the `scale_pos_weight` parameter.

### 3. Cost-Sensitive Evaluation

A custom cost function was used:

**Cost = 10 × FP + 500 × FN**

Where:
- FP = False Positives
- FN = False Negatives

A false negative is assigned 50 times the cost of a false positive, reflecting the importance of detecting actual failures.

### 4. Hyperparameter Optimization

Optuna with a Tree-structured Parzen Estimator (TPE) sampler was used for hyperparameter tuning.

- Number of trials: 40
- Cross-validation: 3-fold
- Optimization objective: Minimize classification cost.

Best hyperparameters:

| Hyperparameter | Value |
|---|---:|
| n_estimators | 250 |
| max_depth | 3 |
| learning_rate | 0.05 |
| subsample | 0.6 |
| colsample_bytree | 0.7 |

### 5. Classification Threshold

The model generates class probabilities. A custom classification threshold selected during model development is applied to the positive-class probability to determine the final prediction.

The trained model and threshold are saved together using Joblib to ensure consistent predictions in the application.

## Model Evaluation

The test-set confusion matrix:

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 14,918 (TN) | 707 (FP) |
| Actual Positive | 5 (FN) | 370 (TP) |

Key results:

- Positive-class recall: **98.67%**
- False negatives: **5**
- Total classification cost: **9,570**

The model achieved high recall, successfully identifying most positive failure cases while minimizing costly false negatives.

## Streamlit Application

A Streamlit application was developed to provide a local interface for making predictions using the trained model.

The application supports:

1. Uploading a CSV file containing the 102 required sensor features.
2. Validating the presence of all required columns.
3. Reordering input features to match the model's expected feature order.
4. Generating failure probabilities and predictions.
5. Displaying the prediction results.
6. Downloading a CSV file containing the original data along with two additional columns:
   - `failure_probability`
   - `prediction`

The application runs locally on the user's machine using Streamlit. It is not hosted publicly or deployed to a cloud platform.

## Project Structure

```text
APS-Failure-Prediction/
├── app.py
├── training.ipynb
├── aps_model.pkl
├── requirements.txt
└── README.md
