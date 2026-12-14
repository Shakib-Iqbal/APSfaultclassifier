# ⚙️ APS Failure Prediction using XGBoost and Optuna

An end-to-end Machine Learning project for predicting Air Pressure
System (APS) failures in heavy-duty vehicles using sensor data. The
project focuses on cost-sensitive classification, hyperparameter
optimization, and batch prediction through an interactive Streamlit
application.

------------------------------------------------------------------------

## 📌 Overview

The objective is to identify potential APS failures based on vehicle
sensor readings while minimizing costly false-negative predictions.

Since missing an actual failure is significantly more expensive than
generating a false alarm, this project adopts a cost-sensitive
classification approach rather than optimizing accuracy alone.

The project covers the complete ML workflow, from data preprocessing and
feature selection to model optimization, evaluation, and deployment.

## 📊 Dataset

**Source:** [APS Failure at Scania Trucks -- UCI Machine Learning
Repository](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks)

  Property            Description
  ------------------- ---------------------------------------
  Training samples    60,000
  Test samples        16,000
  Original features   170
  Selected features   102
  Target              Binary classification (`pos` / `neg`)

## 🛠️ Tech Stack

-   **Python** -- Core programming language
-   **NumPy & Pandas** -- Data manipulation and numerical computation
-   **Matplotlib & Seaborn** -- Exploratory data analysis and
    visualization
-   **Scikit-learn** -- Preprocessing, evaluation, and machine learning
    utilities
-   **XGBoost** -- Gradient boosting classifier
-   **Optuna** -- Hyperparameter optimization using TPE
-   **Joblib** -- Model serialization and persistence
-   **Streamlit** -- Interactive model deployment

## 🔬 Methodology

### 1. Data Preprocessing

-   Loaded training and test datasets.
-   Analyzed missing values and feature distributions.
-   Encoded the target variable into binary values:
    -   `0`: Negative
    -   `1`: Positive

### 2. Feature Selection

Used Spearman rank correlation to measure the relationship between
individual sensor features and the target variable.

Features with near-zero or undefined correlations were removed using a
threshold of 0.1.

This reduced the feature space from 170 to 102 features.

### 3. Handling Class Imbalance

The dataset contains approximately 59 negative samples for every
positive sample.

To address this imbalance, XGBoost's `scale_pos_weight` parameter was
used to assign greater importance to positive-class observations.

### 4. Cost-Sensitive Learning

Implemented a custom classification cost function:

\[ Cost = 10(FP) + 500(FN) \]

Where:

-   FP = False Positives
-   FN = False Negatives

False negatives receive a 50× higher penalty than false positives,
reflecting the higher cost associated with missing an actual failure.

### 5. Hyperparameter Optimization

Used Optuna with its Tree-structured Parzen Estimator (TPE) sampler to
optimize XGBoost hyperparameters.

  Configuration                                     Value
  ------------------------ ------------------------------
  Optimization trials                                  40
  Cross-validation folds                                3
  Optimization objective     Minimize classification cost

### 6. Model Training and Evaluation

-   Trained the final XGBoost classifier using the optimized
    hyperparameters.
-   Generated positive-class probabilities using `predict_proba()`.
-   Applied a custom classification threshold to convert probabilities
    into binary predictions.
-   Evaluated performance using a custom classification cost and
    confusion matrix.

## ⚙️ Best Hyperparameters

  Hyperparameter         Value
  -------------------- -------
  `n_estimators`           250
  `max_depth`                3
  `learning_rate`         0.05
  `subsample`              0.6
  `colsample_bytree`       0.7

## 📈 Results

### Test-set Confusion Matrix

                          Predicted Negative   Predicted Positive
  --------------------- -------------------- --------------------
  **Actual Negative**                 14,918                  707
  **Actual Positive**                      5                  370

**Total Classification Cost: 9,570**

The model identifies 370 out of 375 positive cases, achieving
approximately 98.67% recall for the positive class.

## 🚀 Streamlit Deployment

The trained model is deployed through an interactive Streamlit
application that supports batch predictions using CSV uploads.

### Application Features

-   Upload CSV files containing the 102 selected sensor attributes.
-   Automatically validate the required feature columns.
-   Generate predictions for multiple records in a single upload.
-   Calculate positive-class failure probabilities.
-   Apply the saved classification threshold.
-   Append prediction results to the original dataset.
-   Download the resulting CSV file.

### Prediction Output

The application appends two columns to the uploaded dataset:

  Column                  Description
  ----------------------- --------------------------------------
  `failure_probability`   Estimated probability of APS failure
  `prediction`            Final binary classification

Prediction labels:

-   `0`: No APS failure predicted.
-   `1`: APS failure predicted.

### Model Persistence

The trained model and its corresponding classification threshold are
saved together using Joblib.

``` python
joblib.dump({
    "model": model,
    "threshold": THRESHOLD
}, "aps_model.pkl")
```

The Streamlit application loads this artifact to perform predictions
without requiring model retraining.

## 📂 Project Structure

``` text
APS-Failure-Prediction/
│
├── app.py
├── training.ipynb
├── aps_model.pkl
├── requirements.txt
└── README.md
```

## 💻 Installation and Usage

### 1. Clone the repository

``` bash
git clone YOUR_REPOSITORY_URL
cd APS-Failure-Prediction
```

### 2. Install dependencies

``` bash
pip install -r requirements.txt
```

### 3. Run the Streamlit application

``` bash
streamlit run app.py
```

### 4. Generate predictions

1.  Open the Streamlit application in your browser.
2.  Upload a CSV file containing the required sensor attributes.
3.  Click **Generate Predictions**.
4.  Review the prediction summary and individual results.
5.  Download the resultant CSV file.

## 📚 Key Learnings

-   Handling highly imbalanced datasets.
-   Feature selection using Spearman rank correlation.
-   Cost-sensitive classification and custom loss evaluation.
-   Hyperparameter optimization using Optuna.
-   XGBoost model development and evaluation.
-   Probability-based classification and threshold optimization.
-   Model serialization using Joblib.
-   Deploying machine learning models using Streamlit.
-   Building batch inference pipelines for unseen sensor data.

## 🔮 Future Improvements

-   Perform feature selection inside each cross-validation fold to avoid
    data leakage.
-   Experiment with additional feature-selection techniques.
-   Optimize the classification threshold using validation data.
-   Compare XGBoost with LightGBM and CatBoost.
-   Explore model explainability using SHAP.
-   Improve probability calibration.
-   Add more comprehensive model monitoring and validation.

## 🏁 Conclusion

This project demonstrates an end-to-end approach to industrial failure
prediction, where different classification errors have unequal
consequences.

Rather than relying solely on accuracy, the model is optimized around a
custom cost function, making false-negative reduction a central
objective.

The Streamlit deployment interface extends the project beyond model
development, providing a practical way to perform batch predictions on
unseen sensor data.

------------------------------------------------------------------------

**Built with Python, XGBoost, Optuna and Streamlit.**
