# Customer Churn Prediction

## Overview

This project demonstrates an end-to-end machine learning workflow for predicting customer churn using structured customer data.

The repository is designed as a clear, internship-ready ML portfolio project. It covers synthetic dataset generation, preprocessing, feature engineering, model training, model evaluation, and single-customer prediction.

## Problem Statement

Customer churn prediction helps estimate whether a customer is likely to stop using a service. In this project, the goal is to train classification models that predict churn from customer profile, contract, payment, support, and usage features.

## Dataset

The dataset is synthetic and generated for educational purposes. It is not real customer data and was not built for or used by any real company.

The generated dataset contains 1,500 customer records with features such as tenure, monthly charges, contract type, support tickets, late payments, usage score, and churn status.

## Repository Structure

```text
customer-churn-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── customer_churn.csv
├── notebooks/
│   └── churn_prediction.ipynb
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
│   └── .gitkeep
└── results/
    ├── .gitkeep
    ├── metrics.json
    └── confusion_matrix.png
```

## Tech Stack

- Python
- NumPy
- pandas
- scikit-learn
- matplotlib
- joblib
- Jupyter

## ML Workflow

1. Generate a reproducible synthetic churn dataset.
2. Split features and target labels.
3. Drop the customer identifier from model features.
4. Scale numerical features with `StandardScaler`.
5. Encode categorical features with `OneHotEncoder`.
6. Train Logistic Regression and Random Forest classifiers.
7. Compare models using F1-score.
8. Save the best model and evaluate it on the test set.

## Models Used

- Logistic Regression
- Random Forest Classifier

## Results

The final evaluation metrics are saved in `results/metrics.json`.

| Metric | Value |
| --- | ---: |
| Accuracy | 0.7867 |
| Precision | 0.5185 |
| Recall | 0.2154 |
| F1-score | 0.3043 |
| ROC-AUC | 0.7828 |

## How to Run

```bash
git clone https://github.com/sAjAd-2006/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
python src/evaluate.py
python src/predict.py
```

## Future Improvements

- Add cross-validation and hyperparameter tuning.
- Compare additional classification models.
- Add feature importance analysis.
- Track experiments with a lightweight experiment log.
- Package the prediction workflow as a small API or dashboard.

## Author

Sajjad Teymoori  
Computer Engineering Undergraduate  
K. N. Toosi University of Technology  
GitHub: https://github.com/sAjAd-2006
