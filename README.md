# SentinelGuard

### Credit Card Fraud Detection System using Machine Learning

SentinelGuard is a machine learning-based application designed to identify potentially fraudulent credit card transactions.

## Project Overview
This project uses machine learning algorithms to classify credit card transactions as legitimate or fraudulent.

## Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- Joblib

## Machine Learning Models
- Logistic Regression
- Random Forest Classifier

## Features
- Fraud transaction detection
- Machine learning-based prediction
- Interactive Streamlit dashboard
- Model performance metrics
- Transaction analysis

## Project Files
- `app.py` – Main Streamlit application
- `logistic_regression_model.pkl` – Logistic Regression model
- `random_forest_model.pkl` – Random Forest model
- `scaler.pkl` – Feature scaling file
- `model_metrics.json` – Model evaluation metrics

## Model Performance
The Random Forest model achieved approximately 99.95% accuracy on the project's test data.

## How to Run

Install the required packages:

```bash
pip install streamlit pandas scikit-learn joblib
```

Run the application:

```bash
python -m streamlit run app.py
```

## Project Type
Internship Minor Project

## Conclusion
SentinelGuard demonstrates how machine learning can help identify potentially fraudulent credit card transactions.
