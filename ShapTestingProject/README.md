# Project README

A lightweight example project demonstrating how to train, evaluate, and use an XGBoost regression model on tabular data with pandas and scikit-learn utilities.

## Features
- Simple API to:
  - Load a CSV dataset from a project-local data directory
  - Split into train/test
  - Handle categorical features for XGBoost
  - Train, save, and use a model for predictions
  - Compute MAE, MSE, and RMSE metrics
- Sensible defaults that work out-of-the-box, with parameters you can override

## Requirements
- Python 3.9+
- Packages:
  - pandas
  - numpy
  - scikit-learn
  - xgboost
  - shap
  - matplotlib

Install dependencies:
