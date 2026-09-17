# HCLTECH Stock Prediction

This repository contains a machine learning implementation that predicts the next day's closing price for `HCLTECH.NS` using historical stock data.

## Overview
The `implementation.py` script:
1. Downloads historical stock data using `yfinance`.
2. Generates technical indicators (Moving Averages, Volatility, price ranges).
3. Trains an **XGBoost** and a **LightGBM** regression model.
4. Evaluates and compares the models using RMSE, MAE, and R-squared metrics.
5. Visualizes actual vs. predicted prices alongside feature importance.

## Setup
Install the dependencies using `pip`:
```bash
pip install -r requirements.txt
```

## Usage
Run the script to fetch data, train the models, and view the plots:
```bash
python implementation.py
```
