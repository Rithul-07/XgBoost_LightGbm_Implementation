import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


print("Downloading HCLTECH.NS data...")
data = yf.download("HCLTECH.NS", start="2015-01-01", end="2026-01-01", auto_adjust=False)

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data.reset_index()
print(f"Dataset shape: {data.shape}")

# Preprocessing
data = data[["Date", "Open", "High", "Low", "Close", "Volume"]].dropna().sort_values("Date")

# Feature Engineering
data["Prev_Close"] = data["Close"].shift(1)
data["Prev_Open"] = data["Open"].shift(1)
data["Prev_High"] = data["High"].shift(1)
data["Prev_Low"] = data["Low"].shift(1)
data["Prev_Volume"] = data["Volume"].shift(1)
data["Daily_Return"] = (data["Close"] - data["Open"]) / data["Open"]
data["High_Low_Range"] = data["High"] - data["Low"]
data["Open_Close_Range"] = data["Close"] - data["Open"]
data["SMA_5"] = data["Close"].rolling(window=5).mean()
data["SMA_10"] = data["Close"].rolling(window=10).mean()
data["SMA_20"] = data["Close"].rolling(window=20).mean()
data["Volatility_5"] = data["Daily_Return"].rolling(window=5).std()

# Target: Next day's closing price
data["Target"] = data["Close"].shift(-1)
data = data.dropna().reset_index(drop=True)

features = [
    "Open", "High", "Low", "Close", "Volume",
    "Prev_Close", "Prev_Open", "Prev_High", "Prev_Low", "Prev_Volume",
    "Daily_Return", "High_Low_Range", "Open_Close_Range",
    "SMA_5", "SMA_10", "SMA_20", "Volatility_5"
]

X = data[features]
y = data["Target"]

# Train/Test Split (80/20 chronological)
split_idx = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# Train XGBoost
print("Training XGBoost...")
xgb = XGBRegressor(
    n_estimators=500, learning_rate=0.05, max_depth=6, min_child_weight=1,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1
)
start = time.time()
xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
xgb_time = time.time() - start
xgb_preds = xgb.predict(X_test)

# Train LightGBM
print("Training LightGBM...")
lgb = LGBMRegressor(
    n_estimators=500, learning_rate=0.05, num_leaves=31, max_depth=-1,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
    reg_lambda=1.0, max_bin=255, n_jobs=-1, random_state=42, verbosity=-1
)
start = time.time()
lgb.fit(X_train, y_train, eval_set=[(X_test, y_test)])
lgb_time = time.time() - start
lgb_preds = lgb.predict(X_test)

# Evaluation
def evaluate(name, y_true, preds, train_time):
    return {
        "Model": name,
        "RMSE": np.sqrt(mean_squared_error(y_true, preds)),
        "MAE": mean_absolute_error(y_true, preds),
        "R2": r2_score(y_true, preds),
        "Training Time (sec)": train_time
    }

results = pd.DataFrame([
    evaluate("XGBoost", y_test, xgb_preds, xgb_time),
    evaluate("LightGBM", y_test, lgb_preds, lgb_time)
])

print("\nModel Comparison:")
print(results.to_string(index=False))

# Plotting
plt.figure(figsize=(14, 6))
plt.plot(y_test.values, label="Actual")
plt.plot(xgb_preds, label="XGBoost")
plt.plot(lgb_preds, label="LightGBM")
plt.title("HCLTECH.NS: Actual vs Predicted Closing Price")
plt.xlabel("Test Sample")
plt.ylabel("Closing Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Feature Importance
def plot_importance(model, title):
    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print(f"\n{title}")
    print(importance)
    
    plt.figure(figsize=(10, 7))
    importance.head(10).sort_values().plot(kind="barh")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()

plot_importance(xgb, "XGBoost - Top 10 Feature Importance")
plot_importance(lgb, "LightGBM - Top 10 Feature Importance")

results.to_csv("xgboost_lightgbm_results.csv", index=False)
print("\nResults saved to xgboost_lightgbm_results.csv")