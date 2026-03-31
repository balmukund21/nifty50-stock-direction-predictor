"""
Nifty 50 Stock Direction Predictor
Author: Balmukund Pal | github.com/balmukund21
Description: Predicts next-day price direction (UP/DOWN) using
             Logistic Regression on 10 engineered features.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ── 1. Download Data ──────────────────────────────────────────────────────────
print("📥 Downloading Nifty 50 data...")
df = yf.download("^NSEI", start="2020-01-01", end="2025-12-31")
df.to_csv("stockdata.csv")
print(f"   Raw data shape: {df.shape}")

# ── 2. Load & Clean ───────────────────────────────────────────────────────────
df = pd.read_csv("stockdata.csv", header=[0, 1], index_col=0, parse_dates=True)
df.columns = [col[0] for col in df.columns]

# Ensure numeric types
for col in ["Open", "High", "Low", "Close", "Volume"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print(f"   Cleaned data shape: {df.shape}")

# ── 3. Feature Engineering (10 features) ─────────────────────────────────────
print("\n⚙️  Engineering features...")

df["Daily_return_percentage"] = df["Close"].pct_change()
df["Daily_return_points"]     = df["Close"].diff()
df["volume_change"]           = df["Volume"].pct_change()
df["HL"]                      = df["High"] - df["Low"]
df["OC_Close"]                = df["Close"] - df["Open"]
df["Price_Change"]            = df["Close"] - df["Close"].shift(1)
df["Upper_shadow"]            = df["High"] - df[["Open", "Close"]].max(axis=1)
df["Lower_shadow"]            = np.minimum(df["Open"], df["Close"]) - df["Low"]
df["Average_Price"]           = (df["High"] + df["Low"] + df["Close"] + df["Open"]) / 4
df["Close_Open_Ratio"]        = df["Close"] / df["Open"]
df["VPT"]                     = (df["Volume"] * df["Daily_return_percentage"]).cumsum()

df.dropna(inplace=True)
print(f"   Data after dropna: {df.shape}")

FEATURES = [
    "Daily_return_percentage", "volume_change", "HL", "OC_Close",
    "Price_Change", "Upper_shadow", "Lower_shadow",
    "Average_Price", "Close_Open_Ratio", "VPT"
]

X = df[FEATURES]
print(f"   Feature matrix shape: {X.shape}")
print("✅ Features ready!\n")

# ── 4. Target Variable ────────────────────────────────────────────────────────
# 1 = next day Close is HIGHER than today, 0 = LOWER or EQUAL
df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
df.dropna(inplace=True)          # drop last row (no next-day close)
X = df[FEATURES]
y = df["target"]

print(f"Target distribution:\n{y.value_counts()}\n")

# ── 5. Train/Test Split (no shuffle — time series) ────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)
print(f"Train samples : {X_train.shape[0]}")
print(f"Test  samples : {X_test.shape[0]}\n")

# ── 6. Scaling ────────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit on train only
X_test_scaled  = scaler.transform(X_test)        # transform (NOT fit) test

# ── 7. Train Model ────────────────────────────────────────────────────────────
print("🤖 Training Logistic Regression model...")
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# ── 8. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

print("\n" + "="*50)
print("         MODEL EVALUATION RESULTS")
print("="*50)
print(f"  Accuracy  : {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"  Precision : {precision_score(y_test, y_pred) * 100:.2f}%")
print(f"  Recall    : {recall_score(y_test, y_pred) * 100:.2f}%")
print(f"  F1 Score  : {f1_score(y_test, y_pred) * 100:.2f}%")
print("="*50)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["DOWN (0)", "UP (1)"]))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\n✅ Done!")
