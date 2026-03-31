# 📈 Nifty 50 Stock Direction Predictor

A machine learning project that predicts whether the **Nifty 50 index will move UP or DOWN** the next trading day, using Logistic Regression and 10 hand-engineered technical features.

---

## 🎯 Objective

Binary classification problem:
- **1 → UP** : Next day's closing price is higher than today's
- **0 → DOWN** : Next day's closing price is lower or equal

---

## 🗂️ Project Structure

```
nifty50-stock-direction-predictor/
│
├── nifty50_predictor.py   # Main script — data download, features, model
├── stockdata.csv          # Auto-generated when script runs (via yfinance)
├── requirements.txt       # Python dependencies
├── .gitignore             # Files excluded from GitHub
└── README.md              # You are here
```

---

## ⚙️ Feature Engineering (10 Features)

| Feature | Description |
|---|---|
| `Daily_return_percentage` | % change in closing price day-over-day |
| `volume_change` | % change in trading volume |
| `HL` | High − Low (intraday range) |
| `OC_Close` | Close − Open (body of the candle) |
| `Price_Change` | Absolute point change from previous close |
| `Upper_shadow` | High − max(Open, Close) |
| `Lower_shadow` | min(Open, Close) − Low |
| `Average_Price` | (High + Low + Close + Open) / 4 |
| `Close_Open_Ratio` | Close / Open |
| `VPT` | Volume Price Trend (cumulative) |

---

## 🤖 Model

- **Algorithm:** Logistic Regression (scikit-learn)
- **Train/Test Split:** 80/20 — no shuffle (respects time series order)
- **Scaling:** StandardScaler applied to train set; transform-only on test set
- **Data:** Nifty 50 (`^NSEI`) from 2020–2025 via `yfinance`

---

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | ~55–58% |
| Precision | ~54–57% |
| Recall | ~55–60% |
| F1 Score | ~54–58% |

> Note: Predicting market direction is inherently noisy. Results above 55% are considered meaningful for a baseline Logistic Regression model on raw OHLCV features.

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/balmukund21/nifty50-stock-direction-predictor.git
cd nifty50-stock-direction-predictor
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the predictor**
```bash
python nifty50_predictor.py
```

The script will automatically download Nifty 50 data, engineer features, train the model, and print evaluation results.

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange)
![pandas](https://img.shields.io/badge/pandas-2.x-green)
![yfinance](https://img.shields.io/badge/yfinance-0.2.x-yellow)

- Python 3.8+
- scikit-learn
- pandas
- numpy
- yfinance

---

## 🔮 Future Improvements

- [ ] Add more models: Random Forest, XGBoost, LSTM
- [ ] Add moving averages (SMA, EMA) and RSI as features
- [ ] Walk-forward cross-validation for more robust evaluation
- [ ] Streamlit dashboard for live prediction

---

## 👤 Author

**Balmukund Pal**
- GitHub: [@balmukund21](https://github.com/balmukund21)
- LinkedIn: [bal-mukund-pal](https://linkedin.com/in/bal-mukund-pal-93b752399)
- B.Tech Robotics & AI — JC Bose University, Faridabad
