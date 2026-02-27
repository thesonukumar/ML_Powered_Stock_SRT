# Stock Trend & Support/Resistance Predictor

An ML-powered tool that predicts stock trend direction and support/resistance levels for Indian stocks using XGBoost.

## What It Does
- Takes a stock name as input (e.g. adani, reliance, tcs)
- Fetches live OHLC data from yfinance
- Predicts **Bullish or Bearish** trend
- Predicts **R1, R2, R3, S1, S2, S3** price levels

## Models
| Model | Algorithm | Metric |
|---|---|---|
| Trend | XGBoost Classifier | 80% Accuracy |
| Support/Resistance | XGBoost MultiOutput Regressor | 0.999 R2 Score |

## Project Structure
```
stock-predictor/
├── data/
│   ├── AutoTrend.csv
│   └── OHLCRS.csv
├── models/
│   ├── trend_model.pkl
│   └── sr_model.pkl
├── src/
│   ├── train_trend.py
│   ├── train_sr.py
│   ├── feature_engineering.py
│   └── predict.py
├── app.py
└── requirements.txt
```

## Setup

**1. Clone the repo and navigate into it**
```
cd stock-predictor
```

**2. Create virtual environment**
```
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```
pip install -r requirements.txt
```

**4. Train the models**
```
python src/train_trend.py
python src/train_sr.py
```

**5. Run the app**
```
streamlit run app.py
```

## Tech Stack
- Python
- XGBoost
- scikit-learn
- yfinance
- Streamlit
- ta (Technical Analysis library)

## Supported Stocks
adani, reliance, tcs, infosys, wipro, hdfc, icici, sbi, bajaj, tatamotors, tatapower, ongc, kotak, maruti, titan, sunpharma, hcltech, axisbank, nestle

Any other NSE stock can be searched directly by name and the app will attempt to resolve the ticker automatically.