import joblib
import pandas as pd
from src.feature_engineering import (
    fetch_stock_data,
    calculate_indicators,
    build_trend_row,
    build_sr_row
)

# ── 1. Load Both Models ───────────────────────────────────
trend_model = joblib.load('models/trend_model.pkl')
sr_model    = joblib.load('models/sr_model.pkl')

# ── 2. Main Predict Function ──────────────────────────────
def predict(ticker):
    """
    Takes a stock ticker and returns Trend + S/R levels
    ticker: e.g 'ADANIENT.NS'
    """
    try:
        # Step 1 - Fetch live data
        print(f"Fetching data for {ticker}...")
        df = fetch_stock_data(ticker, period='1y', interval='1d')
        df = calculate_indicators(df)

        print(f"Total candles fetched: {len(df)}")

        # Step 2 - Build input rows
        trend_row = build_trend_row(df, n_candles=75)
        sr_row    = build_sr_row(df, n_candles=150)

        # Step 3 - Predict Trend
        trend_pred = trend_model.predict(trend_row)[0]
        trend_label = 'Bullish' if trend_pred == 1 else 'Bearish'

        # Step 4 - Predict Support / Resistance
        sr_pred = sr_model.predict(sr_row)[0]

        # Step 5 - Get current price
        current_price = round(df['C'].iloc[-1], 2)

        # Step 6 - Build result dictionary
        result = {
    'ticker'       : ticker,
    'current_price': round(float(df['C'].iloc[-1]), 2),
    'trend'        : trend_label,
    'R1'           : round(float(sr_pred[0]), 2),
    'R2'           : round(float(sr_pred[1]), 2),
    'R3'           : round(float(sr_pred[2]), 2),
    'S1'           : round(float(sr_pred[3]), 2),
    'S2'           : round(float(sr_pred[4]), 2),
    'S3'           : round(float(sr_pred[5]), 2)
}

        return result

    except Exception as e:
        return {'error': str(e)}