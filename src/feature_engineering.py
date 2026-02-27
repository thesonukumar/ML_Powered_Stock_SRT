import pandas as pd
import yfinance as yf
from ta.trend import ADXIndicator
from ta.momentum import RSIIndicator

# ── 1. Fetch Stock Data ───────────────────────────────────
def fetch_stock_data(ticker, period='6mo', interval='1d'):
    """
    Fetch OHLC data from yfinance
    ticker  : stock symbol e.g 'ADANIENT.NS'
    period  : how far back to fetch
    interval: candle size
    """
    stock = yf.Ticker(ticker)
    df = stock.history(period=period, interval=interval)
    df = df[['Open', 'High', 'Low', 'Close']]
    df.columns = ['O', 'H', 'L', 'C']
    df = df.dropna()
    df = df.reset_index(drop=True)
    return df

# ── 2. Calculate ADX and RSI ──────────────────────────────
def calculate_indicators(df):
    """
    Calculate ADX and RSI and add to dataframe
    """
    # ADX
    adx = ADXIndicator(
        high=df['H'],
        low=df['L'],
        close=df['C'],
        window=14
    )
    df['ADX'] = adx.adx()

    # RSI
    rsi = RSIIndicator(
        close=df['C'],
        window=14
    )
    df['RSI'] = rsi.rsi()

    df = df.dropna()
    df = df.reset_index(drop=True)
    return df

# ── 3. Build One Row For Trend Model ─────────────────────
def build_trend_row(df, n_candles=75):
    """
    Pack last n_candles into one single row
    matching AutoTrend.csv format:
    O1,H1,L1,C1,HA_O1,HA_H1,HA_L1,HA_C1,ADX1,RSI1 ... x75
    """
    if len(df) < n_candles:
        raise ValueError(f"Not enough data. Need {n_candles} candles, got {len(df)}")

    df = df.tail(n_candles).reset_index(drop=True)

    # Calculate Heikin Ashi
    df['HA_C'] = (df['O'] + df['H'] + df['L'] + df['C']) / 4
    df['HA_O'] = 0.0
    df.loc[0, 'HA_O'] = (df.loc[0, 'O'] + df.loc[0, 'C']) / 2
    for i in range(1, len(df)):
        df.loc[i, 'HA_O'] = (df.loc[i-1, 'HA_O'] + df.loc[i-1, 'HA_C']) / 2
    df['HA_H'] = df[['H', 'HA_O', 'HA_C']].max(axis=1)
    df['HA_L'] = df[['L', 'HA_O', 'HA_C']].min(axis=1)

    # Pack into one row
    row = {}
    for i in range(n_candles):
        idx = i + 1
        row[f'O{idx}']    = df.loc[i, 'O']
        row[f'H{idx}']    = df.loc[i, 'H']
        row[f'L{idx}']    = df.loc[i, 'L']
        row[f'C{idx}']    = df.loc[i, 'C']
        row[f'HA_O{idx}'] = df.loc[i, 'HA_O']
        row[f'HA_H{idx}'] = df.loc[i, 'HA_H']
        row[f'HA_L{idx}'] = df.loc[i, 'HA_L']
        row[f'HA_C{idx}'] = df.loc[i, 'HA_C']
        row[f'ADX{idx}']  = df.loc[i, 'ADX']
        row[f'RSI{idx}']  = df.loc[i, 'RSI']

    return pd.DataFrame([row])

# ── 4. Build One Row For SR Model ────────────────────────
def build_sr_row(df, n_candles=150):
    """
    Pack last n_candles into one single row
    matching OHLCRS.csv format:
    O1,H1,L1,C1,ADX1,RSI1 ... x150
    """
    if len(df) < n_candles:
        raise ValueError(f"Not enough data. Need {n_candles} candles, got {len(df)}")

    df = df.tail(n_candles).reset_index(drop=True)

    # Pack into one row
    row = {}
    for i in range(n_candles):
        idx = i + 1
        row[f'O{idx}']   = df.loc[i, 'O']
        row[f'H{idx}']   = df.loc[i, 'H']
        row[f'L{idx}']   = df.loc[i, 'L']
        row[f'C{idx}']   = df.loc[i, 'C']
        row[f'ADX{idx}'] = df.loc[i, 'ADX']
        row[f'RSI{idx}'] = df.loc[i, 'RSI']

    return pd.DataFrame([row])
