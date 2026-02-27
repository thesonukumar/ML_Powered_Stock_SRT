import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.predict import predict

# ── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="Stock Trend & S/R Predictor",
    page_icon="📈",
    layout="centered"
)

# ── Title ─────────────────────────────────────────────────
st.title("📈 Stock Trend & Support/Resistance Predictor")
st.markdown("Enter an Indian stock name to get its trend and support/resistance levels.")

# ── Stock Name Mapping ────────────────────────────────────
stock_map = {
    'adani'      : 'ADANIENT.NS',
    'reliance'   : 'RELIANCE.NS',
    'tcs'        : 'TCS.NS',
    'infosys'    : 'INFY.NS',
    'wipro'      : 'WIPRO.NS',
    'hdfc'       : 'HDFCBANK.NS',
    'icici'      : 'ICICIBANK.NS',
    'sbi'        : 'SBIN.NS',
    'bajaj'      : 'BAJFINANCE.NS',
    'tatamotors' : 'TATAMOTORS.NS',
    'tatapower'  : 'TATAPOWER.NS',
    'ongc'       : 'ONGC.NS',
    'kotak'      : 'KOTAKBANK.NS',
    'maruti'     : 'MARUTI.NS',
    'titan'      : 'TITAN.NS',
    'sunpharma'  : 'SUNPHARMA.NS',
    'ltimindtree': 'LTIM.NS',
    'hcltech'    : 'HCLTECH.NS',
    'axisbank'   : 'AXISBANK.NS',
    'nestle'     : 'NESTLEIND.NS'
}

# ── Input ─────────────────────────────────────────────────
stock_input = st.text_input(
    "Enter Stock Name",
    placeholder="e.g. adani, reliance, tcs, infosys..."
).strip().lower()

# ── Predict Button ────────────────────────────────────────
if st.button("Predict"):
    if not stock_input:
        st.warning("Please enter a stock name.")
    else:
        # Resolve ticker
        if stock_input in stock_map:
            ticker = stock_map[stock_input]
        else:
            ticker = stock_input.upper() + '.NS'
            st.info(f"Stock not in list. Trying ticker: {ticker}")

        with st.spinner(f"Fetching data for {ticker}..."):
            result = predict(ticker)

        # ── Show Results ──────────────────────────────────
        if 'error' in result:
            st.error(f"Error: {result['error']}")
        else:
            st.success("Prediction Complete!")

            # Current Price
            st.markdown("---")
            st.metric(
                label="Current Price",
                value=f"₹ {result['current_price']}"
            )

            # Trend
            st.markdown("---")
            trend = result['trend']
            if trend == 'Bullish':
                st.markdown(
                    f"### Trend: 🟢 **{trend}**"
                )
            else:
                st.markdown(
                    f"### Trend: 🔴 **{trend}**"
                )

            # Support and Resistance Table
            st.markdown("---")
            st.markdown("### Support & Resistance Levels")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### 🔴 Resistance")
                st.markdown(f"**R1:** ₹ {result['R1']}")
                st.markdown(f"**R2:** ₹ {result['R2']}")
                st.markdown(f"**R3:** ₹ {result['R3']}")

            with col2:
                st.markdown("#### 🟢 Support")
                st.markdown(f"**S1:** ₹ {result['S1']}")
                st.markdown(f"**S2:** ₹ {result['S2']}")
                st.markdown(f"**S3:** ₹ {result['S3']}")

            st.markdown("---")
            st.caption(f"Ticker used: {result['ticker']}")
