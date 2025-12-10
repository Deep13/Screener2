import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.graph_objects as go


# ---------- Dummy OHLC generator (replace with Angel data later) ----------
def generate_dummy_data(n_minutes: int = 500) -> pd.DataFrame:
    """Generate random 1-minute OHLCV data."""
    now = datetime.now().replace(second=0, microsecond=0)
    idx = pd.date_range(end=now, periods=n_minutes, freq="T")

    prices = np.cumsum(np.random.randn(n_minutes)) + 100
    opens = prices
    closes = prices + np.random.randn(n_minutes) * 0.2
    highs = np.maximum(opens, closes) + np.abs(np.random.randn(n_minutes) * 0.3)
    lows = np.minimum(opens, closes) - np.abs(np.random.randn(n_minutes) * 0.3)
    volumes = np.random.randint(100, 1000, size=n_minutes)

    df = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=idx,
    )
    df.index.name = "time"
    return df


# ---------- Resample to timeframe ----------
def resample_ohlc(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """
    timeframe: '1m', '5m', '15m', '30m', '1h', '1d'
    """
    rule_map = {
        "1m": "1T",
        "5m": "5T",
        "15m": "15T",
        "30m": "30T",
        "1h": "1H",
        "1d": "1D",
    }
    rule = rule_map[timeframe]

    ohlc_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    df_resampled = df.resample(rule).apply(ohlc_dict).dropna()
    return df_resampled


# ---------- Indicator calculation ----------
def add_indicator(df: pd.DataFrame, indicator: str, window: int = 20) -> pd.DataFrame:
    """
    Adds an 'indicator' column to df based on type:
    - VWAP
    - SMA
    - EMA
    - CLOSE
    """
    ind = indicator.upper()

    if ind == "VWAP":
        # VWAP = cumulative(close * volume) / cumulative(volume)
        pv = df["close"] * df["volume"]
        df["cum_pv"] = pv.cumsum()
        df["cum_vol"] = df["volume"].cumsum().replace(0, np.nan)
        df["indicator"] = df["cum_pv"] / df["cum_vol"]

    elif ind == "SMA":
        df["indicator"] = df["close"].rolling(window).mean()

    elif ind == "EMA":
        df["indicator"] = df["close"].ewm(span=window, adjust=False).mean()

    elif ind == "CLOSE":
        df["indicator"] = df["close"]

    else:
        raise ValueError(f"Unsupported indicator: {indicator}")

    return df


# ================== STREAMLIT APP ==================
def main():
    st.set_page_config(page_title="Interactive Candlestick + Indicator", layout="wide")

    st.title("📈 Interactive Candlestick Chart with Indicator")

    col1, col2, col3 = st.columns(3)
    with col1:
        timeframe = st.selectbox(
            "Timeframe",
            options=["1m", "5m", "15m", "30m", "1h", "1d"],
            index=3,
        )
    with col2:
        indicator = st.selectbox(
            "Indicator",
            options=["VWAP", "SMA", "EMA", "Close"],
            index=0,
        )
    with col3:
        window = st.number_input(
            "MA / EMA Window",
            min_value=2,
            max_value=200,
            value=20,
            help="Used for SMA and EMA",
        )

    st.markdown("---")

    # 1. Get data (currently dummy 1-minute data)
    df_1m = generate_dummy_data(n_minutes=600)

    # 2. Resample based on timeframe
    df_tf = resample_ohlc(df_1m, timeframe)

    # 3. Add indicator
    df_tf = add_indicator(df_tf, indicator, window=window)

    # 4. Build interactive Plotly figure
    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=df_tf.index,
            open=df_tf["open"],
            high=df_tf["high"],
            low=df_tf["low"],
            close=df_tf["close"],
            name="Price",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_tf.index,
            y=df_tf["indicator"],
            mode="lines",
            name=f"{indicator}",
        )
    )

    fig.update_layout(
        xaxis_title="Time",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        height=600,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Show data below (optional)
    with st.expander("Show data"):
        st.dataframe(df_tf.tail(50))


if __name__ == "__main__":
    main()
