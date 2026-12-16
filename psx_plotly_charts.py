"""
PSX Plotly Technical Charts for Streamlit
========================================

Expected input DataFrame columns:
    timestamp, open, high, low, close, volume

The module does NOT fetch PSX data itself. Connect your existing PSX data
provider and pass its latest OHLCV candles to render_psx_chart().

Install:
    pip install streamlit plotly pandas numpy

Use:
    from psx_plotly_charts import render_psx_chart

    render_psx_chart(
        candles=df,
        symbol="HBL",
        timeframe="5-minute",
        refresh_seconds=15,
    )
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


_REQUIRED = {"timestamp", "open", "high", "low", "close", "volume"}




def ticks_to_ohlcv(ticks: pd.DataFrame, timeframe: str = "5-minute") -> pd.DataFrame:
    """Convert PSX intraday ticks (time in Unix seconds, price, volume) to PKT OHLCV bars."""
    if ticks is None or ticks.empty:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    t = ticks.copy()
    if not {"time", "price"}.issubset(t.columns):
        raise ValueError("PSX ticks must contain 'time' and 'price' columns.")
    t["timestamp"] = pd.to_datetime(pd.to_numeric(t["time"], errors="coerce"),
                                    unit="s", utc=True).dt.tz_convert("Asia/Karachi").dt.tz_localize(None)
    t["price"] = pd.to_numeric(t["price"], errors="coerce")
    if "volume" not in t:
        t["volume"] = 0.0
    t["volume"] = pd.to_numeric(t["volume"], errors="coerce").fillna(0)
    t = t.dropna(subset=["timestamp", "price"]).sort_values("timestamp").set_index("timestamp")
    rule = {"1-minute": "1min", "5-minute": "5min", "15-minute": "15min",
            "30-minute": "30min", "1-hour": "1h"}.get(timeframe, "5min")
    bars = t.resample(rule).agg(
        open=("price", "first"), high=("price", "max"), low=("price", "min"),
        close=("price", "last"), volume=("volume", "sum")
    ).dropna(subset=["close"]).reset_index()
    return bars


def _prepare_data(candles: pd.DataFrame) -> pd.DataFrame:
    missing = _REQUIRED - set(candles.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {', '.join(sorted(missing))}")

    df = candles.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    df = df[df["high"] >= df["low"]]
    return df.reset_index(drop=True)


def _indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]

    out["ema9"] = close.ewm(span=9, adjust=False).mean()
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["sma50"] = close.rolling(50, min_periods=1).mean()
    out["sma200"] = close.rolling(200, min_periods=1).mean()
    typical = (out["high"] + out["low"] + out["close"]) / 3
    vol = out["volume"].clip(lower=0)
    out["vwap"] = (typical.mul(vol).cumsum() / vol.replace(0, np.nan).cumsum()).ffill()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100 - (100 / (1 + rs))
    out["rsi"] = out["rsi"].fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]
    return out


def _candle_patterns(df: pd.DataFrame) -> list[dict]:
    """Simple single-/two-candle pattern detector; use confirmation, not alone."""
    found: list[dict] = []
    if len(df) < 2:
        return found

    for i in range(1, len(df)):
        row = df.iloc[i]
        prev = df.iloc[i - 1]

        body = abs(row.close - row.open)
        candle_range = max(row.high - row.low, 1e-12)
        upper_wick = row.high - max(row.open, row.close)
        lower_wick = min(row.open, row.close) - row.low

        name = None
        bias = None

        # Doji: very small real body compared with total range.
        if body <= candle_range * 0.10:
            name, bias = "Doji", "Neutral"

        # Hammer: small body near top, long lower wick.
        elif (lower_wick >= body * 2 and upper_wick <= body * 0.8
              and max(row.open, row.close) >= row.low + candle_range * 0.60):
            name, bias = "Hammer", "Potential bullish"

        # Shooting star: small body near bottom, long upper wick.
        elif (upper_wick >= body * 2 and lower_wick <= body * 0.8
              and min(row.open, row.close) <= row.low + candle_range * 0.40):
            name, bias = "Shooting Star", "Potential bearish"

        # Engulfing: current real body engulfs previous real body.
        prev_bear = prev.close < prev.open
        prev_bull = prev.close > prev.open
        curr_bull = row.close > row.open
        curr_bear = row.close < row.open

        if (prev_bear and curr_bull and row.open <= prev.close
                and row.close >= prev.open):
            name, bias = "Bullish Engulfing", "Potential bullish"
        elif (prev_bull and curr_bear and row.open >= prev.close
                and row.close <= prev.open):
            name, bias = "Bearish Engulfing", "Potential bearish"

        if name:
            found.append({
                "index": i,
                "timestamp": row.timestamp,
                "price": float(row.high if bias != "Potential bullish"
                               else row.low),
                "name": name,
                "bias": bias,
            })

    return found


def _support_resistance(
    df: pd.DataFrame,
    lookback: int = 120,
    pivot_window: int = 3,
    max_levels: int = 5,
) -> tuple[list[float], list[float]]:
    """
    Find local swing lows/highs and merge nearby prices into approximate levels.
    These are technical zones, not guaranteed turning points.
    """
    recent = df.tail(lookback).reset_index(drop=True)
    lows: list[float] = []
    highs: list[float] = []

    if len(recent) < (pivot_window * 2 + 1):
        return lows, highs

    for i in range(pivot_window, len(recent) - pivot_window):
        low_window = recent.low.iloc[i-pivot_window:i+pivot_window+1]
        high_window = recent.high.iloc[i-pivot_window:i+pivot_window+1]

        if recent.low.iloc[i] == low_window.min():
            lows.append(float(recent.low.iloc[i]))
        if recent.high.iloc[i] == high_window.max():
            highs.append(float(recent.high.iloc[i]))

    def merge_levels(values: list[float]) -> list[float]:
        if not values:
            return []
        values = sorted(values)
        tolerance = max(float(recent.close.iloc[-1]) * 0.004, 0.01)
        clusters: list[list[float]] = [[values[0]]]
        for value in values[1:]:
            if abs(value - np.mean(clusters[-1])) <= tolerance:
                clusters[-1].append(value)
            else:
                clusters.append([value])
        # Prioritize levels with more touches, then proximity to current price.
        current = float(recent.close.iloc[-1])
        clusters.sort(key=lambda c: (len(c), -abs(np.mean(c) - current)), reverse=True)
        return sorted([float(np.mean(c)) for c in clusters[:max_levels]])

    return merge_levels(lows), merge_levels(highs)


def build_psx_figure(
    candles: pd.DataFrame,
    symbol: str = "PSX",
    timeframe: str = "Daily",
    show_patterns: bool = True,
    show_support_resistance: bool = True,
) -> go.Figure:
    df = _indicators(_prepare_data(candles))
    if df.empty:
        raise ValueError("No valid OHLCV candles were supplied.")

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.56, 0.14, 0.15, 0.15],
        subplot_titles=("Price / Candlesticks", "Volume", "RSI (14)", "MACD"),
    )

    fig.add_trace(go.Candlestick(
        x=df.timestamp, open=df.open, high=df.high, low=df.low, close=df.close,
        name="OHLC", increasing_line_color="#16a34a",
        decreasing_line_color="#dc2626",
        increasing_fillcolor="#16a34a", decreasing_fillcolor="#dc2626",
    ), row=1, col=1)

    for col, name, color in [
        ("ema9", "EMA 9", "#2563eb"),
        ("ema20", "EMA 20", "#f59e0b"),
        ("sma50", "SMA 50", "#9333ea"),
        ("sma200", "SMA 200", "#64748b"),
        ("vwap", "VWAP", "#e879f9"),
    ]:
        fig.add_trace(go.Scatter(
            x=df.timestamp, y=df[col], name=name, mode="lines",
            line=dict(width=1.3, color=color),
        ), row=1, col=1)

    volume_colors = np.where(df.close >= df.open, "#16a34a", "#dc2626")
    fig.add_trace(go.Bar(
        x=df.timestamp, y=df.volume, name="Volume",
        marker_color=volume_colors, opacity=0.75,
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.timestamp, y=df.rsi, name="RSI 14",
        line=dict(color="#7c3aed", width=1.5),
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#dc2626",
                  opacity=0.7, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#16a34a",
                  opacity=0.7, row=3, col=1)

    fig.add_trace(go.Bar(
        x=df.timestamp, y=df.macd_hist, name="MACD Histogram",
        marker_color=np.where(df.macd_hist >= 0, "#16a34a", "#dc2626"),
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=df.timestamp, y=df.macd, name="MACD",
        line=dict(color="#2563eb", width=1.4),
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=df.timestamp, y=df.macd_signal, name="Signal",
        line=dict(color="#f59e0b", width=1.2),
    ), row=4, col=1)

    if show_support_resistance:
        supports, resistances = _support_resistance(df)
        for level in supports:
            fig.add_hline(
                y=level, row=1, col=1,
                line=dict(color="#16a34a", dash="dot", width=1.2),
                annotation_text=f"Support {level:.2f}",
                annotation_position="bottom right",
            )
        for level in resistances:
            fig.add_hline(
                y=level, row=1, col=1,
                line=dict(color="#d97706", dash="dot", width=1.2),
                annotation_text=f"Resistance {level:.2f}",
                annotation_position="top right",
            )

    if show_patterns:
        patterns = _candle_patterns(df)
        for p in patterns:
            bullish = p["bias"] == "Potential bullish"
            color = "#16a34a" if bullish else (
                "#dc2626" if p["bias"] == "Potential bearish" else "#64748b"
            )
            fig.add_trace(go.Scatter(
                x=[p["timestamp"]], y=[p["price"]],
                mode="markers+text",
                marker=dict(symbol="triangle-up" if bullish else "triangle-down",
                            size=11, color=color),
                text=[p["name"]], textposition="top center",
                textfont=dict(size=9, color=color),
                name=p["name"], showlegend=False,
                hovertemplate=f"{p['name']}<br>{p['bias']}<extra></extra>",
            ), row=1, col=1)

    last = df.iloc[-1]
    change = ((last.close / df.close.iloc[-2]) - 1) * 100 if len(df) > 1 else 0
    fig.update_layout(
        title=(
            f"{symbol} · {timeframe} · Last: {last.close:,.2f} "
            f"({change:+.2f}%) · Candle: {last.timestamp}"
        ),
        height=900, template="plotly_dark",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0),
        margin=dict(l=10, r=20, t=90, b=20),
    )
    fig.update_yaxes(title_text="Price (PKR)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor")
    return fig


def render_psx_chart(
    candles: pd.DataFrame,
    symbol: str = "PSX",
    timeframe: str = "Daily",
    refresh_seconds: int = 15,
    key: Optional[str] = None,
) -> None:
    """Render a Plotly chart in Streamlit. Call this inside your app page/fragment."""
    import streamlit as st
    st.caption(
        f"Chart refresh target: {refresh_seconds}s · "
        "Actual freshness depends on your PSX data provider."
    )
    fig = build_psx_figure(candles, symbol, timeframe)
    st.plotly_chart(
        fig, use_container_width=True, theme=None,
        config={"scrollZoom": True, "displaylogo": False,
                "modeBarButtonsToAdd": ["drawline", "drawrect", "eraseshape"]},
        key=key,
    )
    latest = _prepare_data(candles).iloc[-1]
    st.caption(
        f"Last candle: {latest.timestamp} | "
        f"O: {latest.open:,.2f}  H: {latest.high:,.2f}  "
        f"L: {latest.low:,.2f}  C: {latest.close:,.2f}  "
        f"Vol: {latest.volume:,.0f}"
    )
