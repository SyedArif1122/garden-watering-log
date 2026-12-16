"""Mizan Command Center v4: the live, advanced dashboard (PSX Shariah + Binance Spot).

Views (only the open one runs)
    Command center    live status bar, live KPIs, pro chart with today's forming candle, live signal
                      cockpit (price vs entry/stop/targets, refreshed every few seconds), pro snapshot,
                      market pulse, top setups, headlines
    Pro analysis      technical rating (MA + oscillators), multi-timeframe trend, 7 validated setups with
                      entry / stop / 3 targets, stop-loss and entry menus, exit checklist, confluence zones,
                      pivots, Fibonacci, volume profile, full indicator table
    Opportunity radar background scanner (never blocks the page) + live prices for every row
    Portfolio & risk  holdings, journal, equity/drawdown, exposure, Meezan import
    Execution desk    Binance Spot ticket (LIMIT/MARKET, sizing, validation, test order, status, cancel)

What changed from v3 (why it felt slow and not live)
    * v3 analysed the radar batch INSIDE the page run, so the page waited on downloads; the results table
      sat outside the 15 s fragment, so it only updated when you clicked something. v4 scans in a
      background thread and redraws the whole radar (tables included) from a live fragment.
    * Live prices now come in bulk (one request for every symbol) and refresh every 5-15 s.
    * The cockpit price, KPIs, heatmap and top setups refresh on their own.

Honesty rules
    * Every number shows where it came from (LIVE / DELAYED / EOD / CACHED / STALE / MANUAL / BROKER).
    * Signals use COMPLETED bars; today's forming candle is drawn and labelled, never used for a signal.
    * Nothing is ever ordered without a confirmation tick and a button press.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import board
import daytrade
import data
import engine
import portfolio
import premove
import pro
import sentiment
import lifecycle
import setups
from engine import px

PKT = "Asia/Karachi"
ACTION_TONE = {"BUY": "buy", "SELL": "sell", "HOLD": "hold", "WAIT": "wait"}
VERDICT_TONE = {"STRONG BUY": "buy", "BUY": "buy", "HOLD": "hold", "WAIT": "wait", "AVOID": "sell", "SELL": "sell"}
IDLE_STOP_S = 180          # a radar nobody is looking at stops after 3 minutes


@dataclass
class Ctx:
    T: dict
    mkt: engine.Market
    symbol: str
    d: pd.DataFrame
    raw: pd.DataFrame
    plan: engine.Plan
    snap: dict
    brk: engine.Breakout
    ready: object
    levels: list
    account: float
    risk_pct: float
    max_pos: float
    universe: list
    uni_name: str
    years: int
    bench: pd.DataFrame | None
    fetch: Callable[[str], pd.DataFrame]
    env: Callable[[str], str]
    alert_channels: list = field(default_factory=list)
    ai_on: bool = False
    news_tbl: dict = field(default_factory=dict)
    alerts_mgr: object = None
    news_loading: bool = False
    verdict: object = None          # v4.19: the one combined answer for this symbol (verdict.Verdict)

    @property
    def is_crypto(self) -> bool:
        return self.mkt.key == "crypto"

    @property
    def cur(self) -> str:
        return "USDT" if self.is_crypto else "PKR"

    @property
    def live_every(self) -> int:
        """Seconds between live refreshes: crypto 5 s; PSX 10 s in session, 60 s when closed."""
        if self.is_crypto:
            return 5
        return 10 if board.market_open("psx") else 60


# ============================================================================
# Small helpers
# ============================================================================
def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def money(x, cur: str, dp: int | None = None) -> str:
    v = _f(x)
    if not np.isfinite(v):
        return "—"
    dp = (0 if cur == "PKR" else 2) if dp is None else dp
    return f"{cur} {v:,.{dp}f}"


def signed(x, cur: str = "", dp: int = 0, pct: bool = False) -> str:
    v = _f(x)
    if not np.isfinite(v):
        return "—"
    s = f"{v:+,.{dp}f}"
    return f"{s}%" if pct else (f"{cur} {s}" if cur else s)


def ago(ts: float) -> str:
    if not ts or not np.isfinite(_f(ts)):
        return "never"
    s = max(0, time.time() - float(ts))
    if s < 60:
        return f"{s:.0f}s ago"
    if s < 3600:
        return f"{s / 60:.0f}m ago"
    if s < 86400:
        return f"{s / 3600:.1f}h ago"
    return f"{s / 86400:.1f}d ago"


def pkt(ts: float, fmt: str = "%H:%M:%S") -> str:
    if not ts:
        return "—"
    return pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(PKT).strftime(fmt)


def badge(text: str, kind: str) -> str:
    return f'<span class="mz-badge {kind}">{text}</span>'


def cache_time(key) -> float:
    hit = data._CACHE.get(key)
    return hit[0] if hit else 0.0


def history_key(ctx: Ctx, sym: str):
    return ("crypto", data.crypto_base(sym), ctx.years) if ctx.is_crypto else ("psx", sym, ctx.years)


def action_for(tone: str, grade: str, held: bool) -> str:
    """Long-only, Shariah-friendly mapping to the four actions."""
    if tone == "buy" and grade != "No trade":
        return "BUY"
    if tone == "sell":
        return "SELL"           # exit if held / avoid if not; never a short
    return "HOLD" if held else "WAIT"


def _book() -> dict:
    if "mz_book" not in st.session_state:
        st.session_state["mz_book"] = portfolio.load()
    return st.session_state["mz_book"]


def _save(book: dict) -> None:
    try:
        portfolio.save(book)
    except OSError as e:
        st.warning(f"Couldn't save the portfolio file ({type(e).__name__}). Changes stay for this session; "
                   "use Export to keep a copy.")


def _held(ctx: Ctx) -> bool:
    return any(h["market"] == ctx.mkt.key and h["symbol"] == ctx.symbol.upper() for h in _book()["holdings"])


def _layout(fig: go.Figure, T: dict, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor=T["INK"], plot_bgcolor=T["INK"],
        font=dict(color=T["TEXT"], family="Inter, IBM Plex Sans, system-ui, sans-serif", size=12),
        margin=dict(l=8, r=8, t=28, b=8), hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                    font=dict(size=11, color=T["MUTED"])),
        hoverlabel=dict(bgcolor=T["PANEL"], bordercolor=T["LINE"], font=dict(color=T["TEXT"])),
        modebar=dict(orientation="v", bgcolor="rgba(0,0,0,0)", color=T["MUTED"], activecolor=T["GOLD"]),
        uirevision="keep",                       # live refreshes keep your zoom
    )
    fig.update_xaxes(gridcolor=T["GRID"], zeroline=False, showline=False, color=T["MUTED"],
                     showspikes=True, spikecolor=T["MUTED"], spikethickness=1, spikedash="dot", spikemode="across")
    fig.update_yaxes(gridcolor=T["GRID"], zeroline=False, showline=False, color=T["MUTED"], side="right")
    return fig


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def live_fragment(run_every):
    """st.fragment that refreshes on its own every `run_every` seconds (None = only on interaction)."""
    return st.fragment(run_every=run_every)


# ============================================================================
# Live prices
# ============================================================================
def live_quote(ctx: Ctx, sym: str | None = None) -> dict:
    """Live price of one symbol (shared 5 s cache). Returns {} when unavailable: never a guess."""
    sym = sym or ctx.symbol
    try:
        lv = data.live_price(ctx.mkt.key, sym, board.session_start(ctx.mkt.key))
        if np.isfinite(_f(lv.get("price"))):
            return lv
    except Exception as e:
        return dict(error=type(e).__name__)
    return {}


def forming_bar(ctx: Ctx) -> dict | None:
    """Today's still-forming daily candle for the chart, when it isn't already part of ctx.d."""
    last_day = pd.Timestamp(ctx.d.date.iloc[-1]).normalize()
    if last_day.tzinfo is not None:
        last_day = last_day.tz_localize(None)
    fb = data.today_bar(ctx.mkt.key, ctx.symbol)
    if fb is None or pd.Timestamp(fb["date"]).normalize() <= last_day:
        return None
    return fb


def live_state(price: float, entry_lo: float, entry_hi: float, buy_above: float, stop: float, t1: float,
               t2: float = np.nan, chase: float = np.nan) -> tuple[str, str]:
    """Where the live price sits against a plan: (label, tone)."""
    p = _f(price)
    if not np.isfinite(p):
        return "NO LIVE PRICE", "unavailable"
    if np.isfinite(_f(stop)) and p <= stop:
        return "STOP HIT / BELOW STOP", "sell"
    if np.isfinite(_f(t2)) and p >= t2:
        return "AT TARGET 2", "buy"
    if np.isfinite(_f(t1)) and p >= t1:
        return "AT TARGET 1", "buy"
    if np.isfinite(_f(chase)) and p > chase:
        return "ABOVE DON'T-CHASE LINE", "wait"
    if np.isfinite(_f(buy_above)) and p >= buy_above:
        return "ENTRY TRIGGERED", "buy"
    if np.isfinite(_f(entry_lo)) and np.isfinite(_f(entry_hi)) and entry_lo <= p <= entry_hi:
        return "IN BUY ZONE", "buy"
    return "WAITING FOR ENTRY", "wait"


# ============================================================================
# Pro analysis (memoised per download)
# ============================================================================
def pro_report(ctx: Ctx, sym: str | None = None, raw: pd.DataFrame | None = None) -> pro.Report:
    sym = sym or ctx.symbol
    raw = ctx.raw if raw is None else raw
    intraday = {}
    if ctx.is_crypto and sym == ctx.symbol:
        for tf in ("1h", "15m"):
            try:
                intraday[tf] = data.crypto_intraday(sym, tf)
            except Exception:
                pass
    held = any(h["market"] == ctx.mkt.key and h["symbol"] == sym.upper() for h in _book()["holdings"])
    key = ("pro", ctx.mkt.key, sym, id(raw), len(raw), str(raw["date"].iloc[-1]), held,
           tuple((k, id(v)) for k, v in intraday.items()))
    return data.memo(key, lambda: pro.analyse(raw, ctx.mkt.key, ctx.mkt.cost_per_side, intraday or None, held))


# ============================================================================
# Indicators for any timeframe (daily, 15m, 1h, PSX ticks)
# ============================================================================
def indicators(df: pd.DataFrame, intraday: bool) -> pd.DataFrame:
    d = df.copy().sort_values("date").reset_index(drop=True)
    c, h, l, v = d.close, d.high, d.low, d.volume.fillna(0)
    for n in (9, 20, 50, 200):
        d[f"e{n}"] = c.ewm(span=n, adjust=False, min_periods=min(n, max(5, len(d) // 4))).mean()
    mid, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d["bbm"], d["bbu"], d["bbl"] = mid, mid + 2 * sd, mid - 2 * sd
    delta = c.diff()
    g = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ls = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["rsi_"] = 100 - 100 / (1 + g / ls.replace(0, np.nan))
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_"], d["sig_"] = m, m.ewm(span=9, adjust=False).mean()
    d["hist_"] = d.macd_ - d.sig_
    tp = (h + l + c) / 3
    if intraday:            # session VWAP, resets each calendar day
        day = pd.to_datetime(d.date).dt.date
        d["vwap"] = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
    else:                   # anchored VWAP from the first bar of the window shown
        d["vwap"] = np.nan
    d["rvol"] = v / v.rolling(20, min_periods=5).mean().shift(1).replace(0, np.nan)
    # Supertrend (10, 3) for the overlay
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    if len(d) > 12:
        d["st_line"], d["st_dir"] = pro._supertrend(h.to_numpy(float), l.to_numpy(float), c.to_numpy(float),
                                                    tr.ewm(alpha=0.1, adjust=False, min_periods=10).mean().to_numpy())
    else:
        d["st_line"], d["st_dir"] = np.nan, 0.0
    return d


def anchored_vwap(d: pd.DataFrame) -> pd.Series:
    tp = (d.high + d.low + d.close) / 3
    v = d.volume.fillna(0)
    return (tp * v).cumsum() / v.cumsum().replace(0, np.nan)


def signal_markers(d: pd.DataFrame, intraday: bool) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Buy/sell markers. Daily: engine score crossing its Buy/Exit lines. Intraday: EMA 9/20 cross with RSI filter."""
    if not intraday and "score" in d and d.score.notna().any():
        s = d.score
        buy = d[(s >= engine.BUY) & (s.shift(1) < engine.BUY)]
        sell = d[(s <= engine.SELL) & (s.shift(1) > engine.SELL)]
        return buy, sell, "Mizan engine signal (score crosses Buy / Exit line)"
    up = (d.e9 > d.e20) & (d.e9.shift(1) <= d.e20.shift(1)) & (d.rsi_ > 50)
    dn = (d.e9 < d.e20) & (d.e9.shift(1) >= d.e20.shift(1)) & (d.rsi_ < 50)
    return d[up], d[dn], "Intraday EMA 9/20 cross with RSI filter (not an engine signal)"


def pro_chart(d: pd.DataFrame, T: dict, *, title: str = "", intraday: bool = False, overlays=(),
              plan=None, levels=(), show_signals=True, height: int = 760, psx: bool = False,
              forming: bool = False, zones=(), vp: dict | None = None) -> go.Figure:
    """Candles + overlays, volume, RSI, MACD in four stacked panels (one y-axis each)."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.018,
                        row_heights=[0.58, 0.12, 0.14, 0.16])
    x = d.date
    done = d.iloc[:-1] if forming else d
    fig.add_trace(go.Candlestick(
        x=done.date, open=done.open, high=done.high, low=done.low, close=done.close, name="Price",
        increasing=dict(line=dict(color=T["BUY"], width=1), fillcolor=T["BUY"]),
        decreasing=dict(line=dict(color=T["SELL"], width=1), fillcolor=T["SELL"]),
        whiskerwidth=0.3), 1, 1)
    if forming and len(d):
        f = d.iloc[[-1]]
        fig.add_trace(go.Candlestick(
            x=f.date, open=f.open, high=f.high, low=f.low, close=f.close, name="Today (forming, live)",
            increasing=dict(line=dict(color=T["GOLD"], width=1.5), fillcolor=_rgba(T["GOLD"], 0.35)),
            decreasing=dict(line=dict(color=T["GOLD"], width=1.5), fillcolor=_rgba(T["SELL"], 0.35)),
            whiskerwidth=0.3), 1, 1)
    ov_style = {"EMA 9": ("e9", T["C1"]), "EMA 20": ("e20", T["C2"]), "EMA 50": ("e50", T["C3"]),
                "EMA 200": ("e200", T["C4"])}
    for name, (col, colr) in ov_style.items():
        if name in overlays and d[col].notna().any():
            fig.add_trace(go.Scatter(x=x, y=d[col], name=name, line=dict(color=colr, width=1.6),
                                     hovertemplate=f"{name} %{{y:,.4g}}<extra></extra>"), 1, 1)
    if "Bollinger" in overlays:
        fig.add_trace(go.Scatter(x=x, y=d.bbu, name="BB upper", line=dict(color=T["MUTED"], width=1, dash="dot"),
                                 hoverinfo="skip", showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=d.bbl, name="Bollinger 20/2", line=dict(color=T["MUTED"], width=1, dash="dot"),
                                 fill="tonexty", fillcolor=_rgba(T["MUTED"], 0.07), hoverinfo="skip"), 1, 1)
    if "VWAP" in overlays:
        vw = d.vwap if intraday else anchored_vwap(d)
        fig.add_trace(go.Scatter(x=x, y=vw, name="Session VWAP" if intraday else "Anchored VWAP (window start)",
                                 line=dict(color=T["GOLD"], width=1.6, dash="dash"),
                                 hovertemplate="VWAP %{y:,.4g}<extra></extra>"), 1, 1)
    if "Supertrend" in overlays and "st_line" in d and d.st_line.notna().any():
        up = d.st_line.where(d.st_dir > 0)
        dn = d.st_line.where(d.st_dir < 0)
        fig.add_trace(go.Scatter(x=x, y=up, name="Supertrend ▲", line=dict(color=T["BUY"], width=1.4),
                                 hovertemplate="Supertrend %{y:,.4g}<extra></extra>"), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=dn, name="Supertrend ▼", line=dict(color=T["SELL"], width=1.4),
                                 hovertemplate="Supertrend %{y:,.4g}<extra></extra>"), 1, 1)
    # Support / resistance zones
    lo_, hi_ = float(d.low.min()), float(d.high.max())
    band = (hi_ - lo_) * 0.006
    for lv in levels or []:
        if lo_ * 0.9 <= lv.price <= hi_ * 1.1:
            col = T["BUY"] if lv.kind == "support" else T["SELL"]
            fig.add_hrect(y0=lv.price - band, y1=lv.price + band, row=1, col=1, line_width=0,
                          fillcolor=_rgba(col, 0.12))
            fig.add_annotation(x=x.iloc[0], y=lv.price, xanchor="left", yanchor="bottom", showarrow=False,
                               text=f"{lv.kind[:3].upper()} {px(lv.price)} · {lv.touches}×",
                               font=dict(size=10, color=T["MUTED"]), row=1, col=1)
    for z in zones or []:
        if lo_ * 0.9 <= z.mid <= hi_ * 1.1:
            col = T["BUY"] if z.kind == "support" else T["SELL"]
            fig.add_hrect(y0=z.low - band * 0.5, y1=z.high + band * 0.5, row=1, col=1, line_width=0,
                          fillcolor=_rgba(col, min(0.08 + 0.025 * z.score, 0.28)))
            fig.add_annotation(x=x.iloc[0], y=z.mid, xanchor="left", yanchor="bottom", showarrow=False,
                               text=f"{z.kind[:3].upper()} zone {px(z.mid)} · {z.score} tools",
                               font=dict(size=10, color=T["MUTED"]), row=1, col=1)
    # Trade plan lines
    if plan is not None and np.isfinite(_f(plan.stop)):
        lines_ = [(plan.entry, "Entry", T["TEXT"], "dot"), (plan.stop, "Stop", T["SELL"], "solid"),
                  (plan.target1, "T1", T["BUY"], "solid"), (plan.target2, "T2", T["BUY"], "dash")]
        if np.isfinite(_f(getattr(plan, "target3", np.nan))):
            lines_.append((plan.target3, "T3", T["BUY"], "dot"))
        for y, word, colr, dash in lines_:
            if np.isfinite(_f(y)):
                fig.add_hline(y=y, row=1, col=1, line=dict(color=colr, width=1.3, dash=dash))
                fig.add_annotation(x=x.iloc[-1], y=y, xanchor="left", xshift=6, showarrow=False,
                                   text=f"<b>{word}</b> {px(y)}", font=dict(size=11, color=colr),
                                   bgcolor=T["INK"], row=1, col=1)
        z0, z1 = plan.entry_zone
        if np.isfinite(_f(z0)) and np.isfinite(_f(z1)):
            fig.add_hrect(y0=z0, y1=z1, row=1, col=1, line_width=0, fillcolor=_rgba(T["BUY"], 0.10))
    if show_signals:
        b, s, what = signal_markers(d, intraday)
        if len(b):
            fig.add_trace(go.Scatter(x=b.date, y=b.low * 0.985, mode="markers", name="Buy signal",
                                     marker=dict(symbol="triangle-up", size=11, color=T["BUY"],
                                                 line=dict(color=T["INK"], width=1.5)),
                                     hovertemplate=f"BUY · {what}<br>%{{x}}<extra></extra>"), 1, 1)
        if len(s):
            fig.add_trace(go.Scatter(x=s.date, y=s.high * 1.015, mode="markers", name="Exit signal",
                                     marker=dict(symbol="triangle-down", size=11, color=T["SELL"],
                                                 line=dict(color=T["INK"], width=1.5)),
                                     hovertemplate=f"EXIT · {what}<br>%{{x}}<extra></extra>"), 1, 1)
    # Volume (own panel, own axis)
    vcol = np.where(d.close >= d.open, _rgba(T["BUY"], 0.55), _rgba(T["SELL"], 0.55))
    if forming and len(d):
        vcol[-1] = _rgba(T["GOLD"], 0.6)
    fig.add_trace(go.Bar(x=x, y=d.volume, name="Volume", marker_color=vcol, showlegend=False,
                         hovertemplate="Vol %{y:,.0f}<extra></extra>"), 2, 1)
    # RSI
    fig.add_trace(go.Scatter(x=x, y=d.rsi_, name="RSI 14", line=dict(color=T["C2"], width=1.5), showlegend=False,
                             hovertemplate="RSI %{y:.1f}<extra></extra>"), 3, 1)
    for yv in (30, 70):
        fig.add_hline(y=yv, row=3, col=1, line=dict(color=T["MUTED"], width=1, dash="dot"))
    fig.add_hrect(y0=30, y1=70, row=3, col=1, line_width=0, fillcolor=_rgba(T["MUTED"], 0.05))
    # MACD
    hcol = np.where(d.hist_ >= 0, _rgba(T["BUY"], 0.6), _rgba(T["SELL"], 0.6))
    fig.add_trace(go.Bar(x=x, y=d.hist_, name="MACD hist", marker_color=hcol, showlegend=False,
                         hovertemplate="Hist %{y:.4g}<extra></extra>"), 4, 1)
    fig.add_trace(go.Scatter(x=x, y=d.macd_, name="MACD", line=dict(color=T["C1"], width=1.4), showlegend=False,
                             hovertemplate="MACD %{y:.4g}<extra></extra>"), 4, 1)
    fig.add_trace(go.Scatter(x=x, y=d.sig_, name="Signal", line=dict(color=T["C3"], width=1.4), showlegend=False,
                             hovertemplate="Signal %{y:.4g}<extra></extra>"), 4, 1)
    # Volume profile on the right edge of the price panel
    if vp and len(vp.get("vol", [])):
        mx = float(np.max(vp["vol"]))
        fig.add_trace(go.Bar(x=vp["vol"], y=vp["mids"], orientation="h", name="Volume profile",
                             marker=dict(color=_rgba(T["C1"], 0.28)), xaxis="x5", yaxis="y",
                             hovertemplate="VP %{y:,.4g}: %{x:,.0f}<extra></extra>", showlegend=False))
        fig.update_layout(xaxis5=dict(overlaying="x", side="top", range=[mx * 4.5, 0], showgrid=False,
                                      showticklabels=False, zeroline=False, anchor="y"))
        for k_, word in (("poc", "POC"), ("vah", "VAH"), ("val", "VAL")):
            if np.isfinite(_f(vp.get(k_))):
                fig.add_hline(y=vp[k_], row=1, col=1, line=dict(color=T["C1"], width=1, dash="dot"))
                fig.add_annotation(x=x.iloc[len(x) // 2], y=vp[k_], showarrow=False, yanchor="bottom",
                                   text=f"{word} {px(vp[k_])}", font=dict(size=10, color=T["C1"]), row=1, col=1)
    _layout(fig, T, height)
    fig.update_layout(xaxis_rangeslider_visible=False, bargap=0.15,
                      title=dict(text=title, x=0, y=0.995, font=dict(size=13, color=T["MUTED"])))
    for i, lab in enumerate(["", "Volume", "RSI 14", "MACD 12/26/9"], 1):
        if lab:
            fig.update_yaxes(title_text=lab, title_font=dict(size=10, color=T["MUTED"]), row=i, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    if psx and not intraday:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


# ============================================================================
# Status bar and KPI strip (live)
# ============================================================================
def market_clock() -> list[str]:
    now = pd.Timestamp.now(tz=PKT)
    psx_open = board.market_open("psx", now)
    if psx_open:
        close_t = now.normalize() + pd.Timedelta(hours=15, minutes=30)
        psx_txt = f"PSX OPEN · closes in {int((close_t - now).total_seconds() // 60)} min"
    else:
        nxt = now.normalize() + pd.Timedelta(hours=9, minutes=30)
        if now >= nxt:
            nxt += pd.Timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += pd.Timedelta(days=1)
        hrs = (nxt - now).total_seconds() / 3600
        psx_txt = f"PSX CLOSED · opens {nxt:%a %H:%M} ({hrs:.0f}h)"
    return [badge(psx_txt, "live" if psx_open else "closed"), badge("BINANCE SPOT 24/7", "live"),
            badge(f"{now:%a %d %b · %H:%M:%S} PKT", "neutral")]


def status_bar(ctx: Ctx) -> None:
    @live_fragment(5)
    def _bar():
        src = ctx.raw.attrs.get("source", "unknown")
        hk = history_key(ctx, ctx.symbol)
        fetched = cache_time(hk)
        hist_kind = "delayed" if ("end of day" in src.lower() or not ctx.is_crypto) else "cached"
        w = _worker(ctx, create=False)
        n_done = len(w.rows) if w else 0
        bin_live = str(ctx.env("BINANCE_LIVE_TRADING") or "").lower() in ("1", "true", "yes")
        has_test = bool(ctx.env("BINANCE_TESTNET_API_KEY") and ctx.env("BINANCE_TESTNET_API_SECRET"))
        has_live = bool(ctx.env("BINANCE_API_KEY") and ctx.env("BINANCE_API_SECRET"))
        lv = live_quote(ctx)
        bits = market_clock() + [
            badge(f"LIVE {ctx.symbol} {px(lv['price'])} · {lv.get('source', '')} · {ago(lv.get('time', 0))}", "live")
            if lv.get("price") is not None else badge(f"LIVE PRICE UNAVAILABLE ({lv.get('error', 'no data')})",
                                                      "unavailable"),
            badge(f"CHART · {src} · fetched {ago(fetched)}" + (" · STALE (refresh failed)" if data.is_stale(hk) else ""),
                  "warn" if data.is_stale(hk) else hist_kind),
            badge(f"RADAR · {n_done}/{len(ctx.universe)} · "
                  + (("SCANNING" if w.running else "PAUSED") + f" · last batch {ago(w.last_t)}" if w else "not started"),
                  "live" if w and w.running else "cached" if n_done else "unavailable"),
            badge("BINANCE · " + ("LIVE UNLOCKED" if bin_live and has_live else "TESTNET KEYS" if has_test
                                  else "NO KEYS (public data only)"),
                  "warn" if bin_live and has_live else "live" if has_test else "unavailable"),
            badge("AI · ON" if ctx.ai_on else "AI · OFF", "live" if ctx.ai_on else "unavailable"),
            badge("ALERTS · " + (", ".join(ctx.alert_channels) if ctx.alert_channels else "none set"),
                  "live" if ctx.alert_channels else "unavailable"),
        ]
        st.markdown(f'<div class="mz-status">{"".join(bits)}</div>', unsafe_allow_html=True)
        _alert_toasts(ctx)
    _bar()


def _alert_toasts(ctx: Ctx) -> None:
    """Show target/stop events from the background trade watcher as toasts, wherever you are."""
    mgr = ctx.alerts_mgr
    if mgr is None:
        return
    try:
        seen = st.session_state.setdefault("mz_seen_ev", time.time())
        new = mgr.events_since(seen)
        if new:
            st.session_state["mz_seen_ev"] = max(e["time"] for e in new)
            for e in new[-3:]:
                st.toast(e["text"], icon="🎯" if e.get("kind") == "target" else "⚠️")
    except Exception:
        pass


def kpi(label: str, value: str, sub: str = "", tone: str = "") -> str:
    return (f'<div class="mz-kpi {tone}"><span>{label}</span><b>{value}</b>'
            f'<small>{sub}</small></div>')


def _price_lookup(market: str, sym: str) -> dict:
    """Live price for portfolio valuation, cached 60 s. Errors are returned, not raised."""
    def go():
        try:
            lv = data.live_price(market, sym, board.session_start(market))
            return dict(price=lv.get("price"), source=lv.get("source", ""), time=time.time())
        except Exception as e:
            return dict(price=np.nan, source=f"unavailable ({type(e).__name__})", time=time.time())
    return data.cached(("mz_val", market, sym), 60, go)


def _valuation(book: dict) -> pd.DataFrame:
    hold = list(book["holdings"]) + list(st.session_state.get("mz_binance_rows", []))
    keys = {(h["market"], h["symbol"]) for h in hold if not (h["market"] == "crypto" and h["symbol"] == "USDT")}
    prices = {}
    if keys:
        with ThreadPoolExecutor(min(6, len(keys))) as ex:
            for k, v in zip(keys, ex.map(lambda k: _price_lookup(*k), keys)):
                prices[k] = v
    return portfolio.valuation(hold, prices)


def kpi_strip(ctx: Ctx) -> None:
    @live_fragment(30)
    def _kpis():
        book = _book()
        s = book["settings"]
        val = _valuation(book)
        tr = portfolio.trades_frame(book)
        stp, _ = portfolio.stats(tr, "psx", s["psx_capital"])
        stc, _ = portfolio.stats(tr, "crypto", s["crypto_capital"])
        psx_v = val[val.market == "psx"]
        cr_v = val[val.market == "crypto"]
        psx_val, cr_val = psx_v.value.sum(min_count=1), cr_v.value.sum(min_count=1)
        psx_up, cr_up = psx_v.upnl.sum(min_count=1), cr_v.upnl.sum(min_count=1)
        psx_cash = s["psx_capital"] + stp.realized - psx_v.cost.sum(min_count=1) if len(psx_v) else \
            s["psx_capital"] + stp.realized
        rate = _f(s.get("usdt_pkr"), 0)
        total = portfolio.combined_total(_f(psx_val, 0) + _f(psx_cash, 0), _f(cr_val, 0), rate)
        risk_budget = min(s["psx_capital"] * s["max_risk_pct"] / 100, 500.0) if not ctx.is_crypto else \
            ctx.account * ctx.risk_pct / 100
        wr = np.nanmean([stp.win_rate, stc.win_rate]) if (stp.closed or stc.closed) else np.nan
        tiles = [
            kpi("PSX holdings", money(psx_val, "PKR"), f"{len(psx_v)} positions · manual/Meezan import"),
            kpi("PSX cash (est.)", money(psx_cash, "PKR"), "capital + realised − cost of holdings"),
            kpi("Crypto holdings", money(cr_val, "USDT", 2),
                "Binance broker-confirmed" if st.session_state.get("mz_binance_rows") else "manual / not synced"),
            kpi("Total (PKR)", money(total, "PKR") if np.isfinite(_f(total)) else "set USDT/PKR rate",
                f"at {rate:,.2f} PKR/USDT (your rate)" if rate else "rates are never guessed"),
            kpi("Unrealised P&L", f"{signed(psx_up, 'PKR')} · {signed(cr_up, '$', 2)}", "live, refreshed every 30 s",
                "up" if _f(psx_up, 0) + _f(cr_up, 0) > 0 else "dn" if _f(psx_up, 0) + _f(cr_up, 0) < 0 else ""),
            kpi("Realised P&L", f"{signed(stp.realized, 'PKR')} · {signed(stc.realized, '$', 2)}",
                f"{stp.closed + stc.closed} closed trades",
                "up" if stp.realized + stc.realized > 0 else "dn" if stp.realized + stc.realized < 0 else ""),
            kpi("Win rate · avg R", f"{wr:.0f}% · {np.nanmean([stp.avg_r, stc.avg_r]):+.2f}R"
                if np.isfinite(wr) else "—", "from your journal"),
            kpi("Risk per trade", money(risk_budget, ctx.cur, 0 if ctx.cur == "PKR" else 2),
                f"open risk {money(stp.open_risk, 'PKR')} · max DD {stp.max_dd_pct:.1f}%"),
        ]
        st.markdown(f'<div class="mz-kpis">{"".join(tiles)}</div>', unsafe_allow_html=True)
    _kpis()


# ============================================================================
# Signal cockpit (static plan + live price block)
# ============================================================================
def gauge(score: float, T: dict, rng=(-10, 10), fmt="+.1f", height=190, title: str = "") -> go.Figure:
    s = _f(score, 0)
    lo, hi = rng
    span = hi - lo
    cut = [lo, lo + span * 0.25, lo + span * 0.4, lo + span * 0.6, lo + span * 0.75, hi]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=s, number=dict(font=dict(size=28, color=T["TEXT"]), valueformat=fmt),
        title=dict(text=title, font=dict(size=12, color=T["MUTED"])) if title else None,
        gauge=dict(axis=dict(range=[lo, hi], tickvals=cut, tickcolor=T["MUTED"],
                             tickfont=dict(size=9, color=T["MUTED"])),
                   bar=dict(color=T["TEXT"], thickness=0.22), bgcolor=T["PANEL"], borderwidth=0,
                   steps=[dict(range=[cut[0], cut[1]], color=_rgba(T["SELL"], 0.55)),
                          dict(range=[cut[1], cut[2]], color=_rgba(T["SELL"], 0.25)),
                          dict(range=[cut[2], cut[3]], color=_rgba(T["MUTED"], 0.15)),
                          dict(range=[cut[3], cut[4]], color=_rgba(T["BUY"], 0.25)),
                          dict(range=[cut[4], cut[5]], color=_rgba(T["BUY"], 0.55))])))
    fig.update_layout(height=height, margin=dict(l=18, r=18, t=30 if title else 10, b=0), paper_bgcolor=T["INK"],
                      font=dict(color=T["TEXT"]))
    return fig


def _size_for(ctx: Ctx, entry, stop, t1):
    s = _book()["settings"]
    return portfolio.position_size(ctx.account, ctx.risk_pct, entry, stop, t1, ctx.mkt.cost_per_side, ctx.max_pos,
                                   fractional=ctx.mkt.fractional, step=1e-6 if ctx.mkt.fractional else 1.0,
                                   max_risk_amount=min(500.0, ctx.account * s["max_risk_pct"] / 100)
                                   if not ctx.is_crypto else np.inf)


def cockpit(ctx: Ctx) -> None:
    T, plan, snap = ctx.T, ctx.plan, ctx.snap
    book = _book()
    held = _held(ctx)
    act = action_for(snap["tone"], plan.grade, held)
    vd = ctx.verdict
    if vd is not None and vd.action == "AVOID" and act == "BUY":
        act = "HOLD" if held else "WAIT"          # the daily trend overrules a buy on every screen
    size = _size_for(ctx, plan.entry, plan.stop, plan.target1)
    if vd is not None:
        import verdict as _vd
        {"buy": st.success, "sell": st.warning}.get(vd.tone, st.info)(
            _vd.markdown(vd, ctx.account, ctx.risk_pct, ctx.max_pos, ctx.mkt.cost_per_side))
    with st.container(border=True):
        st.markdown(
            f'<div class="mz-act {ACTION_TONE[act]}"><div><span class="mz-sym">{ctx.symbol}</span>'
            f'<span class="mz-sub">{snap["signal"]} · grade {plan.grade} · {plan.setup}</span></div>'
            f'<b>{act}</b></div>', unsafe_allow_html=True)
        cockpit_live(ctx)
        st.plotly_chart(gauge(snap["score"], T, height=170), width="stretch", config={"displayModeBar": False},
                        key=f"mz_gauge_{ctx.symbol}")
        if act == "SELL":
            note = "Long-only: SELL means exit if you hold it, avoid if you don't. Never a short."
        elif act == "HOLD":
            note = "You hold this and there's no exit signal: keep your stop in place."
        elif act == "WAIT":
            note = "No actionable long setup now. Levels below are for reference only."
        else:
            note = "Actionable setup. You approve and place the order yourself."
        if getattr(plan, "status_note", ""):
            note += " " + plan.status_note
        if getattr(plan, "last_signal", ""):
            note += " " + plan.last_signal
        rows = [
            ("Entry zone", f"{px(plan.entry_zone[0])} – {px(plan.entry_zone[1])}"),
            ("Confirm above", px(plan.buy_above)),
            ("Don't chase above", px(plan.max_chase)),
            ("Stop-loss", f"{px(plan.stop)}  ({(plan.stop / plan.entry - 1) * 100:+.1f}%) · {plan.stop_basis}"),
            ("Target 1 / 2", f"{px(plan.target1)} / {px(plan.target2)}"),
            ("Trailing stop (chandelier)", px(plan.trailing)),
            ("Reward : risk (T1, after costs)", f"{size.rr:.2f} : 1" if np.isfinite(size.rr) else "—"),
            ("Quantity", f"{size.qty:,.6g} {ctx.mkt.unit}" if size.qty else size.reason),
            ("Position value", money(size.position_value, ctx.cur)),
            ("Risk if stopped (incl. costs)", money(size.actual_risk, ctx.cur, 0 if ctx.cur == "PKR" else 2)
             + (f" · budget {money(size.risk_amount, ctx.cur, 0 if ctx.cur == 'PKR' else 2)}")),
            ("Time stop", f"{plan.time_stop_bars} bars without T1 → exit"),
        ]
        if size.capped_by:
            rows.append(("Capped by", size.capped_by))
        st.markdown('<div class="mz-levels">' + "".join(
            f'<div><span>{a}</span><b>{b}</b></div>' for a, b in rows) + "</div>", unsafe_allow_html=True)
        st.markdown(f'<div class="mz-note">{note}</div>', unsafe_allow_html=True)
        checks = getattr(ctx.ready, "checks", [])[:8]
        if checks:
            icon = {"pass": "✓", "warn": "!", "fail": "✕"}
            st.markdown('<div class="mz-checks">' + "".join(
                f'<div class="{st_}" title="{detail}"><i>{icon.get(st_, "·")}</i>{name}</div>'
                for name, st_, detail in checks) + "</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("Log as planned trade", key="mz_log_plan", disabled=not size.qty, width="stretch",
                     help="Adds this plan to your journal as an open trade. Nothing is sent to any broker."):
            portfolio.add_trade(book, ctx.mkt.key, ctx.symbol, size.qty, plan.entry, plan.stop, plan.target1,
                                fees=size.fees_est / 2, style="Swing", note=f"Logged from dashboard ({act})")
            _save(book)
            st.toast(f"{ctx.symbol} logged to your journal")
        if ctx.is_crypto and c2.button("Send to Execution desk", key="mz_to_desk", width="stretch",
                                        disabled=not size.qty):
            st.session_state.update(mz_t_qty=float(size.qty), mz_t_price=float(plan.entry),
                                    mz_t_pair=f"{data.crypto_base(ctx.symbol)}USDT")
            st.toast("Ticket pre-filled: open the Execution desk tab")
        elif not ctx.is_crypto and ctx.alerts_mgr is not None and c2.button(
                "Watch: alert at T1 / stop", key="mz_watch_plan", width="stretch",
                help="The background watcher alerts you (toast + your phone channels) at target 1 or the stop."):
            _add_watch(ctx, plan.entry, plan.target1, plan.stop, size.qty, "swing", "Dashboard plan")


def _add_watch(ctx: Ctx, entry, target, stop, qty, kind, label, sym: str | None = None) -> None:
    import alerts
    sym = sym or ctx.symbol
    try:
        ctx.alerts_mgr.add(alerts.Watch(symbol=sym, market=ctx.mkt.key, entry=float(entry),
                                        target=float(target), stop=float(stop), qty=float(qty or 0), kind=kind,
                                        label=label))
        st.toast(f"Watching {sym}: alert at {px(target)} or {px(stop)}")
    except Exception as e:
        st.warning(f"Couldn't add the watch: {e}")


def cockpit_live(ctx: Ctx) -> None:
    """Live price vs the plan, refreshed every 5 s (crypto) / 10 s (PSX open) / 60 s (PSX closed)."""
    T, plan = ctx.T, ctx.plan

    @live_fragment(ctx.live_every)
    def _live():
        lv = live_quote(ctx)
        p = _f(lv.get("price"))
        plan = ctx.plan
        ref = float(ctx.raw.attrs.get("prev_close", ctx.d.close.iloc[-1]))
        if st.session_state.get("follow_live", False):
            # Preview mode: keep the chart's unfinished candle fresh (a full redraw at most every 30 s).
            # v4.18: the plan is NOT re-worked from the live price any more. Entry / stop / targets stay on the
            # candle the signal started on; only the live price moves against them.
            bar = data.today_bar(ctx.mkt.key, ctx.symbol)
            raw_now = data.with_today(ctx.raw, bar)
            if raw_now is not ctx.raw:
                ref = float(raw_now.attrs.get("prev_close", ref))
                last_full = st.session_state.get("_mz_live_full", 0.0)
                if time.time() - last_full >= 30:
                    st.session_state["_mz_live_full"] = time.time()
                    st.rerun()
        if not np.isfinite(p):
            st.markdown(badge(f"LIVE PRICE UNAVAILABLE · {lv.get('error', 'no data')} · retrying", "unavailable"),
                        unsafe_allow_html=True)
            return
        chg = (p / ref - 1) * 100 if ref else np.nan
        lab, tone = live_state(p, plan.entry_zone[0], plan.entry_zone[1], plan.buy_above, plan.stop,
                               plan.target1, plan.target2, plan.max_chase)
        lo_, hi_ = _f(plan.stop), _f(plan.target2)
        pos = (p - lo_) / (hi_ - lo_) * 100 if np.isfinite(lo_) and np.isfinite(hi_) and hi_ > lo_ else np.nan
        pos_e = (plan.entry - lo_) / (hi_ - lo_) * 100 if np.isfinite(pos) else np.nan
        pos_t1 = (plan.target1 - lo_) / (hi_ - lo_) * 100 if np.isfinite(pos) else np.nan
        col = T["BUY"] if chg > 0 else T["SELL"] if chg < 0 else T["MUTED"]
        rng_html = ""
        if np.isfinite(pos):
            rng_html = (
                f'<div class="mz-track"><i class="e" style="left:{pos_e:.1f}%"></i>'
                f'<i class="t" style="left:{pos_t1:.1f}%"></i>'
                f'<b style="left:{max(0, min(100, pos)):.1f}%"></b></div>'
                f'<div class="mz-track-l"><span>Stop {px(plan.stop)}</span><span>Entry {px(plan.entry)}</span>'
                f'<span>T1 {px(plan.target1)}</span><span>T2 {px(plan.target2)}</span></div>')
        st.markdown(
            f'<div class="mz-live"><div><span class="mz-dot"></span><b>{px(p)}</b>'
            f'<em style="color:{col}">{chg:+.2f}%</em><small>vs last close {px(ref)} · '
            f'day {px(lv.get("low", p))}–{px(lv.get("high", p))}</small></div>'
            f'<span class="mz-pill {tone}">{lab}</span></div>{rng_html}'
            f'<div class="mz-live-src">{lv.get("source", "")} · updated {pkt(lv.get("time") or time.time())} PKT · '
            f'refresh {ctx.live_every}s</div>', unsafe_allow_html=True)
    _live()


# ============================================================================
# Market pulse (heatmaps)
# ============================================================================
def crypto_tickers(universe: list[str]) -> pd.DataFrame:
    t = data.crypto_tickers_mini().copy()
    t["priceChangePercent"] = (t.lastPrice / t.openPrice.replace(0, np.nan) - 1) * 100
    t = t.reset_index()
    want = {data.crypto_base(u) for u in universe}
    out = t[t.base.isin(want)].copy()
    out.attrs["at"] = data.crypto_tickers_mini().attrs.get("at", time.time())
    return out


def heatmap(df: pd.DataFrame, label: str, size: str, chg: str, T: dict, height=360) -> go.Figure:
    d = df.dropna(subset=[size, chg]).copy()
    d = d[d[size] > 0].sort_values(size, ascending=False).head(60)
    lim = max(3.0, float(d[chg].abs().quantile(0.9))) if len(d) else 3.0
    fig = go.Figure(go.Treemap(
        labels=d[label], parents=[""] * len(d), values=d[size],
        customdata=np.c_[d[chg]], texttemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%",
        hovertemplate="<b>%{label}</b><br>%{customdata[0]:+.2f}%<br>Size %{value:,.0f}<extra></extra>",
        marker=dict(colors=d[chg], cmin=-lim, cmax=lim, cmid=0, line=dict(width=2, color=T["INK"]),
                    colorscale=[[0, T["SELL"]], [0.5, T["NEUTRAL"]], [1, T["BUY"]]]),
        textfont=dict(color="#FFFFFF", size=13), tiling=dict(pad=2)))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=T["INK"], uirevision="keep")
    return fig


def market_pulse(ctx: Ctx) -> None:
    T = ctx.T

    @live_fragment(15 if ctx.is_crypto else _poll(ctx, 30))
    def _pulse():
        if ctx.is_crypto:
            try:
                t = crypto_tickers(ctx.universe)
                st.markdown(f"**Crypto heatmap** · size = 24h USDT volume, colour = 24h change "
                            f"{badge('LIVE · Binance 24h ticker · ' + ago(t.attrs.get('at', 0)), 'live')}",
                            unsafe_allow_html=True)
                if t.empty:
                    st.caption("None of the selected coins came back from Binance.")
                else:
                    st.plotly_chart(heatmap(t, "base", "quoteVolume", "priceChangePercent", T), width="stretch",
                                    config={"displayModeBar": False}, key="mz_heat_c")
                    up, dn = int((t.priceChangePercent > 0).sum()), int((t.priceChangePercent < 0).sum())
                    st.caption(f"Breadth: {up} up · {dn} down · median {t.priceChangePercent.median():+.2f}%")
            except Exception as e:
                st.markdown(badge(f"UNAVAILABLE · Binance ticker ({type(e).__name__})", "unavailable"),
                            unsafe_allow_html=True)
                st.caption("Binance public data couldn't be reached from this server (it blocks some regions, "
                           "including many US cloud hosts). Nothing is shown rather than made-up numbers.")
            return
        rows = enrich(_radar_frame(ctx), ctx, live=True)
        if rows.empty:
            st.markdown(f"**PSX heatmap** {badge('WAITING FOR RADAR DATA', 'unavailable')}", unsafe_allow_html=True)
            st.caption("The radar is scanning in the background: the heatmap fills in as symbols are analysed.")
            return
        live_n = int(rows.live_price.notna().sum()) if "live_price" in rows else 0
        rows = rows.assign(chg_show=np.where(rows.get("live_chg", pd.Series(np.nan, index=rows.index)).notna(),
                                             rows.get("live_chg"), rows.change_pct))
        lbl = (badge(f"LIVE · PSX board · {live_n} of {len(rows)}", "live") if live_n else
               badge(f"EOD · {len(rows)} symbols from radar", "delayed"))
        st.markdown(f"**PSX heatmap** · size = 20-day traded value, colour = "
                    f"{'live change vs yesterday' if live_n else 'last-session change'} {lbl}", unsafe_allow_html=True)
        st.plotly_chart(heatmap(rows, "symbol", "traded_value", "chg_show", T), width="stretch",
                        config={"displayModeBar": False}, key="mz_heat_p")
    _pulse()


# ============================================================================
# Opportunity radar: background scanner + live prices
# ============================================================================
def _radar_key(ctx: Ctx) -> str:
    return f"mz_radar::{ctx.mkt.key}::{ctx.uni_name}::{ctx.years}"


def quick_scan(sym: str, ctx: Ctx, live: bool = False) -> dict | None:
    """Analyse one symbol: Mizan engine + day-trade planner + Pro rating and best setup (no full backtest)."""
    raw = ctx.fetch(sym)
    if raw is None or raw.empty:
        return None
    dd = engine.analyse(raw, ctx.mkt, ctx.bench)
    if len(dd) < engine.MIN_DAYS or pd.isna(dd.score.iloc[-1]):
        return None
    s = engine.snapshot(dd)
    p = engine.trade_plan(dd, ctx.account, ctx.risk_pct, ctx.mkt, ctx.max_pos)
    try:                                         # v4.19: one direction for every planner in the radar and Top setups
        import verdict as _vd
        tr = _vd.trend(dd) if _vd.ENABLED else None
    except Exception:
        tr = None
    if tr is not None:
        s.update(trend_state=tr.state, trend_word=tr.word, trend_why=tr.why)
        if tr.state < 0 and p.grade != "No trade":
            p = engine.replace(p, grade="No trade", grade_why=[f"daily trend is down: {tr.why}"] + list(p.grade_why))
    try:
        dp = daytrade.day_plan(daytrade.add_short_term(dd), ctx.mkt.cost_per_side)
        day = dict(day_tone=dp.tone, day_setup=dp.setup, day_entry=dp.entry, day_stop=dp.stop,
                   day_odds=None if dp.pick is None else float(dp.pick.p_target),
                   day_tp_pct=None if dp.pick is None else float(dp.pick.tp_pct),
                   day_n=0 if dp.pick is None else int(_f(getattr(dp.pick, "n", 0), 0)))
    except Exception:
        day = dict(day_tone="wait", day_setup="", day_entry=np.nan, day_stop=np.nan, day_odds=None, day_tp_pct=None,
                   day_n=0)
    s.update(symbol=sym, entry=p.entry, zone_lo=p.entry_zone[0], zone_hi=p.entry_zone[1], stop=p.stop,
             t1=p.target1, t2=p.target2, grade=p.grade, setup=p.setup, buy_above=p.buy_above, max_chase=p.max_chase,
             plan_status=p.status, signal_date=p.signal_date, signal_age=p.signal_age,
             **day, source=raw.attrs.get("source", ""), data_at=cache_time(history_key(ctx, sym)),
             scanned_at=time.time(), live_price=np.nan, live_src="")
    s.update(pro.quick(raw, ctx.mkt.key, ctx.mkt.cost_per_side))
    if live:
        try:
            lv = data.live_price(ctx.mkt.key, sym, board.session_start(ctx.mkt.key))
            s.update(live_price=lv.get("price", np.nan), live_src=lv.get("source", ""))
        except Exception:
            s.update(live_src="unavailable")
    return s


def _safe(fn, *a):
    try:
        return fn(*a), ""
    except Exception as e:
        return None, type(e).__name__


class RadarWorker:
    """Scans the symbol list in a background thread, batch by batch, so the page never waits.

    After a full sweep it rests `resweep` seconds (daily bars only change when the provider publishes new
    ones); live prices are layered on separately every few seconds, so the radar stays live meanwhile."""

    def __init__(self, key: str):
        self.key = key
        self.rows: dict = {}
        self.failed: dict = {}
        self.cursor = 0
        self.cycle = 0
        self.cycle_t0 = 0.0
        self.last_t = 0.0
        self.last_cycle_s = np.nan
        self.next_sweep = 0.0
        self.on = True
        self.seen = time.time()
        self.batch = 8
        self.pause = 1.5
        self.resweep = 180.0
        self.ctx: Ctx | None = None
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()
        self.err = ""

    @property
    def running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def step(self) -> None:
        ctx = self.ctx
        uni = list(ctx.universe) if ctx else []
        if not uni:
            return
        i0 = self.cursor if self.cursor < len(uni) else 0
        if i0 == 0:
            self.cycle_t0 = time.time()
        part = uni[i0:i0 + (min(4, int(self.batch)) if not self.rows else int(self.batch))]  # quick first batch
        # Downloads in parallel (I/O), then the analysis one symbol at a time with short pauses, so the
        # scanner never starves the page of CPU (Python runs one thread's computation at a time).
        with ThreadPoolExecutor(min(4, len(part))) as ex:
            list(ex.map(lambda sym: _safe(ctx.fetch, sym), part))
        res = []
        for sym in part:
            res.append(_safe(quick_scan, sym, ctx))
            time.sleep(0.05)
        with self.lock:
            for sym, (r, err) in zip(part, res):
                if r:
                    self.rows[sym] = r
                    self.failed.pop(sym, None)
                else:
                    self.failed[sym] = err or "no data"
            self.cursor = i0 + len(part)
            self.last_t = time.time()
            if self.cursor >= len(uni):
                self.cursor = 0
                self.cycle += 1
                self.last_cycle_s = time.time() - self.cycle_t0
                self.next_sweep = time.time() + self.resweep

    def _loop(self) -> None:
        while self.on and time.time() - self.seen < IDLE_STOP_S:
            if self.cursor == 0 and self.cycle > 0 and time.time() < self.next_sweep:
                time.sleep(1.0)
                continue
            try:
                self.step()
                self.err = ""
            except Exception as e:                       # never die silently: show it, back off, retry
                self.err = f"{type(e).__name__}: {e}"[:160]
                time.sleep(5)
            time.sleep(self.pause)

    def ensure_running(self) -> None:
        if self.on and not self.running:
            self.thread = threading.Thread(target=self._loop, daemon=True, name=f"mizan-radar")
            self.thread.start()


# One scanner per market/list for the whole server, shared by every browser tab and every reload.
# (It used to live in st.session_state: each page reload started ANOTHER scanner while the old one kept
# downloading for 3 more minutes, so after a few reloads several scanners fought over PSX's
# 2-requests-per-second limit and the page itself waited minutes for its own data.)
_RADARS: dict = {}
_RADARS_LOCK = threading.Lock()


def _worker(ctx: Ctx, create: bool = True) -> RadarWorker | None:
    key = _radar_key(ctx)
    with _RADARS_LOCK:
        mine = st.session_state.get("mz_radar_key")
        if mine and mine != key and mine in _RADARS:   # this viewer picked another list: stop the old scanner
            _RADARS[mine].on = False
        st.session_state["mz_radar_key"] = key
        w = _RADARS.get(key)
        if w is None and create:
            w = _RADARS[key] = RadarWorker(key)
    if w is not None:
        w.ctx = ctx
        w.seen = time.time()
    return w


def _poll(ctx: Ctx, normal: int) -> int:
    """Refresh every 3 s while the first sweep is still filling in, then at the normal pace."""
    w = _worker(ctx, create=False)
    return 3 if (w is not None and w.on and w.cycle == 0) else normal


def _radar_frame(ctx: Ctx) -> pd.DataFrame:
    w = _worker(ctx, create=False)
    rows = []
    if w is not None:
        with w.lock:
            rows = [dict(r) for r in w.rows.values()]
    if not rows:                      # fall back to a finished Scanner run for the same list
        sc = st.session_state.get("scan")
        if sc and sc[0][:2] == (ctx.mkt.key, ctx.uni_name) and not sc[1].empty:
            df = sc[1].copy()
            df["scanned_at"] = np.nan
            return df
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _bulk_live(ctx: Ctx, syms: list[str], fallback: list[str] | None = None) -> dict:
    try:
        return data.live_prices(ctx.mkt.key, syms, fallback=fallback)
    except Exception:
        return {}


def _apply_live(d: pd.DataFrame, lv: dict, only: set | None = None) -> pd.DataFrame:
    """Write live quotes onto rows (all rows, or only the symbols in `only`). Rows a quote doesn't cover
    keep what they had. A frozen bulk quote is kept but flagged live_stale."""
    if not lv:
        return d
    for c, default in (("live_src", ""), ("live_t", np.nan), ("live_high", np.nan), ("live_low", np.nan),
                       ("live_volume", np.nan), ("live_stale", False), ("live_chg", np.nan)):
        if c not in d:
            d[c] = default
    d["live_stale"] = d["live_stale"].astype(object)
    mask = d.symbol.isin(lv.keys()) & (d.symbol.isin(only) if only is not None else True)
    if not mask.any():
        return d
    idx = d.index[mask]
    get = lambda k: [lv[s].get(k, np.nan) for s in d.loc[idx, "symbol"]]       # noqa: E731
    d.loc[idx, "live_price"] = pd.to_numeric(pd.Series(get("price"), index=idx), errors="coerce")
    d.loc[idx, "live_src"] = [lv[s].get("source", "") for s in d.loc[idx, "symbol"]]
    d.loc[idx, "live_t"] = pd.to_numeric(pd.Series(get("time"), index=idx), errors="coerce")
    d.loc[idx, "live_stale"] = [bool(lv[s].get("stale", False)) for s in d.loc[idx, "symbol"]]
    for k_ in ("high", "low", "volume"):
        d.loc[idx, f"live_{k_}"] = pd.to_numeric(pd.Series(get(k_), index=idx), errors="coerce")
    chg = pd.to_numeric(pd.Series(get("chg_pct"), index=idx), errors="coerce")
    ref = pd.to_numeric(d.loc[idx, "close"], errors="coerce").replace(0, np.nan)
    d.loc[idx, "live_chg"] = chg.fillna((d.loc[idx, "live_price"].astype(float) / ref - 1) * 100)
    return d


def live_freshness(rows: pd.DataFrame) -> tuple[str, str]:
    """(badge text, tone) describing how fresh the live prices on these rows really are."""
    if rows is None or rows.empty or "live_price" not in rows:
        return "NO LIVE PRICES", "unavailable"
    have = rows[pd.to_numeric(rows.live_price, errors="coerce").notna()]
    if have.empty:
        return "NO LIVE PRICES · source unreachable", "unavailable"
    srcs = sorted({str(s) for s in have.get("live_src", pd.Series(dtype=str)).fillna("") if s})
    t = pd.to_numeric(have.get("live_t", pd.Series(dtype=float)), errors="coerce").dropna()
    stale = have.get("live_stale", pd.Series(False, index=have.index)).fillna(False).astype(bool)
    when = f" · {pkt(float(t.max()))} ({ago(float(t.max()))})" if len(t) else ""
    src = " + ".join(srcs[:2]) if srcs else "live"
    if stale.all():
        return f"STALE · {src}{when}", "delayed"
    n = f"{len(have)}/{len(rows)} priced · " if len(have) < len(rows) else ""
    return f"LIVE · {n}{src}{when}", "live"


def enrich(df: pd.DataFrame, ctx: Ctx, live: bool = False) -> pd.DataFrame:
    """Add action, size, R:R, live price/state and category flags to radar rows."""
    if df.empty:
        return df
    book = _book()
    held = {h["symbol"] for h in book["holdings"] if h["market"] == ctx.mkt.key}
    d = df.copy()
    for c in ("entry", "stop", "t1", "rel_volume", "score", "change_pct", "rsi", "adx", "traded_value",
              "dist_to_resistance_pct", "close", "zone_lo", "zone_hi", "buy_above", "max_chase", "t2",
              "pro_rating", "pro_best_entry", "pro_best_stop", "pro_best_t1", "pro_best_rr", "pro_best_win",
              "pro_best_avg_r", "live_price"):
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ("grade", "pro_best", "pro_verdict", "pro_rating_label", "pro_best_status", "pro_best_verdict",
              "pro_active", "tone", "signal"):
        if c not in d:
            d[c] = "" if c != "grade" else "C"
        d[c] = d[c].fillna("")
    if d.entry.isna().all():          # Scanner rows have no plan: use the engine's 2×ATR rule
        d["entry"] = d.close
        d["stop"] = d.close - 2 * pd.to_numeric(d.get("atr"), errors="coerce")
        d["t1"] = d.entry + 1.5 * (d.entry - d.stop)
    d["action"] = [action_for(t, g, s in held) for t, g, s in zip(d.tone, d.grade, d.symbol)]
    cap = 500.0 if not ctx.is_crypto else np.inf
    sizes = [portfolio.position_size(ctx.account, ctx.risk_pct, e, s_, t, ctx.mkt.cost_per_side, ctx.max_pos,
                                     fractional=ctx.mkt.fractional, step=1e-6 if ctx.mkt.fractional else 1.0,
                                     max_risk_amount=cap)
             for e, s_, t in zip(d.entry, d.stop, d.t1)]
    d["qty"] = [z.qty for z in sizes]
    d["risk_amt"] = [z.actual_risk for z in sizes]
    d["rr"] = [z.rr for z in sizes]
    d["pos_value"] = [z.position_value for z in sizes]
    # Live layer: one bulk request for every row
    d["live_chg"], d["live_state"] = np.nan, ""
    if live:
        d = _apply_live(d, _bulk_live(ctx, list(d.symbol)))
    d["live_state"] = [live_state(p, a, b, ba, s_, t1, t2, ch)[0] if np.isfinite(_f(p)) else ""
                       for p, a, b, ba, s_, t1, t2, ch in zip(d.live_price, d.zone_lo, d.zone_hi, d.buy_above,
                                                               d.stop, d.t1, d.t2, d.max_chase)]
    brk = d.get("breakout", pd.Series([""] * len(d), index=d.index)).fillna("")
    day_tone = d.get("day_tone", pd.Series(["wait"] * len(d), index=d.index)).fillna("wait")
    d["cat_swing"] = d.action == "BUY"
    d["cat_intraday"] = day_tone == "buy"
    d["cat_breakout"] = brk.str.startswith("Breakout") | ((d.dist_to_resistance_pct.between(0, 1.5))
                                                          & (d.rel_volume >= 1.5))
    d["cat_volume"] = d.rel_volume >= 2
    d["cat_bear"] = d.tone == "sell"
    d["cat_pro"] = (d.pro_best != "") & d.pro_verdict.isin(["BUY", "STRONG BUY"])
    d["cat_live"] = d.live_state.isin(["ENTRY TRIGGERED", "IN BUY ZONE"]) & (d.action == "BUY")
    fresh = d.get("fresh_trigger", pd.Series([False] * len(d), index=d.index)).fillna(False).astype(bool)
    d["cat_next"] = (d.score.between(0.5, engine.BUY - 0.01) & d.dist_to_resistance_pct.between(0, 3)) | \
                    ((d.action == "BUY") & ~fresh)
    return d


RADAR_COLS = {
    "symbol": "Symbol", "action": "Action", "live_state": "Live state", "signal": "Signal", "score": "Score",
    "pro_verdict": "Pro", "pro_rating": "Rating", "close": "Close", "live_price": "Live", "live_chg": "Live %",
    "change_pct": "Chg %", "rsi": "RSI", "adx": "ADX", "rel_volume": "Rel vol",
    "entry": "Entry", "stop": "Stop", "t1": "Target 1", "rr": "R:R", "qty": "Qty", "risk_amt": "Risk",
    "grade": "Grade", "pro_best": "Best setup", "pro_best_win": "Setup T1-first %", "pro_best_n": "Cases",
    "breakout": "Breakout", "candle": "Candle", "shariah": "Shariah",
}
PRO_COLS = {
    "symbol": "Symbol", "live_state": "Live state", "pro_verdict": "Pro", "pro_rating": "Rating",
    "pro_best": "Best setup", "pro_best_status": "Status", "live_price": "Live", "close": "Close",
    "pro_best_entry": "Entry", "pro_best_stop": "Stop", "pro_best_t1": "T1", "pro_best_t2": "T2",
    "pro_best_rr": "R:R", "pro_best_win": "T1-first %", "pro_best_n": "Cases", "pro_best_avg_r": "Avg R",
    "pro_best_verdict": "Replay verdict", "pro_trend_d": "Daily", "pro_trend_w": "Weekly",
}


def _table_cfg() -> dict:
    return {
        "Score": st.column_config.ProgressColumn("Score", min_value=-10, max_value=10, format="%+.1f"),
        "Rating": st.column_config.ProgressColumn("Rating", min_value=-1, max_value=1, format="%+.2f"),
        "Chg %": st.column_config.NumberColumn(format="%+.2f%%"),
        "Live %": st.column_config.NumberColumn(format="%+.2f%%"),
        "RSI": st.column_config.NumberColumn(format="%.0f"),
        "ADX": st.column_config.NumberColumn(format="%.0f"),
        "Rel vol": st.column_config.NumberColumn(format="%.1f×"),
        "R:R": st.column_config.NumberColumn(format="%.2f"),
        "Qty": st.column_config.NumberColumn(format="%.6g"),
        "Risk": st.column_config.NumberColumn(format="%.2f"),
        "Setup T1-first %": st.column_config.NumberColumn(format="%.0f%%"),
        "T1-first %": st.column_config.NumberColumn(format="%.0f%%"),
        "Avg R": st.column_config.NumberColumn(format="%+.2f"),
        **{k: st.column_config.NumberColumn(format="%.4g") for k in
           ("Close", "Live", "Entry", "Stop", "Target 1", "T1", "T2")},
    }


def radar_table(d: pd.DataFrame, ctx: Ctx, key: str, sort="score", cols: dict | None = None) -> None:
    if d.empty:
        st.caption("Nothing in this category right now.")
        return
    cols_map = cols or RADAR_COLS
    cols_ = [c for c in cols_map if c in d.columns and (c not in ("live_price", "live_chg", "live_state")
                                                         or d[c].replace("", np.nan).notna().any())]
    asc = sort == "rank"
    show = d.sort_values(sort, ascending=asc, na_position="last").loc[:, cols_].rename(columns=cols_map)
    st.dataframe(show, hide_index=True, width="stretch", column_config=_table_cfg(), key=key,
                 height=min(38 + 35 * len(show), 460))


def opportunity_map(d: pd.DataFrame, T: dict) -> go.Figure:
    colors = {"BUY": T["BUY"], "SELL": T["SELL"], "HOLD": T["C1"], "WAIT": T["MUTED"]}
    fig = go.Figure()
    tv = pd.to_numeric(d.traded_value, errors="coerce").fillna(0)
    sz = 8 + 26 * np.sqrt(tv / tv.max()) if tv.max() > 0 else pd.Series(12, index=d.index)
    for a in ("BUY", "HOLD", "WAIT", "SELL"):
        m = d.action == a
        if m.any():
            fig.add_trace(go.Scatter(
                x=d.rel_volume[m].clip(0.05, 20), y=d.score[m], mode="markers+text", name=a,
                text=np.where(d.score[m].abs() >= 4, d.symbol[m], ""), textposition="top center",
                textfont=dict(size=10, color=T["MUTED"]),
                marker=dict(size=sz[m], color=_rgba(colors[a], 0.75), line=dict(color=T["INK"], width=2)),
                customdata=np.c_[d.symbol[m], d.signal[m], d.rsi[m].round(0)],
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>Score %{y:+.1f} · "
                              "Rel vol %{x:.1f}× · RSI %{customdata[2]}<extra></extra>"))
    fig.add_hline(y=engine.BUY, line=dict(color=T["BUY"], width=1, dash="dot"))
    fig.add_hline(y=engine.SELL, line=dict(color=T["SELL"], width=1, dash="dot"))
    fig.add_vline(x=1, line=dict(color=T["MUTED"], width=1, dash="dot"))
    _layout(fig, T, 420)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(type="log", title_text="Relative volume (today ÷ 20-bar avg, log)", showspikes=False)
    fig.update_yaxes(title_text="Mizan score", range=[-10.5, 10.5], side="left", showspikes=False)
    return fig


def radar_controls(ctx: Ctx) -> tuple[RadarWorker, int]:
    w = _worker(ctx)
    key = _radar_key(ctx)
    c1, c2, c3, c4, c5 = st.columns([1.2, 1, 1, 1, 1])
    w.on = c1.toggle("Background scan", value=True, key=f"{key}_on",
                     help="Scans the whole list in a background thread, batch by batch, so the page never waits. "
                          "After a full sweep it rests (daily bars only change when new ones are published); "
                          "live prices keep updating meanwhile.")
    w.batch = c2.number_input("Symbols per batch", 2, 40, 10 if ctx.is_crypto else 8, key=f"{key}_batch",
                              help="Larger batches cover the list faster but hit data providers harder.")
    w.resweep = 60.0 * c3.number_input("Rescan every (min)", 1, 60, 3, key=f"{key}_rs",
                                       help="Rest between full sweeps of the indicators.")
    every = c4.selectbox("Live refresh", [5, 10, 15, 30, 60], index=0 if ctx.is_crypto else 1,
                         format_func=lambda s: f"every {s} s", key=f"{key}_every")
    if c5.button("Rescan now", key=f"{key}_reset", width="stretch"):
        w.cursor, w.next_sweep = 0, 0.0
        w.rows.clear()
        w.failed.clear()
    if w.on:
        w.ensure_running()                   # scanning happens in the background; the page never waits
    return w, int(every)


def radar_view(ctx: Ctx) -> None:
    st.markdown("#### Opportunity radar")
    w, every = radar_controls(ctx)
    f1, f2, f3, f4 = st.columns([1.4, 1, 1, 1])
    q = f1.text_input("Search symbol", key="mz_rq", placeholder="e.g. MEBL, LUCK, SOL").strip().upper()
    sh = f2.selectbox("Shariah", ["All", "Shariah compliant", "Non-compliant", "Unverified"], key="mz_rsh",
                      disabled=ctx.is_crypto)
    min_rr = f3.slider("Min R:R", 0.0, 3.0, 0.0, 0.25, key="mz_rrr")
    only_live = f4.toggle("Only live triggers", value=False, key="mz_rlive",
                          help="Show only BUY rows whose live price is in the buy zone or above the trigger.")

    @live_fragment(_poll(ctx, every))
    def _body():
        w.seen = time.time()
        n = len(ctx.universe)
        done = len(w.rows)
        m = st.columns(6)
        m[0].metric("Coverage", f"{done}/{n}", f"{done / n * 100:.0f}%" if n else None)
        m[1].metric("Scanner", "RUNNING" if w.running else ("RESTING" if w.on else "OFF"),
                    f"next sweep {max(0, w.next_sweep - time.time()) / 60:.1f} min" if w.cycle and w.cursor == 0
                    and w.on else None, delta_color="off")
        m[2].metric("Last batch", pkt(w.last_t) if w.last_t else "—", ago(w.last_t), delta_color="off")
        m[3].metric("Full sweeps", w.cycle, f"last took {w.last_cycle_s / 60:.1f} min"
                    if np.isfinite(w.last_cycle_s) else None, delta_color="off")
        m[4].metric("Failed / no data", len(w.failed))
        df = enrich(_radar_frame(ctx), ctx, live=True)
        live_n = int(df.live_price.notna().sum()) if not df.empty else 0
        m[5].metric("Live prices", f"{live_n}/{len(df)}", f"every {every} s", delta_color="off")
        if w.err:
            st.caption(f"Scanner error (it retries): {w.err}")
        if df.empty:
            st.info("Scanning… results appear here batch by batch (a finished Scanner run is also used).")
            return
        if not ctx.is_crypto and "shariah" not in df:
            known = data.shariah_set()
            df["shariah"] = [data.shariah_label(x, known) for x in df.symbol]
        if sh != "All" and not ctx.is_crypto:
            df = df[df.shariah == {"Shariah compliant": "Shariah", "Non-compliant": "Non-Shariah",
                                   "Unverified": "Unknown"}[sh]]
        if q:
            df = df[df.symbol.str.contains(q, regex=False)]
        if min_rr:
            df = df[df.rr >= min_rr]
        if only_live:
            df = df[df.cat_live]
        counts = {a: int((df.action == a).sum()) for a in ("BUY", "SELL", "HOLD", "WAIT")}
        st.markdown('<div class="mz-counts">' + "".join(
            f'<div class="{ACTION_TONE[a]}"><b>{v}</b><span>{a}</span></div>' for a, v in counts.items()) + "</div>",
            unsafe_allow_html=True)
        sc_all = setups_frame(ctx, df)
        n_top = int(sc_all.symbol.nunique()) if not sc_all.empty else 0
        tabs = st.tabs([f"🏆 Top setups ({n_top})", f"⚡ Live triggers ({int(df.cat_live.sum())})", f"✦ Pro setups ({int(df.cat_pro.sum())})",
                        f"Swing ({int(df.cat_swing.sum())})", f"Intraday ({int(df.cat_intraday.sum())})",
                        f"Breakouts ({int(df.cat_breakout.sum())})", f"Unusual volume ({int(df.cat_volume.sum())})",
                        f"Next session ({int(df.cat_next.sum())})", f"Bearish ({int(df.cat_bear.sum())})",
                        "Opportunity map", f"All ({len(df)})"])
        with tabs[0]:
            top_setups_tab(ctx, df, sc_all)
        tabs = tabs[1:]
        with tabs[0]:
            st.caption("BUY signals whose LIVE price is inside the buy zone or has traded above the confirmation "
                       "trigger right now. Check the chart, then place the order yourself.")
            radar_table(df[df.cat_live], ctx, "mz_t_live")
        with tabs[1]:
            st.caption("Pro verdict BUY / STRONG BUY: technical rating positive and a setup active now, with its "
                       "replay on this symbol's own history (T1 before stop, after costs).")
            radar_table(df[df.cat_pro].assign(_s=lambda x: x.pro_rating.fillna(0) + x.pro_best_avg_r.fillna(0)),
                        ctx, "mz_t_pro", sort="_s", cols=PRO_COLS)
        with tabs[2]:
            st.caption("Engine Buy/Strong buy with a valid plan. Size capped at your risk budget (PKR 500 on PSX) "
                       "including costs.")
            radar_table(df[df.cat_swing], ctx, "mz_t_sw")
        with tabs[3]:
            st.caption("Day-trade setups from the intraday planner (odds measured on this symbol's own history).")
            radar_table(df[df.cat_intraday], ctx, "mz_t_in")
        with tabs[4]:
            radar_table(df[df.cat_breakout], ctx, "mz_t_br", sort="rel_volume")
        with tabs[5]:
            radar_table(df[df.cat_volume], ctx, "mz_t_vo", sort="rel_volume")
        with tabs[6]:
            st.caption("Close to a trigger (score building, or within 3% of resistance), or a Buy waiting for a "
                       "fresh trigger. Set alerts here for the next session.")
            radar_table(df[df.cat_next], ctx, "mz_t_nx")
        with tabs[7]:
            st.caption("Exit/avoid signals. Long-only: exit if held, otherwise avoid.")
            radar_table(df[df.cat_bear], ctx, "mz_t_be", sort="score")
        with tabs[8]:
            st.plotly_chart(opportunity_map(df, ctx.T), width="stretch", key="mz_omap")
            st.caption("Upper-right = strong score on heavy volume. Bubble size = 20-bar traded value.")
        with tabs[9]:
            radar_table(df, ctx, "mz_t_all")
            st.download_button("Download radar CSV", df.drop(columns=[c for c in df if c.startswith("cat_")]
                                                              + [c for c in ("held_back_by",) if c in df]).to_csv(index=False),
                               file_name=f"mizan_radar_{ctx.mkt.key}.csv", mime="text/csv", key="mz_rdl")
        if w.failed:
            with st.expander(f"{len(w.failed)} symbols with no data"):
                st.write(", ".join(f"{k} ({v})" for k, v in sorted(w.failed.items())))
    _body()


# ============================================================================
# Command center
# ============================================================================
def chart_panel(ctx: Ctx) -> None:
    T = ctx.T
    tfs = ["Daily"] + (["1h", "15m", "5m"] if ctx.is_crypto else ["Intraday (today, 5-min)"])
    c1, c2, c3, c4 = st.columns([1.1, 2.6, 1, 0.9])
    tf = c1.selectbox("Timeframe", tfs, key="mz_tf")
    ov = c2.multiselect("Overlays", ["EMA 9", "EMA 20", "EMA 50", "EMA 200", "Bollinger", "VWAP", "Supertrend",
                                     "Confluence zones", "Volume profile"],
                        default=["EMA 20", "EMA 50", "EMA 200", "Bollinger", "Supertrend"], key="mz_ov")
    bars = c3.select_slider("Bars", [60, 120, 180, 250, 400], value=180, key="mz_bars")
    live_on = c4.toggle("Live", value=True, key="mz_chart_live",
                        help="Redraw with today's forming candle / newest intraday candles every 30 s.")
    rep = pro_report(ctx) if ("Confluence zones" in ov or "Volume profile" in ov) else None

    @live_fragment(30 if live_on else None)
    def _chart():
        intraday = tf != "Daily"
        status, forming = "", False
        try:
            if not intraday:
                frame = ctx.d.copy()
                if "live_bar" in ctx.raw.attrs:
                    status = badge(f"LIVE · daily history + today's candle ({ctx.raw.attrs['live_bar'].get('source', 'live')})"
                                   " · levels follow the live price", "live")
                else:
                    status = badge(f"{'EOD' if not ctx.is_crypto else 'DAILY'} · {ctx.raw.attrs.get('source', '')}",
                                   "delayed" if not ctx.is_crypto else "cached")
                fb = forming_bar(ctx) if live_on else None
                if fb:
                    frame = pd.concat([frame, pd.DataFrame([{k: fb[k] for k in
                                                             ("date", "open", "high", "low", "close", "volume")}])],
                                      ignore_index=True)
                    forming = True
                    status += " " + badge(f"LIVE · today's forming candle ({fb['source']}) · not used for signals",
                                          "live")
            elif ctx.is_crypto:
                frame = data.crypto_intraday(ctx.symbol, tf)
                status = badge(f"LIVE · Binance {tf} completed candles · fetched "
                               f"{ago(cache_time(('crypto_intra', data.crypto_base(ctx.symbol), tf, 1000)))}", "live")
            else:
                import psx_plotly_charts
                ticks = data.psx_intraday(ctx.symbol)
                frame = psx_plotly_charts.ticks_to_ohlcv(ticks, "5-minute").rename(columns={"timestamp": "date"})
                status = badge("PSX intraday ticks · today only", "live" if board.market_open("psx") else "delayed")
            if frame is None or frame.empty:
                raise ValueError("no candles")
        except Exception as e:
            st.markdown(badge(f"UNAVAILABLE · {tf} data ({type(e).__name__})", "unavailable"), unsafe_allow_html=True)
            st.caption("Falling back to daily bars.")
            frame, intraday, forming = ctx.d.copy(), False, False
        ind = indicators(frame, intraday)
        if not intraday:
            sc = ctx.d[["date", "score"]].assign(date=lambda x: pd.to_datetime(x.date))
            ind = ind.assign(date=pd.to_datetime(ind.date)).merge(sc, on="date", how="left")
        view = ind.tail(bars).reset_index(drop=True)
        st.markdown(status, unsafe_allow_html=True)
        fig = pro_chart(view, T, intraday=intraday, overlays=ov, plan=ctx.plan if not intraday else None,
                        levels=ctx.levels if not intraday and "Confluence zones" not in ov else (),
                        zones=(rep.zones if rep and rep.ok and "Confluence zones" in ov and not intraday else ()),
                        vp=(rep.vp if rep and rep.ok and "Volume profile" in ov and not intraday else None),
                        psx=not ctx.is_crypto, title=f"{ctx.symbol} · {tf}", forming=forming)
        st.plotly_chart(fig, width="stretch", key="mz_pro_chart",
                        config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False,
                                "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
        r = view.iloc[-1]
        chips = [("RSI 14", f"{r.rsi_:.1f}" if np.isfinite(_f(r.rsi_)) else "—"),
                 ("MACD hist", f"{r.hist_:+.4g}"),
                 ("EMA stack", "bullish" if r.e9 > r.e20 > r.e50 else "bearish" if r.e9 < r.e20 < r.e50 else "mixed"),
                 ("vs EMA 200", f"{(r.close / r.e200 - 1) * 100:+.1f}%" if np.isfinite(_f(r.e200)) else "—"),
                 ("BB position", f"{(r.close - r.bbl) / (r.bbu - r.bbl) * 100:.0f}%"
                  if np.isfinite(_f(r.bbu)) and r.bbu > r.bbl else "—"),
                 ("Rel volume", f"{r.rvol:.1f}×" if np.isfinite(_f(r.rvol)) else "—"),
                 ("Supertrend", "up" if _f(r.get("st_dir"), 0) > 0 else "down" if _f(r.get("st_dir"), 0) < 0 else "—"),
                 ("ADX", f"{ctx.snap.get('adx') or 0:.0f}"), ("Breakout", ctx.brk.status),
                 ("Candle", ctx.snap.get("candle") or "none")]
        st.markdown('<div class="mz-chips">' + "".join(f"<div><span>{a}</span><b>{b}</b></div>" for a, b in chips)
                    + "</div>", unsafe_allow_html=True)
        if forming:
            st.caption("Chips include today's forming candle (they move until the close). The Mizan score, signal "
                       "and plan use completed bars only.")
    _chart()


def pro_snapshot(ctx: Ctx) -> None:
    """Compact Pro card for the command center: rating, verdict, best setup."""
    rep = pro_report(ctx)
    st.markdown("**Pro snapshot**")
    if not rep.ok:
        st.caption(rep.msg)
        return
    T = ctx.T
    tone = VERDICT_TONE.get(rep.verdict, "wait")
    st.markdown(f'<div class="mz-act {tone if tone != "hold" else "hold"}"><div><span class="mz-sub">'
                f'Rating: <b>{rep.overall.label}</b> · MAs {rep.ma.label} · oscillators {rep.osc.label}</span>'
                f'<span class="mz-sub">' + " · ".join(f"{t.name} {t.trend}" for t in rep.tfs) +
                f'</span></div><b>{rep.verdict}</b></div>', unsafe_allow_html=True)
    b = rep.best
    if b is None:
        act = [s for s in rep.setups if s.status != "OFF"]
        st.caption("No setup is active with a non-losing history right now. "
                   + (f"Recently fired: {', '.join(s.name for s in act[:3])}." if act else
                      "Watch the Pro analysis tab for the triggers to set alerts on."))
    else:
        st.markdown('<div class="mz-levels">' + "".join(f'<div><span>{a}</span><b>{v}</b></div>' for a, v in [
            ("Best setup", f"{b.name} · {b.status}"),
            (b.entry_type, px(b.entry)), ("Stop-loss", f"{px(b.stop)} ({(b.stop / b.entry - 1) * 100:+.1f}%)"),
            ("T1 / T2 / T3", f"{px(b.t1)} / {px(b.t2)} / {px(b.t3)}"),
            ("R:R to T1 / T2", f"{b.rr1:.2f} / {b.rr2:.2f}"),
            ("History", f"{b.stats.n} cases · T1 first {b.stats.win:.0f}% · avg {b.stats.avg_r:+.2f}R"
             if b.stats.n else "no past cases"),
        ]) + "</div>", unsafe_allow_html=True)
        st.caption(b.stats.verdict + ". Full detail in ✦ Pro analysis.")
    _ = T


# ----------------------------------------------------------------------------
# Top setups (setups.py): every planner's BUY plans, scored 0-100, live status, sector cap
# ----------------------------------------------------------------------------
TS_FILTERS = ("All", "New", "Ready now", "Swing", "Pro", "Day", "Quick")


def _sectors(ctx: Ctx) -> dict:
    if ctx.is_crypto:
        return {}
    try:
        return data.background(("psx_sectors_bg",), 24 * 3600, data.psx_sectors) or {}
    except Exception:
        return {}


SETUP_LIVE_MAX = 15          # most setup symbols fetched one by one when the bulk board misses them


def _fill_setup_live(ctx: Ctx, df: pd.DataFrame) -> pd.DataFrame:
    """Make sure the symbols that can appear in Top setups have a CURRENT price.

    The radar's bulk feed (PSX trading board / Binance ticker list) is one request for every symbol; when
    it fails, is blocked from this server or keeps serving a frozen copy, every setup card used to show
    "No live price" (or an old price under a LIVE badge). Here the setup symbols that are missing or
    frozen are fetched one by one through the same chain the cockpit uses (PSX intraday ticks → board →
    screener; Binance → Coinbase), strongest first and at most SETUP_LIVE_MAX of them."""
    if df.empty:
        return df
    cand = setups.candidates(df, ctx.mkt.cost_per_side)
    if cand.empty:
        return df
    lp = pd.to_numeric(df.get("live_price"), errors="coerce")
    stale = df.get("live_stale", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    bad = set(df.symbol[lp.isna() | stale])
    order = (cand.assign(_s=pd.to_numeric(cand.get("score"), errors="coerce").fillna(0))
             .sort_values("_s", ascending=False).symbol.drop_duplicates())
    need = [s for s in order if s in bad][:SETUP_LIVE_MAX]
    if not need:
        return df
    lv = _bulk_live(ctx, need, fallback=need)
    d = _apply_live(df.copy(), lv, only=set(need))
    d["live_state"] = [live_state(p, a, b, ba, s_, t1, t2, ch)[0] if np.isfinite(_f(p)) else ""
                       for p, a, b, ba, s_, t1, t2, ch in zip(d.live_price, d.zone_lo, d.zone_hi, d.buy_above,
                                                               d.stop, d.t1, d.t2, d.max_chase)]
    return d


def setups_frame(ctx: Ctx, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Scored setup candidates from the radar rows (enriched with live prices)."""
    df = enrich(_radar_frame(ctx), ctx, live=True) if df is None else df
    if df.empty:
        return pd.DataFrame()
    if not ctx.is_crypto and "shariah" not in df:
        try:
            known = data.shariah_set()
            df = df.assign(shariah=[data.shariah_label(x, known) for x in df.symbol])
        except Exception:
            pass
    try:
        df = _fill_setup_live(ctx, df)
        return setups.build(df, ctx.mkt.key, ctx.mkt.cost_per_side)
    except Exception as e:                       # never break the dashboard over the ranking
        st.caption(f"Top setups unavailable: {type(e).__name__}")
        return pd.DataFrame()


def _breadth_line(radar: pd.DataFrame) -> str:
    b = setups.breadth(radar)
    if not b:
        return ""
    tone = {"Strong": "buy", "Healthy": "buy", "Weak": "wait", "Risk-off": "sell"}.get(b["mood"], "")
    bits = [f"{b['adv']}▲ {b['dec']}▼"]
    if np.isfinite(_f(b["above50"])):
        bits.append(f"{b['above50']:.0f}% > 50d")
    if np.isfinite(_f(b["above200"])):
        bits.append(f"{b['above200']:.0f}% > 200d")
    bits.append(f"{b['buys']} BUY of {b['n']}")
    return (f'<div class="mz-breadth"><span class="mz-pill {tone}">MARKET {b["mood"].upper()}</span>'
            f'<small>{" · ".join(bits)}</small></div>')


def _ts_track(r) -> str:
    stop, e, t1, t2 = _f(r.p_stop), _f(r.p_entry), _f(r.p_t1), _f(r.p_t2)
    top_ = t2 if np.isfinite(t2) and t2 > t1 else t1
    span = top_ - stop
    if not (span > 0):
        return ""
    pos = lambda x: min(100.0, max(0.0, (x - stop) / span * 100))     # noqa: E731
    marks = f'<i style="left:{pos(e):.1f}%"></i><i class="t" style="left:{pos(t1):.1f}%"></i>'
    if top_ != t1:
        marks += f'<i class="t" style="left:{pos(top_):.1f}%"></i>'
    lp = _f(r.live_price)
    if np.isfinite(lp):
        marks += f'<b style="left:{pos(lp):.1f}%"></b>'
    lab = (f'<div class="mz-track-l"><span>SL {px(stop)}</span><span>Entry {px(e)}</span><span>T1 {px(t1)}</span>'
           + (f'<span>T2 {px(top_)}</span>' if top_ != t1 else "") + "</div>")
    return f'<div class="mz-track">{marks}</div>{lab}'


def _ts_card(r, cur: str, compact: bool = True) -> str:
    st_ = str(r.status)
    tone = setups.STATUS_TONE.get(st_, "")
    lp, ch = _f(r.live_price), _f(getattr(r, "live_chg", np.nan))
    lt = _f(getattr(r, "live_t", np.nan))
    frozen = bool(getattr(r, "live_stale", False) is True)
    live = (("Last" if frozen else "Live") + f" <b>{px(lp)}</b>"
            + (f' <em class="{"up" if ch >= 0 else "dn"}">{ch:+.2f}%</em>' if np.isfinite(ch) else "")
            + (f" · {pkt(lt)}" if np.isfinite(lt) and lt > 0 else "") + (" · STALE" if frozen else "")
            if np.isfinite(lp) else "No live price")
    te = _f(r.to_entry_pct)
    sub = []
    age = _f(getattr(r, "age", np.nan))
    if bool(getattr(r, "fresh", False)):
        sub.append("NEW today" if age == 0 else "NEW (yesterday)")
    elif np.isfinite(age) and str(r.source) == "Swing":
        mv = _f(getattr(r, "moved_pct", np.nan))
        sub.append(f"BUY for {int(age)} days" + (f", {mv:+.1f}% since" if np.isfinite(mv) else ""))
    if st_ in ("WAITING", "NEAR ENTRY") and np.isfinite(te):
        sub.append(f"{te:.1f}% below trigger")
    if np.isfinite(_f(r.open_r)):
        sub.append(f"open {r.open_r:+.2f}R")
    if np.isfinite(_f(r.vol_pace)):
        sub.append(f"vol pace {r.vol_pace:.1f}×")
    if np.isfinite(_f(r.range_pos)):
        sub.append(f"{r.range_pos * 100:.0f}% of day range")
    win, need, n = _f(r.p_win), _f(r.p_needs), int(_f(r.p_n, 0))
    edge = (f"{win:.0f}/{need:.0f}%" if np.isfinite(win) and np.isfinite(need) and n else "—")
    sec = str(getattr(r, "sector", "") or "")
    g = str(r.grade_q)
    stats = [("Entry", px(r.p_entry)), ("Stop", f"{px(r.p_stop)} ({(r.p_stop / r.p_entry - 1) * 100:+.1f}%)"),
             ("T1", f"{px(r.p_t1)} ({(r.p_t1 / r.p_entry - 1) * 100:+.1f}%)"), ("R:R", f"{_f(r.p_rr):.2f}"),
             ("Tested / needs", edge + (f" ·{n}" if n else ""))]
    why = "".join(f"<i>{w}</i>" for w in (r.why or [])[:4 if compact else 8])
    warn = "".join(f'<i class="w">⚠ {w}</i>' for w in (r.warnings or [])[:2 if compact else 6])
    return (f'<div class="mz-ts {tone}"><div class="mz-ts-h"><div><b>{r.symbol}</b>'
            f'<span>{r.source} · {r.setup}{" · " + sec if sec else ""}</span></div>'
            f'<div class="mz-ts-q g{g.replace("+", "p")}"><em>{g}</em><b>{r.quality:.0f}</b></div></div>'
            f'<div class="mz-ts-s"><span class="mz-pill {tone}">{st_}</span><small>{live}'
            f'{" · " + " · ".join(sub) if sub else ""}</small></div>'
            f'{_ts_track(r)}'
            f'<div class="mz-ts-g">' + "".join(f"<div><span>{a}</span><b>{v}</b></div>" for a, v in stats) + "</div>"
            f'<div class="mz-ts-w">{why}{warn}</div></div>')


def _ts_breakdown(r) -> str:
    rows = []
    for k, w in setups.WEIGHTS.items():
        v = _f(getattr(r, f"q_{k}", np.nan), 0)
        rows.append(f'<div><span>{k.title()}</span><i><u style="width:{v * 100:.0f}%"></u></i>'
                    f'<b>{v * w:.1f}/{w}</b></div>')
    return '<div class="mz-qbar">' + "".join(rows) + "</div>"


def top_setups(ctx: Ctx) -> None:
    @live_fragment(_poll(ctx, ctx.live_every if ctx.live_every <= 15 else 30))
    def _top():
        radar = enrich(_radar_frame(ctx), ctx, live=True)
        head = st.empty()                        # filled once we know how fresh the shown prices are
        head.markdown("**Top setups now** " + badge("LOADING", "neutral"), unsafe_allow_html=True)
        if radar.empty:
            head.markdown("**Top setups now** " + badge("WAITING FOR RADAR DATA", "unavailable"),
                          unsafe_allow_html=True)
            st.caption("The radar is scanning in the background; setups appear here as symbols are analysed.")
            return
        st.markdown(_breadth_line(radar), unsafe_allow_html=True)
        f = st.segmented_control("Show", TS_FILTERS, default="All", key="mz_ts_f", label_visibility="collapsed") or "All"
        sc = setups_frame(ctx, radar)
        best = setups.top(sc, k=30, per_sector=2, sources=(f,) if f in setups.SOURCES else setups.MAIN_SOURCES,
                          ready_only=f == "Ready now", new_only=f == "New",
                          sectors=_sectors(ctx)) if not sc.empty else pd.DataFrame()
        # v4.18: with locked plans the list is often empty (a signal that already hit T1 or its stop is not a BUY);
        # the badge then reports the radar's own live prices instead of "NO LIVE PRICES".
        txt, tone = live_freshness(best if not best.empty else sc if not sc.empty else radar)
        head.markdown("**Top setups now** " + badge(txt, tone), unsafe_allow_html=True)
        gone = []
        if f == "All":                           # v4.7: a plan that leaves the list says why (lifecycle.py)
            try:
                gone = lifecycle.update(best, radar, sc, ctx.mkt.key)
            except Exception:
                gone = []
        if gone:
            with st.expander(f"Left the list in the last {lifecycle.KEEP_DAYS} days ({len(gone)})",
                             expanded=any(g.get("reason") in ("STOP HIT", "PLAN CANCELLED") for g in gone[:3])):
                for g in gone[:10]:
                    st.markdown("- " + lifecycle.line(g))
        if best.empty:
            st.caption("No BUY setups match right now. Waiting is a position too."
                       if f == "All" else "No NEW signals today: new ones appear after the daily close."
                       if f == "New" else f"No '{f}' setups right now.")
            return
        per_tier = 5                             # v4.10: up to 5 cards per group, so older valid BUYs stay visible
        for tier, grp in best.groupby("tier", sort=True) if "tier" in best else [(1, best)]:
            if len(grp) == 0:
                continue
            title = setups.TIER_TITLE.get(int(tier), "")
            st.markdown(f"**{title}** ({len(grp)})")
            st.markdown("".join(_ts_card(r, ctx.cur) for r in grp.head(per_tier).itertuples()),
                        unsafe_allow_html=True)
        st.caption(f"Quality 0-100 ranks the plan (edge, trend, R:R, volume, live timing, room, agreement); it is "
                   f"not a win chance. {len(sc)} plans on {sc.symbol.nunique()} symbols scored · "
                   f"live every {ctx.live_every if ctx.live_every <= 15 else 30} s. Full list: Opportunity radar → 🏆.")
    _top()


def top_setups_tab(ctx: Ctx, radar: pd.DataFrame, sc: pd.DataFrame | None = None) -> None:
    """Radar tab: the full ranked list with controls, a table and detail cards with Watch buttons."""
    c = st.columns([1.2, 1, 1, 1, 1])
    srcs = c[0].multiselect("Planners", list(setups.SOURCES), default=list(setups.MAIN_SOURCES), key="mz_ts_src",
                            help="Quick (small-profit plans for pump coins) is not in the default list: pick it here, "
                                 "or use the Quick button on the dashboard.")
    min_q = c[1].slider("Min quality", 0, 90, 50, 5, key="mz_ts_minq")
    per_sec = c[2].number_input("Max per sector", 0, 10, 2, key="mz_ts_sec", disabled=ctx.is_crypto,
                                help="0 = no cap. Stocks in one sector move together: two cement stocks are close "
                                     "to one bigger bet.")
    k = c[3].number_input("Show top", 3, 50, 15, key="mz_ts_k")
    ready = c[4].toggle("Ready now only", key="mz_ts_ready", help="Triggered, in the buy zone, or within "
                        f"{setups.NEAR_PCT}% of the trigger.")
    c2 = st.columns(2)
    new_only = c2[0].toggle("New signals only", key="mz_ts_new", help="Signals that started on the last completed "
                            "candle or the one before.")
    show_late = c2[1].toggle("Show 'already moved'", value=True, key="mz_ts_late", help="BUY signals whose price "
                             f"already ran {setups.LATE_ATR:g}+ daily ATRs since they started (late entries). They are "
                             "listed last.")
    sc = setups_frame(ctx, radar) if sc is None else sc
    if sc.empty:
        st.caption("No BUY plans in the analysed symbols yet.")
        return
    best = setups.top(sc, k=int(k), per_sector=int(per_sec), sources=srcs or setups.MAIN_SOURCES, min_quality=min_q,
                      ready_only=ready, sectors=_sectors(ctx), new_only=new_only, include_late=show_late)
    st.markdown(_breadth_line(radar), unsafe_allow_html=True)
    txt, tone = live_freshness(best if not best.empty else sc)
    st.markdown("Prices " + badge(txt, tone), unsafe_allow_html=True)
    if best.empty:
        st.caption("Nothing passes these filters. Lower the minimum quality or include more planners.")
        return
    cols = {"symbol": "Symbol", "grade_q": "Grade", "quality": "Quality", "status": "Live status", "source": "Planner",
            "setup": "Setup", "sector": "Sector", "live_price": "Live", "live_chg": "Live %", "to_entry_pct": "To entry %",
            "p_entry": "Entry", "p_stop": "Stop", "p_t1": "T1", "p_rr": "R:R", "p_win": "T1-first %",
            "p_needs": "Needs %", "p_n": "Cases", "agree": "Agree", "vol_pace": "Vol pace", "open_r": "Open R",
            "age": "Signal age (days)", "moved_pct": "Moved since signal %", "tier": "Group (0 new, 1 older, 2 moved)"}
    show = best[[c_ for c_ in cols if c_ in best]].rename(columns=cols)
    st.dataframe(show, hide_index=True, width="stretch", key="mz_ts_tbl", height=min(38 + 35 * len(show), 520),
                 column_config={
                     "Quality": st.column_config.ProgressColumn("Quality", min_value=0, max_value=100, format="%.0f"),
                     "Live %": st.column_config.NumberColumn(format="%+.2f%%"),
                     "To entry %": st.column_config.NumberColumn(format="%+.2f%%"),
                     "T1-first %": st.column_config.NumberColumn(format="%.0f%%"),
                     "Needs %": st.column_config.NumberColumn(format="%.0f%%"),
                     "R:R": st.column_config.NumberColumn(format="%.2f"),
                     "Vol pace": st.column_config.NumberColumn(format="%.1f×"),
                     "Open R": st.column_config.NumberColumn(format="%+.2f"),
                     "Agree": st.column_config.NumberColumn(format="%d/3"),
                     **{x: st.column_config.NumberColumn(format="%.4g") for x in ("Live", "Entry", "Stop", "T1")}})
    st.markdown("**Detail: top 6**")
    grid = st.columns(2)
    for i, r in enumerate(best.head(6).itertuples()):
        with grid[i % 2]:
            with st.container(border=True):
                st.markdown(_ts_card(r, ctx.cur, compact=False) + _ts_breakdown(r), unsafe_allow_html=True)
                sz = _size_for(ctx, r.p_entry, r.p_stop, r.p_t1)
                b1, b2 = st.columns(2)
                if b1.button("🔔 Watch T1 / stop", key=f"mz_ts_w_{r.symbol}_{r.source}", width="stretch",
                             disabled=ctx.alerts_mgr is None):
                    _add_watch(ctx, r.p_entry, r.p_t1, r.p_stop, getattr(sz, "qty", 0), "pro",
                               f"{r.source}: {r.setup}", sym=r.symbol)
                b2.caption(f"Size at your risk: {getattr(sz, 'qty', 0):,.6g} · risk "
                           f"{money(getattr(sz, 'actual_risk', np.nan), ctx.cur)}")
    csv = best.drop(columns=[c_ for c_ in best if c_.startswith("cat_")], errors="ignore")
    st.download_button("Download top setups CSV", csv.to_csv(index=False), file_name=f"mizan_top_setups_{ctx.mkt.key}.csv",
                       mime="text/csv", key="mz_ts_dl")
    st.caption("Status uses the LIVE price; plans use completed daily bars only. Hit / needs = how often T1 came "
               "before the stop on this symbol's own history vs the win rate this plan needs to break even after "
               "costs. 'Not replayed' plans get a neutral edge score, never a bonus.")


def headline_pulse(ctx: Ctx) -> None:
    tbl = ctx.news_tbl.get("company") if ctx.news_tbl else None
    st.markdown("**Headline pulse**")
    if ctx.news_loading:
        st.caption("Headlines are downloading in the background; they appear on the next refresh.")
        return
    if tbl is None or tbl.empty:
        st.caption("No recent company headlines (or news is switched off in the sidebar).")
        return
    tone_cls = {"positive": "up", "negative": "dn"}
    out = []
    for r in tbl.head(5).itertuples():
        sent = str(getattr(r, "sentiment", "neutral")).lower()
        when = getattr(r, "published", None)
        when_s = pd.Timestamp(when).strftime("%d %b %H:%M") if when is not None and not pd.isna(when) else ""
        out.append(f'<div class="mz-news"><i class="{tone_cls.get(sent, "")}">{sent.title()}</i>'
                   f'<a href="{getattr(r, "link", "#")}" target="_blank">{getattr(r, "title", "")}</a>'
                   f'<small>{getattr(r, "source", "")} · {when_s}</small></div>')
    st.markdown("".join(out), unsafe_allow_html=True)
    st.caption("Sentiment = keyword rule, not a prediction. Full list in Analysis → News.")


def command_center(ctx: Ctx) -> None:
    # Start the background radar FIRST (never blocks the page): the heatmap and top setups read from it
    w = _worker(ctx)
    if w.on:
        w.ensure_running()
    kpi_strip(ctx)
    left, right = st.columns([2.35, 1], gap="medium")
    with left:
        with st.container(border=True):
            chart_panel(ctx)
    with right:
        cockpit(ctx)
        with st.container(border=True):
            pro_snapshot(ctx)
    a, b = st.columns([1.5, 1], gap="medium")
    with a:
        with st.container(border=True):
            market_pulse(ctx)
    with b:
        with st.container(border=True):
            top_setups(ctx)
        if ctx.is_crypto:
            with st.container(border=True):
                premove_panel(ctx)
        with st.container(border=True):
            headline_pulse(ctx)


# ============================================================================
# Pre-move watchlist (crypto, v4.2): coins loading up BEFORE a move
# ============================================================================
PM_FILTERS = ("Ready + breaking out", "All loading")


def _pm_alert_fn(ctx: Ctx, min_score: float):
    """Background phone alerts while the app runs (READY / BREAKING OUT, each coin once)."""
    mgr = ctx.alerts_mgr
    ch = getattr(mgr, "channels", None)
    if ch is None or not ch.active():
        return None
    import alerts

    def send(new: pd.DataFrame):
        rows = new[new.score >= min_score]
        if len(rows):
            alerts.send(ch, "\n".join(premove.alert_text(rows)), call=False,
                        title=f"Mizan pre-move: {len(rows)} coin{'s' if len(rows) != 1 else ''}",
                        priority=4, tags=["rocket"])
    return send


def premove_watcher() -> premove.Watcher:
    return premove.watcher(tickers_fn=data.crypto_tickers_mini, allowed_fn=data.binance_spot_usdt,
                           bars_fn=lambda s_: data.crypto_intraday(s_, premove.INTERVAL, premove.BARS),
                           sentiment_fn=sentiment.feed)


def _pm_live(rows: pd.DataFrame) -> pd.DataFrame:
    """Live price, 24 h change and distance to the breakout level from ONE Binance ticker request."""
    d = rows.copy()
    d["live_price"], d["live_chg"] = np.nan, np.nan
    try:
        t = data.crypto_tickers_mini()
        d["live_price"] = [float(t.loc[s_, "lastPrice"]) if s_ in t.index else np.nan for s_ in d.symbol]
        o = [float(t.loc[s_, "openPrice"]) if s_ in t.index else np.nan for s_ in d.symbol]
        d["live_chg"] = (d.live_price / pd.Series(o, index=d.index) - 1) * 100
    except Exception:
        pass
    lp = d.live_price.fillna(d.price)
    d["to_brk_live"] = (d.breakout / lp - 1) * 100
    d["live_status"] = np.where(lp < d.invalid, "FAILED",
                                np.where((lp > d.breakout) & (d.status != "BREAKING OUT"), "CROSSING NOW", d.status))
    return d


def _pm_card(r) -> str:
    st_ = str(r.live_status)
    tone = premove.STATUS_TONE.get(st_, "buy" if st_ == "CROSSING NOW" else "")
    g = setups.grade_for(r.score)
    lp, ch = _f(r.live_price), _f(r.live_chg)
    live = (f"Live <b>{px(lp)}</b>" + (f' <em class="{"up" if ch >= 0 else "dn"}">{ch:+.2f}% 24h</em>'
                                        if np.isfinite(ch) else "")) if np.isfinite(lp) else f"Last close {px(r.price)}"
    tb = _f(r.to_brk_live)
    sub = (f"{tb:.1f}% to breakout" if tb > 0 else f"{-tb:.1f}% above breakout") if np.isfinite(tb) else ""
    inv_pct = (r.invalid / (lp if np.isfinite(lp) else r.price) - 1) * 100
    stats = [("Breakout", px(r.breakout)), ("Wrong below", f"{px(r.invalid)} ({inv_pct:+.1f}%)"),
             ("Checks", f"{int(r.checks)}/4"),
             ("1h vol", f"{_f(r.rel_vol):.1f}×" if np.isfinite(_f(r.rel_vol)) else "—"),
             ("Squeeze", f"{int(r.squeeze_bars)}h" if r.squeeze_bars else "off")]
    why = "".join(f"<i>{w}</i>" for w in list(r.why)[:6])
    warn = "".join(f'<i class="w">⚠ {w}</i>' for w in list(r.warn)[:2])
    head = "1h · " + " · ".join(x for x in (f"base {_f(r.base_width):.1f}%" if np.isfinite(_f(r.base_width)) else "",
                                             "news" if r.sent_points else "") if x)
    return (f'<div class="mz-ts {tone}"><div class="mz-ts-h"><div><b>{r.symbol}</b><span>{head}</span></div>'
            f'<div class="mz-ts-q g{g.replace("+", "p")}"><em>{g}</em><b>{r.score:.0f}</b></div></div>'
            f'<div class="mz-ts-s"><span class="mz-pill {tone}">{st_}</span><small>{live}'
            f'{" · " + sub if sub else ""}</small></div>'
            f'<div class="mz-ts-g">' + "".join(f"<div><span>{a}</span><b>{v}</b></div>" for a, v in stats) + "</div>"
            f'<div class="mz-ts-w">{why}{warn}</div></div>')


def premove_panel(ctx: Ctx) -> None:
    @live_fragment(30)
    def _pm():
        w = premove_watcher()
        head = st.empty()
        c = st.columns([1.6, 1, 1])
        f = c[0].segmented_control("Pre-move filter", PM_FILTERS, default=PM_FILTERS[0], key="mz_pm_f",
                                   label_visibility="collapsed") or PM_FILTERS[0]
        min_s = float(st.session_state.get("mz_pm_min", 55))
        phone = c[2].toggle("Phone alerts", key="mz_pm_phone",
                            help="While the app is running: send each coin to your phone once when it turns READY or "
                                 "BREAKING OUT (score at or above the minimum). For alerts when the app is closed, "
                                 "switch on the 'Pre-move alerts' GitHub workflow (DEPLOY.md).")
        w.on_new = _pm_alert_fn(ctx, min_s) if phone else None
        if c[1].button("↻ Rescan", key="mz_pm_scan", disabled=w.running, width="stretch"):
            w.poke()
        with w.lock:
            rows, at = w.rows.copy(), w.at
        if w.running and rows.empty:
            i, n = w.progress
            head.markdown("**Pre-move watchlist** " + badge(f"SCANNING {i}/{n or '…'}", "neutral"),
                          unsafe_allow_html=True)
            st.caption("Checking every Binance spot USDT coin on 1-hour candles (first scan takes a minute or two).")
            return
        if rows.empty:
            head.markdown("**Pre-move watchlist** " + badge("NO DATA", "unavailable"), unsafe_allow_html=True)
            st.caption(f"Scan failed: {w.err}" if w.err else "Waiting for the first scan.")
            return
        txt = f"1h · {w.scanned} coins · {ago(at)}" + (" · rescanning" if w.running else "")
        head.markdown("**Pre-move watchlist** " + badge(txt, "live" if time.time() - at < 2 * premove.REFRESH_S
                                                           else "delayed"), unsafe_allow_html=True)
        ok = premove.shown(rows, min_s)
        if f == PM_FILTERS[0]:
            ok = ok[ok.status.isin(["READY", "BREAKING OUT"])]
        counts = rows.status.value_counts()
        st.caption(" · ".join(f"{counts.get(k, 0)} {k.lower()}" for k in ("BREAKING OUT", "READY", "LOADING"))
                   + f" · {int(counts.get('MISSED', 0))} already moved (skipped)")
        if ok.empty:
            st.caption("No coin is ready right now. Switch to 'All loading' to see the ones still building.")
        else:
            d = _pm_live(ok.head(6))
            st.markdown("".join(_pm_card(r) for r in d.itertuples()), unsafe_allow_html=True)
        with st.expander("Full list, settings and sources"):
            st.slider("Minimum Loading score", 30, 90, 55, 5, key="mz_pm_min")
            full = premove.shown(rows)
            if not full.empty:
                t = _pm_live(full)
                tbl = t[["symbol", "live_status", "score", "checks", "live_price", "breakout", "invalid",
                         "to_brk_live", "rel_vol", "squeeze_bars", "base_width", "live_chg"]].copy()
                tbl["why"] = [", ".join(x) for x in t.why]
                st.dataframe(tbl.rename(columns={
                    "symbol": "Coin", "live_status": "Status", "score": "Loading", "checks": "Checks",
                    "live_price": "Live", "breakout": "Breakout", "invalid": "Wrong below",
                    "to_brk_live": "To breakout %", "rel_vol": "1h vol ×", "squeeze_bars": "Squeeze h",
                    "base_width": "Base %", "live_chg": "24h %", "why": "Why"}),
                    hide_index=True, width="stretch")
            src = "Binance announcements + CoinGecko trending"
            st.caption(f"Sentiment: {src}" + (" · " + "; ".join(w.sent_errors) if w.sent_errors
                                              else " · both reachable" if w.sentiment_fn else " · off"))
        st.caption("EARLY WATCH, NOT A BACKTESTED SIGNAL. Coins already up more than "
                   f"{premove.MAX_24H_MOVE:.0f}% in 24 h are skipped on purpose. Most listed coins won't move much: "
                   "wait for the breakout, size small, exit below 'Wrong below'.")
    _pm()


# ============================================================================
# Pro analysis view
# ============================================================================
def _rating_table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Indicator", "Value", "Action"])


def pro_view(ctx: Ctx) -> None:
    T = ctx.T
    rep = pro_report(ctx)
    if not rep.ok:
        st.info(rep.msg)
        return
    d = rep.d
    r = d.iloc[-1]
    held = _held(ctx)
    tone = VERDICT_TONE.get(rep.verdict, "wait")
    st.markdown(
        f'<div class="mz-act {tone}"><div><span class="mz-sym">{ctx.symbol} · Pro analysis</span>'
        f'<span class="mz-sub">{" · ".join(rep.verdict_why)}</span></div><b>{rep.verdict}</b></div>',
        unsafe_allow_html=True)
    st.caption("Built from completed daily bars" + (" (+ 1h / 15m for the timeframe table)" if ctx.is_crypto else "")
               + f" up to {pd.Timestamp(r.date):%d %b %Y}. " + ("You hold this symbol: SELL means exit. " if held else "")
               + "Long only: AVOID/SELL never means short.")

    # Ratings + live
    g = st.columns([1, 1, 1, 1.25])
    for col, (title, rt) in zip(g, (("Overall rating", rep.overall), ("Moving averages", rep.ma),
                                    ("Oscillators", rep.osc))):
        with col:
            st.plotly_chart(gauge(rt.value if np.isfinite(rt.value) else 0, T, rng=(-1, 1), fmt="+.2f", height=165,
                                  title=f"{title}: {rt.label}"), width="stretch",
                            config={"displayModeBar": False}, key=f"mz_pg_{title}")
            st.caption(f"{rt.buy} buy · {rt.neutral} neutral · {rt.sell} sell")
    with g[3]:
        with st.container(border=True):
            st.markdown("**Live vs best setup**")
            b = rep.best or (rep.setups[0] if rep.setups else None)

            @live_fragment(ctx.live_every)
            def _lv():
                lv = live_quote(ctx)
                p = _f(lv.get("price"))
                if b is None:
                    st.caption("No setup to track.")
                    return
                lab, tn = live_state(p, np.nan, np.nan, b.entry if b.entry_type == "Buy stop" else np.nan, b.stop,
                                     b.t1, b.t2)
                if b.entry_type != "Buy stop" and np.isfinite(p) and b.stop < p < b.t1:
                    lab, tn = "AT ENTRY PRICE AREA", "buy"
                st.markdown(f'<div class="mz-live"><div><span class="mz-dot"></span><b>'
                            f'{px(p) if np.isfinite(p) else "—"}</b><small>{lv.get("source", "no live price")}'
                            f'</small></div><span class="mz-pill {tn}">{lab}</span></div>', unsafe_allow_html=True)
                st.caption(f"Tracking: {b.name} · {b.entry_type} {px(b.entry)} · stop {px(b.stop)} · "
                           f"T1 {px(b.t1)}. Expected daily range ±{px(r.atr)} "
                           f"({r.atr_pct:.1f}%). Refresh {ctx.live_every}s.")
            _lv()

    # Multi-timeframe
    st.markdown("##### Multi-timeframe trend")
    tf_html = "".join(
        f'<div class="mz-tf {"buy" if t.trend == "Up" else "sell" if t.trend == "Down" else "wait"}">'
        f'<span>{t.name}</span><b>{t.trend}</b><small>{t.label} ({t.rating:+.2f})</small><em>{t.detail}</em></div>'
        for t in rep.tfs)
    st.markdown(f'<div class="mz-tfs">{tf_html}</div>', unsafe_allow_html=True)
    ups = sum(t.trend == "Up" for t in rep.tfs)
    st.caption(f"{ups} of {len(rep.tfs)} timeframes up. Trade in the direction of the higher timeframe: a daily "
               "buy against a weekly downtrend is a counter-trend trade (smaller size, quicker exit).")

    # Best setup and all setups
    st.markdown("##### Trade setups (entry, stop-loss, targets) — replayed on this symbol's history")
    best = rep.best
    cA, cB = st.columns([1.1, 1.6], gap="medium")
    with cA:
        with st.container(border=True):
            if best is None:
                st.markdown("**No active setup worth taking right now.**")
                st.caption("None of the eight setups fired in the last 3 bars with a non-losing history and a "
                           "reward:risk of at least 1. The table shows each setup's levels so you can set alerts.")
            else:
                size = _size_for(ctx, best.entry, best.stop, best.t1)
                st.markdown(f'<div class="mz-act buy"><div><span class="mz-sym">{best.name}</span>'
                            f'<span class="mz-sub">{best.family} · {best.status} · {best.stats.verdict}</span></div>'
                            f'<b>SETUP</b></div>', unsafe_allow_html=True)
                rows = [(best.entry_type, px(best.entry)),
                        ("Stop-loss", f"{px(best.stop)} ({(best.stop / best.entry - 1) * 100:+.1f}%)"),
                        ("Stop basis", best.stop_basis),
                        ("Target 1 (sell ½)", f"{px(best.t1)} (+{(best.t1 / best.entry - 1) * 100:.1f}%)"),
                        ("Target 2", f"{px(best.t2)} (+{(best.t2 / best.entry - 1) * 100:.1f}%)"),
                        ("Target 3 / runner", f"{px(best.t3)} (+{(best.t3 / best.entry - 1) * 100:.1f}%)"),
                        ("R:R after costs (T1 / T2)", f"{best.rr1:.2f} / {best.rr2:.2f}"),
                        ("Quantity (your risk budget)", f"{size.qty:,.6g} {ctx.mkt.unit}" if size.qty else size.reason),
                        ("Risk if stopped", money(size.actual_risk, ctx.cur, 0 if ctx.cur == "PKR" else 2)),
                        ("Time stop", f"{best.hold_bars} bars"),
                        ("History on this symbol", f"{best.stats.n} cases · T1 first {best.stats.win:.0f}% "
                                                   f"(needs {best.stats.breakeven:.0f}%) · avg {best.stats.avg_r:+.2f}R · "
                                                   f"PF {best.stats.pf:.2f}" if best.stats.n else "none")]
                st.markdown('<div class="mz-levels">' + "".join(f'<div><span>{a}</span><b>{v}</b></div>'
                                                                for a, v in rows) + "</div>", unsafe_allow_html=True)
                st.markdown(f'<div class="mz-note"><b>Why:</b> {best.why}<br><b>Exit:</b> {best.exit_rule}</div>',
                            unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3)
                if b1.button("Log to journal", key="mz_pro_log", disabled=not size.qty, width="stretch"):
                    book = _book()
                    portfolio.add_trade(book, ctx.mkt.key, ctx.symbol, size.qty, best.entry, best.stop, best.t1,
                                        fees=size.fees_est / 2, style="Swing", note=f"Pro setup: {best.name}")
                    _save(book)
                    st.toast("Logged to your journal")
                if ctx.alerts_mgr is not None and b2.button("Alert T1 / stop", key="mz_pro_watch", width="stretch"):
                    _add_watch(ctx, best.entry, best.t1, best.stop, size.qty, "swing", f"Pro: {best.name}")
                if ctx.is_crypto and b3.button("To desk", key="mz_pro_desk", disabled=not size.qty, width="stretch"):
                    st.session_state.update(mz_t_qty=float(size.qty), mz_t_price=float(best.entry),
                                            mz_t_pair=f"{data.crypto_base(ctx.symbol)}USDT")
                    st.toast("Ticket pre-filled: open the Execution desk tab")
    with cB:
        tbl = pd.DataFrame([dict(Setup=s.name, Status=s.status, Entry=s.entry, Stop=s.stop, T1=s.t1,
                                 T2=s.t2, RR=s.rr1, Cases=s.stats.n, Win=s.stats.win, AvgR=s.stats.avg_r,
                                 PF=s.stats.pf if np.isfinite(_f(s.stats.pf)) else np.nan, Verdict=s.stats.verdict)
                            for s in rep.setups])
        st.dataframe(tbl, hide_index=True, width="stretch", height=300, column_config={
            "RR": st.column_config.NumberColumn("R:R T1", format="%.2f"),
            "Win": st.column_config.NumberColumn("T1 first %", format="%.0f%%"),
            "AvgR": st.column_config.NumberColumn("Avg R", format="%+.2f"),
            "PF": st.column_config.NumberColumn("Profit factor", format="%.2f"),
            **{k: st.column_config.NumberColumn(format="%.4g") for k in ("Entry", "Stop", "T1", "T2")}})
        st.caption("Replay rules: signal on bar i, act on bar i+1 (buy-stop entries only if price trades through), "
                   "first touch of stop or T1 decides; a bar touching both counts as a loss; costs both ways; one "
                   f"trade at a time; time stop. Under {pro.MIN_CASES} cases = too few to judge.")
        with st.expander("What each setup looks for"):
            for k, (nm, fam, why, ex) in pro.SETUP_INFO.items():
                st.markdown(f"**{nm}** ({fam}) — {why} *Exit:* {ex}")

    # Entry / stop / exit menus
    e1, e2, e3 = st.columns(3, gap="medium")
    with e1:
        with st.container(border=True):
            st.markdown("**Entry options**")
            st.markdown('<div class="mz-levels">' + "".join(
                f'<div title="{x["how"]}"><span>{x["style"]}</span><b>{px(x["price"])}</b></div>'
                for x in rep.entries) + "</div>", unsafe_allow_html=True)
            for x in rep.entries:
                st.caption(f"**{x['style']}:** {x['how']}")
    with e2:
        with st.container(border=True):
            st.markdown("**Stop-loss options**")
            if rep.stop_pick:
                p = rep.stop_pick
                st.markdown(f'<div class="mz-note"><b>Recommended: {p["method"]} at {px(p["price"])}</b> '
                            f'({p["dist_pct"]:.1f}% · {p["atr_mult"]:.1f} ATR). {p["why"]}</div>',
                            unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([dict(Method=z["method"], Price=z["price"], Dist=z["dist_pct"], ATR=z["atr_mult"],
                                            OK="✓" if z["ok"] else "") for z in rep.stops]),
                         hide_index=True, width="stretch", height=38 + 35 * max(1, len(rep.stops)), column_config={
                    "Price": st.column_config.NumberColumn(format="%.4g"),
                    "Dist": st.column_config.NumberColumn("Below price", format="%.1f%%"),
                    "ATR": st.column_config.NumberColumn("ATRs", format="%.1f"),
                    "OK": st.column_config.TextColumn("1-3 ATR")})
            st.caption("Never move a stop down. Once T1 is hit, move it to entry (break-even).")
    with e3:
        with st.container(border=True):
            st.markdown("**Exit checklist (for holders)**")
            n_ex = sum(1 for _, t, _ in rep.exits if t)
            st.markdown('<div class="mz-checks one">' + "".join(
                f'<div class="{"fail" if t else "pass"}" title="{det}"><i>{"✕" if t else "✓"}</i>{rule} '
                f'<small>{det}</small></div>' for rule, t, det in rep.exits) + "</div>", unsafe_allow_html=True)
            st.caption(f"✓ = not triggered, ✕ = triggered. {n_ex} warning(s) now. One warning = tighten the stop; three or more, or a close below "
                       "EMA 50 / the chandelier = exit.")
            st.markdown('<div class="mz-levels">' + "".join(f'<div><span>{a}</span><b>{v}</b></div>' for a, v in [
                ("Chandelier trail", px(r.chandelier)), ("Supertrend trail", px(r.st_line) if r.st_dir > 0 else "—"),
                ("Parabolic SAR", px(r.psar)), ("EMA 21 / EMA 50", f"{px(r.ema21)} / {px(r.ema50)}")]) + "</div>",
                unsafe_allow_html=True)

    # Levels
    st.markdown("##### Key levels")
    l1, l2 = st.columns([1.5, 1], gap="medium")
    with l1:
        b = rep.best
        plan_like = None
        if b is not None:
            plan_like = engine.Plan(b.name, b.entry, (b.entry, b.entry), b.stop, b.stop_basis, b.t1, b.t2, b.t1,
                                    b.entry - b.stop, 0, 0, 0, False, [])
            plan_like.target3 = b.t3
        chart_d = indicators(d[["date", "open", "high", "low", "close", "volume"]], False)
        chart_d = chart_d.assign(score=np.nan).tail(160).reset_index(drop=True)
        fig = pro_chart(chart_d, T, title=f"{ctx.symbol} · confluence zones, volume profile"
                        + (f", {b.name}" if b else ""), overlays=["EMA 20", "EMA 50", "Supertrend"],
                        plan=plan_like, zones=sorted(rep.zones, key=lambda z: -z.score)[:6], vp=rep.vp,
                        show_signals=False, psx=not ctx.is_crypto, height=640)
        st.plotly_chart(fig, width="stretch", key="mz_pro_levels",
                        config={"displayModeBar": True, "scrollZoom": True, "displaylogo": False})
    with l2:
        zt = pd.DataFrame([dict(Zone=f"{px(z.low)} – {px(z.high)}", Kind=z.kind, Strength=z.score,
                                Tools=", ".join(z.members[:5]), Dist=(z.mid / float(r.close) - 1) * 100)
                           for z in sorted(rep.zones, key=lambda z: abs(z.mid - float(r.close)))[:12]])
        st.markdown("**Confluence zones** (nearest first)")
        if not zt.empty:
            st.dataframe(zt, hide_index=True, width="stretch", height=300, column_config={
                "Dist": st.column_config.NumberColumn("From price", format="%+.1f%%"),
                "Strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=max(6, int(zt.Strength.max())),
                                                            format="%d")})
        pv = rep.piv_daily.get("Classic", {})
        pw = rep.piv_weekly.get("Classic", {})
        pf = rep.piv_daily.get("Fibonacci", {})
        pc = rep.piv_daily.get("Camarilla", {})
        lv = pd.DataFrame({"Level": list(pv)}).assign(
            **{"Daily classic": [pv[k] for k in pv], "Daily Fibonacci": [pf.get(k, np.nan) for k in pv],
               "Weekly classic": [pw.get(k, np.nan) for k in pv]})
        st.markdown("**Pivot points** (for the next session)")
        st.dataframe(lv, hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format="%.4g")
                                    for k in ("Daily classic", "Daily Fibonacci", "Weekly classic")})
        st.caption("Camarilla: " + " · ".join(f"{k} {px(v)}" for k, v in pc.items()))
        if rep.fib:
            st.markdown(f"**Fibonacci** of the last 120-bar swing ({rep.fib['direction']}: "
                        f"{px(rep.fib['low'])} → {px(rep.fib['high'])})")
            st.markdown('<div class="mz-levels">' + "".join(
                f'<div><span>{k}</span><b>{px(v)}</b></div>' for k, v in {**rep.fib["retrace"], **rep.fib["ext"]}.items())
                + "</div>", unsafe_allow_html=True)
        if rep.vp:
            st.caption(f"Volume profile ({rep.vp['lookback']} bars): POC {px(rep.vp['poc'])} · value area "
                       f"{px(rep.vp['val'])} – {px(rep.vp['vah'])}")

    with st.expander(f"All {len(rep.overall.rows)} indicators (BUY / NEUTRAL / SELL votes)"):
        c1, c2 = st.columns(2)
        c1.markdown(f"**Moving averages & trend** · {rep.ma.label}")
        c1.dataframe(_rating_table(rep.ma.rows), hide_index=True, width="stretch")
        c2.markdown(f"**Oscillators & volume** · {rep.osc.label}")
        c2.dataframe(_rating_table(rep.osc.rows), hide_index=True, width="stretch")
        st.caption("Each indicator votes with the usual trading-terminal rules (e.g. price above a moving average = "
                   "BUY; RSI below 30 and rising = BUY; above 70 and falling = SELL). Rating = (buys − sells) ÷ votes, "
                   "averaged over the two groups. Above +0.5 strong buy, +0.1 buy, −0.1 sell, −0.5 strong sell.")
        extra = [("ATR 14", f"{px(r.atr)} ({r.atr_pct:.2f}%)"), ("ADX", f"{_f(r.adx):.0f}"),
                 ("RSI 2", f"{_f(r.rsi2):.0f}"), ("Squeeze", "ON (coiling)" if r.squeeze_on else "off"),
                 ("Ichimoku cloud", f"{px(r.cloud_bot)} – {px(r.cloud_top)}"), ("Heikin Ashi", "bullish" if r.ha_bull
                                                                                 else "bearish"),
                 ("52-week range", f"{px(r.lo_52w)} – {px(r.hi_52w)}"), ("Rel volume", f"{_f(r.rvol):.2f}×")]
        st.markdown('<div class="mz-chips">' + "".join(f"<div><span>{a}</span><b>{b_}</b></div>" for a, b_ in extra)
                    + "</div>", unsafe_allow_html=True)
    st.caption("Decision support, not financial advice. A replayed edge is evidence from the past, not a promise; "
               "small samples are labelled as such. Size every trade so the stop costs no more than your risk budget.")


# ============================================================================
# Portfolio & risk
# ============================================================================
def portfolio_view(ctx: Ctx) -> None:
    T = ctx.T
    book = _book()
    s = book["settings"]
    with st.expander("Capital, FX and risk limits", expanded=False):
        c = st.columns(5)
        s["psx_capital"] = c[0].number_input("PSX capital (PKR)", 0.0, value=float(s["psx_capital"]), step=10_000.0)
        s["crypto_capital"] = c[1].number_input("Crypto capital (USDT)", 0.0, value=float(s["crypto_capital"]),
                                                step=50.0)
        rate = c[2].number_input("USDT → PKR rate (you enter)", 0.0, value=float(s["usdt_pkr"]), step=0.5,
                                 help="Used only for the combined PKR total. Mizan never guesses an exchange rate.")
        if rate != s["usdt_pkr"]:
            s["usdt_pkr"], s["usdt_pkr_set_at"] = rate, time.time()
        s["max_risk_pct"] = c[3].number_input("Max risk / trade %", 0.1, 5.0, float(s["max_risk_pct"]), 0.1)
        s["max_daily_loss_pct"] = c[4].number_input("Daily loss limit %", 0.5, 10.0,
                                                    float(s["max_daily_loss_pct"]), 0.5)
        st.caption(f"PSX risk per trade = min({s['max_risk_pct']}% × capital, PKR 500) = "
                   f"PKR {min(s['psx_capital'] * s['max_risk_pct'] / 100, 500):,.0f}. "
                   + (f"FX rate set {ago(s['usdt_pkr_set_at'])}." if s["usdt_pkr"] else "No FX rate set."))
        if st.button("Save settings", key="mz_save_set"):
            _save(book)
            st.toast("Saved")

    t_hold, t_journal, t_perf, t_meezan = st.tabs(["Holdings", "Trade journal", "Performance & risk",
                                                  "Meezan / statement import"])
    with t_hold:
        val = _valuation(book)
        if val.empty:
            st.info("No holdings yet. Add PSX positions below, import a Meezan statement, or sync Binance.")
        else:
            show = val.assign(source=val.source.map(portfolio.SOURCES),
                              price_time=[pkt(x, "%d %b %H:%M") if np.isfinite(_f(x)) else "—"
                                          for x in val.price_time])
            st.dataframe(show[["market", "symbol", "qty", "avg_cost", "price", "value", "upnl", "upnl_pct",
                               "currency", "source", "price_source", "price_time"]],
                         hide_index=True, width="stretch",
                         column_config={"upnl_pct": st.column_config.NumberColumn("uP&L %", format="%+.2f%%"),
                                        "upnl": st.column_config.NumberColumn("uP&L", format="%+,.2f"),
                                        "value": st.column_config.NumberColumn(format="%,.2f"),
                                        "avg_cost": st.column_config.NumberColumn(format="%.6g"),
                                        "price": st.column_config.NumberColumn(format="%.6g")})
            g1, g2 = st.columns(2)
            v = val.dropna(subset=["value"])
            if not v.empty:
                rate = _f(s["usdt_pkr"], 0)
                if rate:
                    v = v.assign(value_pkr=np.where(v.currency == "USDT", v.value * rate, v.value))
                    by_m = v.groupby("market").value_pkr.sum()
                    fig = go.Figure(go.Pie(labels=[{"psx": "PSX", "crypto": "Crypto"}[k] for k in by_m.index],
                                           values=by_m.values, hole=0.62, sort=False,
                                           marker=dict(colors=[T["C1"], T["GOLD"]], line=dict(color=T["INK"], width=2)),
                                           textinfo="label+percent"))
                    _layout(fig, T, 280, legend=False)
                    fig.update_layout(title=dict(text=f"Exposure by market (PKR at {rate:,.2f})", x=0))
                    g1.plotly_chart(fig, width="stretch", key="mz_exp_m")
                else:
                    g1.info("Set a USDT → PKR rate to compare PSX and crypto exposure on one scale.")
                top = v.sort_values("value", ascending=False).head(12)
                fig2 = go.Figure(go.Bar(x=top.value, y=top.symbol + " · " + top.currency, orientation="h",
                                        marker=dict(color=np.where(top.upnl.fillna(0) >= 0, T["BUY"], T["SELL"]),
                                                    cornerradius=4),
                                        hovertemplate="%{y}: %{x:,.2f}<extra></extra>"))
                _layout(fig2, T, 280, legend=False)
                fig2.update_layout(title=dict(text="Largest positions (own currency; colour = P&L sign)", x=0))
                fig2.update_yaxes(autorange="reversed", side="left")
                g2.plotly_chart(fig2, width="stretch", key="mz_exp_s")
            rm = st.selectbox("Remove a manual holding", ["—"] + [f"{h['symbol']} ({h['market']}, {h['id']})"
                                                               for h in book["holdings"]], key="mz_rm")
            if rm != "—" and st.button("Remove", key="mz_rm_b"):
                portfolio.remove_holding(book, rm.split(", ")[-1].rstrip(")"))
                _save(book)
                st.rerun()
        with st.form("mz_add_hold", clear_on_submit=True):
            st.markdown("**Add a holding (manual)**")
            c = st.columns([1, 1.2, 1, 1, 1.5])
            m = c[0].selectbox("Market", ["psx", "crypto"], format_func=lambda k: {"psx": "PSX", "crypto": "Crypto"}[k])
            sym = c[1].text_input("Symbol", placeholder="MEBL / BTC")
            q = c[2].number_input("Quantity", 0.0, step=1.0, format="%.6f")
            ac = c[3].number_input("Avg cost", 0.0, step=0.01, format="%.6f")
            note = c[4].text_input("Note", placeholder="optional")
            if st.form_submit_button("Add holding"):
                try:
                    portfolio.add_holding(book, m, sym, q, ac, "manual", note)
                    _save(book)
                    st.success(f"Added {sym.upper()}")
                except ValueError as e:
                    st.error(str(e))
        binance_sync(ctx)

    with t_journal:
        journal(ctx, book)
    with t_perf:
        performance(ctx, book)
    with t_meezan:
        meezan_panel(book)


def binance_sync(ctx: Ctx) -> None:
    st.markdown("**Binance balances (broker-confirmed)**")
    mode = st.radio("Account", ["Testnet", "Live (read-only view)"], horizontal=True, key="mz_sync_mode")
    live = mode.startswith("Live")
    k, sct = (ctx.env("BINANCE_API_KEY"), ctx.env("BINANCE_API_SECRET")) if live else \
        (ctx.env("BINANCE_TESTNET_API_KEY"), ctx.env("BINANCE_TESTNET_API_SECRET"))
    if not (k and sct):
        st.caption(f"No {'live' if live else 'testnet'} API keys in secrets. Balances can't be synced; "
                   "add crypto holdings manually instead.")
        return
    if st.button("Sync balances now", key="mz_sync"):
        import binance_spot
        try:
            acct = binance_spot.account(k, sct, live=live)
            prices = {}
            try:
                t = pd.DataFrame(binance_spot.ticker_24h(live=live))
                t = t[t.symbol.str.endswith("USDT")]
                prices = dict(zip(t.symbol.str[:-4], pd.to_numeric(t.lastPrice, errors="coerce")))
            except Exception:
                pass
            rows = portfolio.binance_holdings(acct.get("balances", []), prices)
            st.session_state["mz_binance_rows"] = rows
            st.session_state["mz_binance_at"] = time.time()
            st.success(f"Synced {len(rows)} balances from Binance {'LIVE' if live else 'TESTNET'}. "
                       "Kept for this session only; never written to disk.")
        except Exception as e:
            st.error(f"Sync failed: {e}")
    if st.session_state.get("mz_binance_rows"):
        st.caption(f"Last sync {ago(st.session_state.get('mz_binance_at', 0))}.")


def journal(ctx: Ctx, book: dict) -> None:
    tr = portfolio.trades_frame(book)
    with st.form("mz_add_trade", clear_on_submit=False):
        st.markdown("**Log a trade you placed** (prefilled from the current plan)")
        c = st.columns(7)
        m = c[0].selectbox("Market", ["psx", "crypto"], index=1 if ctx.is_crypto else 0,
                           format_func=lambda k: {"psx": "PSX", "crypto": "Crypto"}[k])
        sym = c[1].text_input("Symbol", value=ctx.symbol)
        q = c[2].number_input("Qty", 0.0, value=float(ctx.plan.units or 0), format="%.6f")
        e = c[3].number_input("Entry", 0.0, value=float(ctx.plan.entry), format="%.6f")
        sl = c[4].number_input("Stop", 0.0, value=float(ctx.plan.stop), format="%.6f")
        tg = c[5].number_input("Target", 0.0, value=float(ctx.plan.target1), format="%.6f")
        fe = c[6].number_input("Fees", 0.0, value=0.0, format="%.4f")
        c2 = st.columns([1, 3])
        style = c2[0].selectbox("Style", ["Swing", "Intraday", "Scalp"])
        note = c2[1].text_input("Note / reason")
        if st.form_submit_button("Add to journal"):
            try:
                portfolio.add_trade(book, m, sym, q, e, sl, tg, fe, style=style, note=note)
                _save(book)
                st.success("Logged.")
                st.rerun()
            except ValueError as err:
                st.error(str(err))
    op = tr[tr.status == "open"]
    st.markdown(f"**Open trades ({len(op)})**")
    if len(op):
        st.dataframe(op[["id", "market", "symbol", "style", "qty", "entry", "stop", "target", "risk", "opened",
                         "note"]], hide_index=True, width="stretch")
        c = st.columns([2, 1, 1, 1])
        pick = c[0].selectbox("Close trade", op.id + " · " + op.symbol, key="mz_close_pick")
        xp = c[1].number_input("Exit price", 0.0, format="%.6f", key="mz_close_px")
        xf = c[2].number_input("Exit fees", 0.0, format="%.4f", key="mz_close_fee")
        if c[3].button("Close", key="mz_close_b", width="stretch"):
            try:
                portfolio.close_trade(book, pick.split(" · ")[0], xp, xf)
                _save(book)
                st.rerun()
            except (ValueError, KeyError) as err:
                st.error(str(err))
    cl = tr[tr.status == "closed"]
    st.markdown(f"**Closed trades ({len(cl)})**")
    if len(cl):
        st.dataframe(cl[["symbol", "market", "style", "qty", "entry", "exit", "fees", "pnl", "r_multiple", "opened",
                         "closed", "note"]].sort_values("closed", ascending=False), hide_index=True, width="stretch",
                     column_config={"pnl": st.column_config.NumberColumn("P&L", format="%+,.2f"),
                                    "r_multiple": st.column_config.NumberColumn("R", format="%+.2f")})
    c = st.columns(3)
    c[0].download_button("Export journal (JSON)", json.dumps(book, indent=1, default=str),
                         file_name="mizan_portfolio.json", mime="application/json", key="mz_exp_j")
    c[1].download_button("Export trades (CSV)", tr.to_csv(index=False), file_name="mizan_trades.csv",
                         mime="text/csv", key="mz_exp_c")
    up = c[2].file_uploader("Import a saved JSON", type=["json"], key="mz_imp")
    if up is not None and st.button("Replace portfolio with this file", key="mz_imp_b"):
        try:
            new = json.load(up)
            assert isinstance(new.get("trades", []), list) and isinstance(new.get("holdings", []), list)
            book.clear()
            book.update(portfolio.empty_book())
            book["settings"].update(new.get("settings") or {})
            book["holdings"], book["trades"] = new.get("holdings", []), new.get("trades", [])
            _save(book)
            st.rerun()
        except Exception as err:
            st.error(f"Not a Mizan portfolio file ({type(err).__name__}).")
    sel = st.selectbox("Delete a trade", ["—"] + list(tr.id + " · " + tr.symbol), key="mz_del")
    if sel != "—" and st.button("Delete", key="mz_del_b"):
        portfolio.delete_trade(book, sel.split(" · ")[0])
        _save(book)
        st.rerun()


def performance(ctx: Ctx, book: dict) -> None:
    T = ctx.T
    s = book["settings"]
    tr = portfolio.trades_frame(book)
    for mk, cap, cur in (("psx", s["psx_capital"], "PKR"), ("crypto", s["crypto_capital"], "USDT")):
        stt, curve = portfolio.stats(tr, mk, cap)
        st.markdown(f"#### {'PSX' if mk == 'psx' else 'Crypto'} · {cur}")
        if stt.closed == 0 and stt.open == 0:
            st.caption("No trades in the journal for this market yet.")
            continue
        m = st.columns(7)
        m[0].metric("Realised", money(stt.realized, cur))
        m[1].metric("Win rate", f"{stt.win_rate:.0f}%" if np.isfinite(stt.win_rate) else "—", f"{stt.closed} closed",
                    delta_color="off")
        m[2].metric("Avg R", f"{stt.avg_r:+.2f}" if np.isfinite(stt.avg_r) else "—")
        m[3].metric("Profit factor", f"{stt.profit_factor:.2f}" if np.isfinite(stt.profit_factor) else
                    ("∞" if stt.profit_factor == np.inf else "—"))
        m[4].metric("Expectancy / trade", money(stt.expectancy, cur))
        m[5].metric("Max drawdown", f"{stt.max_dd_pct:.1f}%", money(stt.max_dd, cur), delta_color="off")
        m[6].metric("Open risk", money(stt.open_risk, cur),
                    f"{stt.open_risk / cap * 100:.2f}% of capital" if cap else None, delta_color="off")
        if len(curve) > 1:
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.04)
            fig.add_trace(go.Scatter(x=curve.date, y=curve.equity, name="Equity", line=dict(color=T["C1"], width=2)), 1, 1)
            fig.add_trace(go.Bar(x=curve.date[1:], y=curve.pnl[1:], name="Daily P&L",
                                 marker=dict(color=np.where(curve.pnl[1:] >= 0, T["BUY"], T["SELL"]), cornerradius=3)),
                          2, 1)
            _layout(fig, T, 360)
            fig.update_yaxes(title_text=f"Equity ({cur})", row=1, col=1)
            fig.update_yaxes(title_text="Daily P&L", row=2, col=1)
            st.plotly_chart(fig, width="stretch", key=f"mz_eq_{mk}")
        # Daily loss guard
        today = pd.Timestamp.now(tz=PKT).date()
        if len(curve):
            td = curve[curve.date == today].pnl.sum()
            lim = cap * s["max_daily_loss_pct"] / 100
            if lim and td <= -lim:
                st.error(f"Daily loss limit hit: {money(td, cur)} today vs limit {money(-lim, cur)}. "
                         "Stop trading for today.")
            elif lim:
                st.progress(min(1.0, max(0.0, -td / lim)), text=f"Today's loss vs daily limit: {money(min(td, 0), cur)}"
                                                                f" of {money(lim, cur)}")


def meezan_panel(book: dict) -> None:
    st.markdown("#### Meezan integration")
    st.markdown(
        "**What is supported:** tracking. Meezan Bank / Al Meezan Investments and Meezan-linked brokerage "
        "accounts don't publish a verified public trading or portfolio API that Mizan could connect to, so "
        "Mizan does **not** log in to Meezan, read your account, or place orders there. Orders stay with you "
        "in your broker's own app.\n\n"
        "**How to track:** export your holdings statement (CSV or Excel) from your broker/CDC account and "
        "import it here, or add positions manually. Imported rows are labelled *Meezan statement import "
        "(not broker-confirmed)* everywhere in the dashboard.")
    up = st.file_uploader("Holdings statement (CSV / XLSX)", type=["csv", "xlsx", "xls"], key="mz_meezan")
    if up is None:
        return
    try:
        raw = pd.read_csv(up) if up.name.lower().endswith(".csv") else pd.read_excel(up)
        parsed = portfolio.parse_statement(raw)
    except Exception as e:
        st.error(f"Couldn't read the statement: {e}")
        return
    st.dataframe(parsed, hide_index=True, width="stretch")
    missing_cost = parsed.avg_cost.isna().sum()
    if missing_cost:
        st.warning(f"{missing_cost} rows have no average cost: they'll be valued but show no P&L until you edit them.")
    replace = st.checkbox("Replace previous statement imports", value=True, key="mz_meezan_rep")
    if st.button(f"Import {len(parsed)} PSX holdings", type="primary", key="mz_meezan_b"):
        if replace:
            book["holdings"] = [h for h in book["holdings"] if h.get("source") != "meezan-statement"]
        n = 0
        for r in parsed.itertuples():
            try:
                portfolio.add_holding(book, "psx", r.symbol, r.qty, r.avg_cost if np.isfinite(_f(r.avg_cost)) else 1e-9,
                                      "meezan-statement", "imported " + pd.Timestamp.now(tz=PKT).strftime("%d %b %Y"))
                if not np.isfinite(_f(r.avg_cost)):
                    book["holdings"][-1]["avg_cost"] = float("nan")
                n += 1
            except ValueError:
                continue
        _save(book)
        st.success(f"Imported {n} holdings.")


# ============================================================================
# Execution desk (Binance Spot)
# ============================================================================
def execution_desk(ctx: Ctx) -> None:
    import binance_spot as bs
    T = ctx.T
    st.markdown("#### Binance Spot execution desk")
    st.caption("Spot only: no futures, margin, borrowing or withdrawals. Every order needs your explicit "
               "confirmation. A stop-loss shown in Mizan is NOT placed on the exchange unless you place it.")
    live_flag = str(ctx.env("BINANCE_LIVE_TRADING") or "").strip().lower() in ("1", "true", "yes")
    c = st.columns([1, 1, 2])
    want_live = c[0].toggle("Live account", value=False, key="mz_x_live")
    live = bool(want_live and live_flag)
    if want_live and not live_flag:
        c[2].error("Live trading is locked. Set BINANCE_LIVE_TRADING=true in secrets after testnet testing.")
    k, sct = (ctx.env("BINANCE_API_KEY"), ctx.env("BINANCE_API_SECRET")) if live else \
        (ctx.env("BINANCE_TESTNET_API_KEY"), ctx.env("BINANCE_TESTNET_API_SECRET"))
    env_name = "LIVE" if live else "TESTNET"
    st.markdown(badge(f"ENDPOINT · {env_name} · {'api.binance.com' if live else 'testnet.binance.vision'}",
                      "warn" if live else "live") + " " +
                badge("KEYS LOADED" if k and sct else "NO KEYS FOR THIS MODE", "live" if k and sct else "unavailable"),
                unsafe_allow_html=True)
    if live and k and sct and st.button("Check live key permissions", key="mz_x_perm"):
        try:
            r = bs.key_restrictions(k, sct)
            bad = [n for n in ("enableWithdrawals", "enableMargin", "enableFutures", "enableInternalTransfer")
                   if r.get(n)]
            if bad:
                st.error("This key has permissions Mizan never needs: " + ", ".join(bad) +
                         ". Create a new key with Spot trading only and IP restriction.")
            else:
                st.success("Key is Spot-only (no withdrawals, margin or futures). "
                           + ("IP-restricted." if r.get("ipRestrict") else "Consider adding an IP restriction."))
        except Exception as e:
            st.warning(f"Couldn't read key permissions: {e}")

    default_pair = st.session_state.get("mz_t_pair") or (f"{data.crypto_base(ctx.symbol)}USDT" if ctx.is_crypto
                                                          else "BTCUSDT")
    t1, t2, t3, t4 = st.columns([1.2, 1, 1, 1])
    pair = t1.text_input("Pair", value=default_pair, key="mz_x_pair").upper().replace("/", "").strip()
    side = t2.segmented_control("Side", ["BUY", "SELL"], default="BUY", key="mz_x_side") or "BUY"
    otype = t3.segmented_control("Type", ["LIMIT", "MARKET"], default="LIMIT", key="mz_x_type") or "LIMIT"
    rules, last = None, np.nan
    try:
        rules = data.cached(("mz_rules", pair, live), 3600, lambda: bs.symbol_rules(pair, live=live))
        last = data.cached(("mz_last", pair, live), 5, lambda: bs.ticker_price(pair, live=live))
        t4.metric("Last price", f"{last:,.8g}", help="Binance ticker, refreshed every 5 s on interaction")
    except Exception as e:
        t4.markdown(badge("RULES/PRICE UNAVAILABLE", "unavailable"), unsafe_allow_html=True)
        st.caption(f"Couldn't load {pair} rules or price from Binance ({type(e).__name__}). Check the pair name; Binance blocks some regions and cloud hosts.")
    if rules:
        f = rules["filters"]
        lot, pf, nf = f.get("LOT_SIZE", {}), f.get("PRICE_FILTER", {}), f.get("NOTIONAL") or f.get("MIN_NOTIONAL") or {}
        st.caption(f"Filters · tick {pf.get('tickSize')} · step {lot.get('stepSize')} · min qty {lot.get('minQty')} · "
                   f"min notional {nf.get('minNotional')} {rules['quoteAsset']}")

    # Sizing helper
    with st.expander("Size from risk (entry, stop, capital)", expanded=bool(st.session_state.get("mz_t_qty"))):
        s1, s2, s3, s4 = st.columns(4)
        cap = s1.number_input("Capital (USDT)", 0.0, value=float(_book()["settings"]["crypto_capital"] or
                                                                 (ctx.account if ctx.is_crypto else 1000.0)))
        rp = s2.number_input("Risk %", 0.1, 5.0, float(ctx.risk_pct), 0.1)
        en = s3.number_input("Entry", 0.0, value=float(st.session_state.get("mz_t_price") or (last if np.isfinite(last)
                                                                                                else 0.0)), format="%.8f")
        sl = s4.number_input("Stop", 0.0, value=float(ctx.plan.stop if ctx.is_crypto else en * 0.97), format="%.8f")
        step = float((rules or {}).get("filters", {}).get("LOT_SIZE", {}).get("stepSize", 1e-8)) if rules else 1e-8
        mn = float(((rules or {}).get("filters", {}).get("NOTIONAL") or {}).get("minNotional", 0) or 0) if rules else 0.0
        z = portfolio.position_size(cap, rp, en, sl, np.nan, 0.001, 100, fractional=True, step=step, min_notional=mn)
        st.markdown(f"Quantity **{z.qty:.8g}** · value **{z.position_value:,.2f} USDT** · risk if stopped "
                    f"**{z.actual_risk:,.2f} USDT** (0.1% fee/side assumed) {z.reason}")
        if st.button("Use this quantity", key="mz_x_use", disabled=not z.qty):
            st.session_state["mz_t_qty"], st.session_state["mz_t_price"] = float(z.qty), float(en)
            st.rerun()

    o1, o2 = st.columns(2)
    price = qty = quote = None
    if otype == "LIMIT":
        price = o1.number_input("Limit price", 0.0, value=float(st.session_state.get("mz_t_price") or
                                                                 (last if np.isfinite(last) else 0.0)),
                                format="%.8f", key="mz_x_price")
        qty = o2.number_input("Quantity", 0.0, value=float(st.session_state.get("mz_t_qty") or 0.0), format="%.8f",
                              key="mz_x_qty")
    elif side == "BUY":
        mode = o1.radio("Market buy by", ["USDT to spend", "Quantity"], horizontal=True, key="mz_x_mb")
        if mode == "USDT to spend":
            quote = o2.number_input("USDT to spend", 0.0, value=25.0, step=5.0, key="mz_x_quote")
        else:
            qty = o2.number_input("Quantity", 0.0, value=float(st.session_state.get("mz_t_qty") or 0.0),
                                  format="%.8f", key="mz_x_qty2")
    else:
        qty = o2.number_input("Quantity to sell", 0.0, value=float(st.session_state.get("mz_t_qty") or 0.0),
                              format="%.8f", key="mz_x_qty3")

    params, err = None, ""
    if rules:
        try:
            params = bs.validate_order(rules, side, otype, qty or None, price or None, quote or None,
                                       last if np.isfinite(last) else None)
        except bs.BinanceSpotError as e:
            err = str(e)
    with st.container(border=True):
        st.markdown("**Order preview**")
        if params:
            est = params["_notional"]
            sent = {k_: v for k_, v in params.items() if not k_.startswith("_")}
            st.markdown(f'<div class="mz-ticket {"buy" if side == "BUY" else "sell"}"><b>{side} {otype}</b> '
                        f'{params["_base_qty"]:.8g} {rules["baseAsset"]}'
                        + (f' @ {params.get("price")}' if otype == "LIMIT" else f" @ market (~{last:,.8g})")
                        + f' · ≈ {est:,.4f} {rules["quoteAsset"]} · est. fee ≈ {est * 0.001:,.4f}</div>',
                        unsafe_allow_html=True)
            st.code(json.dumps(sent), language="json")
            if otype == "MARKET":
                st.caption("Market orders fill at the best available prices; the final price can differ from the "
                           "estimate, especially on thin pairs.")
        elif err:
            st.warning(err)
        else:
            st.caption("Enter the order details to see a validated preview.")
        ready = bool(params and k and sct)
        b1, b2 = st.columns(2)
        if b1.button("Validate on Binance (test order, nothing placed)", disabled=not ready, key="mz_x_test",
                     width="stretch"):
            try:
                r = bs.place_order(k, sct, pair, side, otype, quantity=qty or None, price=price or None,
                                   quote_qty=quote or None, live=live, test=True)
                st.success(f"Binance accepted the order parameters ({env_name}). Nothing was placed.")
                _ = r
            except Exception as e:
                st.error(f"Validation failed: {e}")
        confirm = st.checkbox(f"I reviewed pair, side, type, price and quantity and approve this ONE {env_name} order.",
                              key="mz_x_ok", disabled=not ready)
        if live:
            typed = st.text_input("Type the pair name to confirm a LIVE order", key="mz_x_typed")
            confirm = confirm and typed.strip().upper() == pair
        if b2.button(f"Submit {side} {otype} · {env_name}", type="primary", disabled=not (ready and confirm),
                     key="mz_x_go", width="stretch"):
            try:
                res = bs.place_order(k, sct, pair, side, otype, quantity=qty or None, price=price or None,
                                     quote_qty=quote or None, live=live)
                fs = bs.fills_summary(res)
                st.success(f"Order {res.get('orderId')} · {res.get('status')} · filled {res.get('executedQty')}"
                           + (f" @ avg {fs['avg_price']:.8g}" if fs["filled_qty"] else ""))
                st.session_state.setdefault("mz_orders", []).insert(0, dict(
                    t=time.time(), env=env_name, pair=pair, side=side, type=otype, id=res.get("orderId"),
                    status=res.get("status"), qty=res.get("origQty"), filled=res.get("executedQty"),
                    price=res.get("price"), avg=fs["avg_price"]))
                st.session_state["mz_x_ok"] = False
            except Exception as e:
                st.error(f"Order NOT placed: {e}")

    st.markdown("**Order monitor**")
    if not (k and sct):
        st.caption("Add API keys for this mode to see open orders and fills.")
        return
    m1, m2 = st.columns([1, 1])
    if m1.button("Refresh open orders", key="mz_x_oo", width="stretch"):
        try:
            st.session_state["mz_open"] = (time.time(), bs.open_orders(k, sct, pair, live=live))
        except Exception as e:
            st.error(f"Couldn't load open orders: {e}")
    if m2.button(f"Recent fills for {pair}", key="mz_x_tr", width="stretch"):
        try:
            st.session_state["mz_fills"] = (time.time(), bs.my_trades(k, sct, pair, live=live))
        except Exception as e:
            st.error(f"Couldn't load trade history: {e}")
    if st.session_state.get("mz_open"):
        t0, oo = st.session_state["mz_open"]
        st.caption(f"Open orders · {badge('BROKER', 'live')} · fetched {ago(t0)}", unsafe_allow_html=True)
        if oo:
            df = pd.DataFrame(oo)[["orderId", "symbol", "side", "type", "price", "origQty", "executedQty", "status",
                                   "time"]]
            df["time"] = pd.to_datetime(df.time, unit="ms", utc=True).dt.tz_convert(PKT)
            st.dataframe(df, hide_index=True, width="stretch")
            cx = st.selectbox("Cancel order", ["—"] + [str(x["orderId"]) for x in oo], key="mz_x_cx")
            if cx != "—" and st.button("Cancel selected order", key="mz_x_cxb"):
                try:
                    r = bs.cancel_order(k, sct, pair, int(cx), live=live)
                    st.success(f"Order {cx}: {r.get('status')}")
                except Exception as e:
                    st.error(str(e))
        else:
            st.caption("No open orders on this pair.")
    q1, q2 = st.columns([2, 1])
    oid = q1.text_input("Order ID to check", key="mz_x_oid")
    if q2.button("Check status", key="mz_x_os", disabled=not oid.strip().isdigit(), width="stretch"):
        try:
            r = bs.order_status(k, sct, pair, int(oid), live=live)
            st.json({x: r.get(x) for x in ("orderId", "status", "side", "type", "price", "origQty", "executedQty",
                                           "cummulativeQuoteQty", "time", "updateTime")})
        except Exception as e:
            st.error(str(e))
    if st.session_state.get("mz_fills"):
        t0, fl = st.session_state["mz_fills"]
        if fl:
            df = pd.DataFrame(fl)[["id", "orderId", "price", "qty", "quoteQty", "commission", "commissionAsset",
                                   "isBuyer", "time"]]
            df["time"] = pd.to_datetime(df.time, unit="ms", utc=True).dt.tz_convert(PKT)
            st.caption(f"Fills · fetched {ago(t0)}")
            st.dataframe(df.sort_values("time", ascending=False), hide_index=True, width="stretch")
        else:
            st.caption("No fills on this pair.")
    if st.session_state.get("mz_orders"):
        st.caption("Orders submitted in this session")
        st.dataframe(pd.DataFrame(st.session_state["mz_orders"]).assign(
            t=lambda x: [pkt(v, "%d %b %H:%M:%S") for v in x.t]), hide_index=True, width="stretch")
    _ = T


# ============================================================================
# Entry point
# ============================================================================
def render(ctx: Ctx) -> None:
    status_bar(ctx)
    import prodesk
    import smcdesk
    views = st.tabs(["◉  Command center", "🎯  Pro signals", "◈  Smart money (SMC)", "✦  Pro analysis",
                     "◎  Opportunity radar", "▤  Portfolio & risk", "⇄  Execution desk"],
                    key="mz_dash_nav", on_change="rerun")
    fns = (command_center, prodesk.render, smcdesk.render, pro_view, radar_view, portfolio_view, execution_desk)
    for tab, fn in zip(views, fns):
        if getattr(tab, "open", True) is not False or os.environ.get("MIZAN_EAGER_TABS") == "1":   # lazy
            with tab:
                fn(ctx)
    st.markdown('<div class="mz-foot">Decision support only. Signals are probabilities, not guarantees. '
                'Every order is yours to approve. Spot only: no futures, margin or leverage.</div>',
                unsafe_allow_html=True)
