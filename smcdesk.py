"""
smcdesk.py: v4.15 the Smart Money Concepts desk (view of the advanced dashboard). Engine: smc.py.

Views (only the open one runs)
    This coin            the verdict, the four steps (sweep → change of character → fair value gap → targets),
                         the chart with every structure mark drawn, the order ladder, the size, the score
    Every coin           background scan of the chosen list on the chosen timeframe, best setups first
    Small trades         the same read on 15-minute / 1-hour candles with the 4-hour structure as bias
    Breakouts & targets  holding / fake-out / about to break, with the liquidity target and the measured move
    Back-test            the replay of these exact rules: bundled study, this symbol, the scanned list
    Guide                what each mark means

Honesty rules: completed candles only, a swing counts once its right-hand candles have closed, spot only (a bearish
read is a warning, never a short), every setup that could not be traded is shown with its reason.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import data
import engine
import smc
import verdict
from smc import px

VIEWS = ("This coin", "Every coin", "Small trades", "Profit calculator", "Breakouts & targets", "Back-test", "Guide")
TF_CRYPTO = {"Daily": "1d", "4-hour": "4h", "1-hour": "1h", "15-minute": "15m"}
TF_SMALL = {"15-minute": "15m", "1-hour": "1h", "5-minute": "5m"}
SCOPES = {"Major coins": "MAJOR", "High movers": "MOVERS", "All Binance spot": "BINANCE_ALL",
          "US stocks on Binance (bStocks)": "BSTOCKS", "Gold (PAXG / XAUT)": "GOLD", "My sidebar list": "SIDEBAR"}
SHOW = ("Setups", "Setups + watch", "Everything")
REFRESH = {"1d": 900.0, "4h": 600.0, "1h": 300.0, "15m": 120.0, "5m": 60.0}
BARS = {"1d": 100, "4h": 140, "1h": 150, "15m": 160, "5m": 160}
ACT_TONE = {"BUY ZONE": "buy", "LIMIT ORDER": "buy", "MANAGE": "hold", "WATCH": "watch", "WAIT": "wait",
            "NO TRADE": "off"}
ACT_TEXT = {"BUY ZONE": "Buy zone", "LIMIT ORDER": "Limit order", "MANAGE": "Manage", "WATCH": "Watch",
            "WAIT": "Wait", "NO TRADE": "No trade"}


def _rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# ------------------------------------------------------------------------------------------------------
# Style (scoped to .smc-*)
# ------------------------------------------------------------------------------------------------------
def css(T: dict) -> str:
    buy, sell, gold, text, muted, line, ink, panel = (T[k] for k in ("BUY", "SELL", "GOLD", "TEXT", "MUTED", "LINE",
                                                                      "INK", "PANEL"))
    blue, violet = T["C1"], T["C3"]
    return f"""<style>
.smc-hero {{ position:relative; overflow:hidden; background:{ink}; border:1px solid {line}; border-radius:14px;
  padding:1.15rem 1.3rem 1.2rem; margin:.2rem 0 1rem; }}
.smc-hero::before {{ content:""; position:absolute; inset:0 auto 0 0; width:4px; background:{muted}; }}
.smc-hero.buy::before {{ background:{buy}; }} .smc-hero.watch::before {{ background:{gold}; }}
.smc-hero.hold::before {{ background:{blue}; }} .smc-hero.wait::before {{ background:{T['WAIT']}; }}
.smc-hero.off::before {{ background:{sell}; }}
.smc-top {{ display:flex; align-items:flex-start; justify-content:space-between; gap:1rem; flex-wrap:wrap; }}
.smc-id b {{ font:700 1.7rem/1.1 'Inter', sans-serif; letter-spacing:-.02em; color:{text}; }}
.smc-id span {{ display:block; margin-top:.25rem; color:{muted}; font-size:.84rem; }}
.smc-right {{ display:flex; align-items:center; gap:.9rem; }}
.smc-act {{ font:700 .95rem/1 'Inter', sans-serif; padding:.55rem .95rem; border-radius:999px; border:1px solid {line};
  color:{muted}; background:{panel}; white-space:nowrap; }}
.smc-act.buy {{ color:{buy}; border-color:{buy}; background:{T['UP_BG']}; }}
.smc-act.watch {{ color:{gold}; border-color:{gold}; background:{_rgba(gold, .10)}; }}
.smc-act.hold {{ color:{blue}; border-color:{blue}; background:{_rgba(blue, .12)}; }}
.smc-act.wait {{ color:{T['WAIT']}; border-color:{_rgba(T['WAIT'], .6)}; }}
.smc-act.off {{ color:{sell}; border-color:{_rgba(sell, .6)}; background:{T['DN_BG']}; }}
.smc-ring {{ --v:0; width:58px; height:58px; border-radius:50%; display:grid; place-items:center; flex:0 0 auto;
  background:conic-gradient({gold} calc(var(--v) * 1%), {line} 0); }}
.smc-ring i {{ width:46px; height:46px; border-radius:50%; background:{ink}; display:grid; place-items:center;
  font:700 1.05rem/1 'JetBrains Mono', monospace; font-style:normal; color:{text}; }}
.smc-ring-l {{ font-size:.74rem; color:{muted}; line-height:1.3; }} .smc-ring-l b {{ color:{text}; font-size:.9rem; }}
.smc-head {{ margin:.85rem 0 1rem; color:{text}; font-size:1.02rem; line-height:1.5; max-width:78ch; }}
.smc-rail {{ list-style:none; margin:0; padding:0; display:grid; grid-template-columns:repeat(4, 1fr); gap:0; }}
.smc-rail li {{ position:relative; padding:0 .9rem 0 0; min-width:0; }}
.smc-rail li::before {{ content:""; position:absolute; left:26px; right:0; top:12px; height:2px; background:{line}; }}
.smc-rail li:last-child::before {{ display:none; }}
.smc-rail li.on::before {{ background:{buy}; }}
.smc-rail .n {{ position:relative; display:grid; place-items:center; width:26px; height:26px; border-radius:50%;
  background:{panel}; border:2px solid {line}; color:{muted}; font:700 .78rem/1 'JetBrains Mono', monospace; }}
.smc-rail li.on .n {{ background:{buy}; border-color:{buy}; color:#04130c; }}
.smc-rail li.next .n {{ border-color:{gold}; color:{gold}; box-shadow:0 0 0 4px {_rgba(gold, .14)}; }}
.smc-rail li.skip .n {{ border-style:dashed; }}
.smc-rail b {{ display:block; margin:.5rem 0 .15rem; color:{text}; font-size:.9rem; font-weight:600; }}
.smc-rail li:not(.on):not(.next) b {{ color:{muted}; }}
.smc-rail small {{ display:block; color:{muted}; font-size:.78rem; line-height:1.4; overflow-wrap:anywhere; }}
@media (max-width: 820px) {{ .smc-rail {{ grid-template-columns:1fr 1fr; row-gap:1rem; }}
  .smc-rail li::before {{ display:none; }} }}

.smc-box {{ background:{ink}; border:1px solid {line}; border-radius:12px; padding:.95rem 1.05rem; margin-bottom:.8rem; }}
.smc-box h5 {{ margin:0 0 .65rem; font:600 .92rem/1.2 'Inter', sans-serif; color:{text}; padding:0; }}
.smc-lad {{ display:grid; gap:2px; }}
.smc-lad div {{ display:grid; grid-template-columns:4.6rem 1fr auto; align-items:baseline; gap:.6rem;
  padding:.5rem .65rem; border-left:3px solid {line}; background:{panel}; border-radius:0 7px 7px 0; }}
.smc-lad span {{ font-size:.8rem; color:{muted}; }}
.smc-lad b {{ font:600 .98rem/1.2 'JetBrains Mono', monospace; color:{text}; font-variant-numeric:tabular-nums; }}
.smc-lad em {{ font-style:normal; font-size:.76rem; color:{muted}; text-align:right; }}
.smc-lad .t {{ border-left-color:{buy}; }} .smc-lad .t b {{ color:{buy}; }}
.smc-lad .e {{ border-left-color:{blue}; }} .smc-lad .e b {{ color:{blue}; }}
.smc-lad .s {{ border-left-color:{sell}; }} .smc-lad .s b {{ color:{sell}; }}
.smc-lad .now {{ background:transparent; border-left-color:{gold}; border-top:1px dashed {_rgba(gold, .5)};
  border-bottom:1px dashed {_rgba(gold, .5)}; border-radius:0; }} .smc-lad .now b {{ color:{gold}; }}
.smc-kv {{ display:flex; justify-content:space-between; gap:1rem; padding:.32rem 0; border-bottom:1px solid {line};
  font-size:.86rem; color:{muted}; }}
.smc-kv:last-child {{ border-bottom:none; }}
.smc-kv b {{ color:{text}; font:600 .88rem 'JetBrains Mono', monospace; text-align:right; }}
.smc-part {{ display:grid; grid-template-columns:1fr auto; gap:.1rem .6rem; padding:.38rem 0; }}
.smc-part b {{ font-size:.85rem; font-weight:600; color:{text}; }}
.smc-part i {{ font:600 .8rem 'JetBrains Mono', monospace; font-style:normal; color:{muted}; }}
.smc-part u {{ grid-column:1 / -1; display:block; height:4px; border-radius:2px; background:{line}; text-decoration:none;
  overflow:hidden; }}
.smc-part u s {{ display:block; height:100%; background:{gold}; text-decoration:none; }}
.smc-part small {{ grid-column:1 / -1; color:{muted}; font-size:.76rem; line-height:1.4; }}
.smc-note {{ display:flex; gap:.6rem; padding:.42rem 0; border-bottom:1px solid {line}; font-size:.88rem;
  color:{text}; line-height:1.45; }}
.smc-note:last-child {{ border-bottom:none; }}
.smc-note::before {{ content:""; flex:0 0 6px; height:6px; margin-top:.5rem; border-radius:50%; background:{violet}; }}
.smc-note.w::before {{ background:{sell}; }} .smc-note.w {{ color:{text}; }}

.smc-grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(300px, 1fr)); gap:.8rem; margin:.5rem 0 1rem; }}
.smc-card {{ background:{ink}; border:1px solid {line}; border-radius:12px; padding:.9rem 1rem .85rem; min-width:0; }}
.smc-card.buy {{ border-color:{_rgba(buy, .55)}; }} .smc-card.watch {{ border-color:{_rgba(gold, .5)}; }}
.smc-card header {{ display:flex; justify-content:space-between; align-items:center; gap:.6rem; }}
.smc-card header b {{ font:700 1.12rem 'Inter', sans-serif; color:{text}; }}
.smc-card header small {{ display:block; color:{muted}; font-size:.76rem; margin-top:.1rem; }}
.smc-card .smc-act {{ font-size:.74rem; padding:.36rem .65rem; }}
.smc-card svg {{ display:block; width:100%; height:46px; margin:.6rem 0 .45rem; }}
.smc-dots {{ display:flex; gap:.35rem; align-items:center; font-size:.76rem; color:{muted}; margin:.1rem 0 .55rem; flex-wrap:wrap; }}
.smc-dots i {{ font-style:normal; padding:.16rem .5rem; border-radius:999px; border:1px solid {line}; }}
.smc-dots i.on {{ color:{buy}; border-color:{_rgba(buy, .5)}; background:{T['UP_BG']}; }}
.smc-lv {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:.3rem; }}
.smc-lv div {{ display:flex; justify-content:space-between; align-items:baseline; gap:.5rem; background:{panel};
  border-radius:7px; padding:.38rem .55rem; min-width:0; }}
.smc-lv span {{ font-size:.74rem; color:{muted}; white-space:nowrap; }}
.smc-lv b {{ font:600 .82rem 'JetBrains Mono', monospace; color:{text}; }}
.smc-lv .s b {{ color:{sell}; }} .smc-lv .t b {{ color:{buy}; }} .smc-lv .e b {{ color:{blue}; }}
.smc-card p {{ margin:.6rem 0 0; font-size:.8rem; color:{muted}; line-height:1.45; }}
.smc-live {{ display:flex; align-items:center; gap:.5rem 1.4rem; flex-wrap:wrap; background:{ink}; border:1px solid {line};
  border-radius:12px; padding:.7rem 1.1rem; margin:.2rem 0 .7rem; }}
.smc-live .p {{ display:flex; align-items:baseline; gap:.6rem; }}
.smc-live .p span {{ font-size:.8rem; color:{muted}; }}
.smc-live .p b {{ font:700 1.6rem/1.1 'JetBrains Mono', monospace; color:{text}; font-variant-numeric:tabular-nums; }}
.smc-live .p i {{ font:600 .9rem 'JetBrains Mono', monospace; font-style:normal; }}
.smc-live .up {{ color:{buy}; }} .smc-live .dn {{ color:{sell}; }}
.smc-live .d {{ font-size:.8rem; color:{muted}; }} .smc-live .d b {{ color:{text}; font:600 .86rem 'JetBrains Mono', monospace; }}
.smc-live .src {{ margin-left:auto; font:500 .72rem 'JetBrains Mono', monospace; color:{muted}; }}
.smc-live .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; background:{buy}; margin-right:.4rem; }}
.smc-live .dot.off {{ background:{muted}; }}
.smc-card .lp {{ font:600 .8rem 'JetBrains Mono', monospace; color:{gold}; }}
.smc-calc {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(190px, 1fr)); gap:.6rem; margin-top:1rem; }}
.smc-calc div {{ background:{panel}; border-radius:10px; padding:.75rem .9rem; border-left:3px solid {blue}; }}
.smc-calc div.s {{ border-left-color:{sell}; }} .smc-calc div.t {{ border-left-color:{buy}; }}
.smc-calc span {{ display:block; font-size:.8rem; color:{muted}; }}
.smc-calc b {{ display:block; font:700 1.25rem/1.3 'JetBrains Mono', monospace; color:{text}; margin:.2rem 0 .1rem; }}
.smc-calc .s b {{ color:{sell}; }} .smc-calc .t b {{ color:{buy}; }}
.smc-calc small {{ color:{muted}; font-size:.76rem; }}
.smc-legend {{ display:flex; flex-wrap:wrap; gap:.4rem .9rem; margin:.1rem 0 .5rem; font-size:.78rem; color:{muted}; }}
.smc-legend i {{ display:inline-block; width:14px; height:9px; border-radius:2px; margin-right:.35rem; vertical-align:middle; }}
.smc-guide {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:.2rem 1.8rem; }}
.smc-guide div {{ padding:.7rem 0; border-bottom:1px solid {line}; }}
.smc-guide b {{ color:{text}; font-size:.95rem; }}
.smc-guide p {{ margin:.25rem 0 0; color:{muted}; font-size:.87rem; line-height:1.55; max-width:60ch; }}
</style>"""


# ------------------------------------------------------------------------------------------------------
# Chart
# ------------------------------------------------------------------------------------------------------
def figure(an: smc.Analysis, T: dict, bars: int | None = None, labels: bool = True, filled: bool = False,
           height: int = 640, psx: bool = False, live: float | None = None) -> go.Figure:
    """Candles with swings, BOS / CHoCH, fair value gaps, liquidity, sweeps and the live setup drawn on them."""
    d, tf = an.d, an.tf
    n = len(d)
    bars = min(bars or BARS.get(tf, 150), n)
    w0 = n - bars
    v = d.iloc[w0:]
    step = d.date.diff().median() if n > 2 else pd.Timedelta(days=1)
    pad = max(10, bars // 6)
    fut = (pd.bdate_range(d.date.iat[-1], periods=pad + 1)[1:] if psx
           else [d.date.iat[-1] + step * k for k in range(1, pad + 1)])
    x_end = fut[-1]
    X = lambda i: d.date.iat[max(i, w0)]                                    # noqa: E731
    buy, sell, gold, muted, blue, violet = T["BUY"], T["SELL"], T["GOLD"], T["MUTED"], T["C1"], T["C3"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.84, 0.16])
    fig.add_trace(go.Candlestick(
        x=v.date, open=v.open, high=v.high, low=v.low, close=v.close, name="Price",
        increasing=dict(line=dict(color=buy, width=1), fillcolor=buy),
        decreasing=dict(line=dict(color=sell, width=1), fillcolor=sell), whiskerwidth=0.3, showlegend=False), 1, 1)
    up = (v.close >= v.open).to_numpy()
    fig.add_trace(go.Bar(x=v.date, y=v.volume, marker_color=[_rgba(buy if u else sell, .55) for u in up],
                         name="Volume", showlegend=False, hoverinfo="skip"), 2, 1)
    lo, hi = float(v.low.min()), float(v.high.max())
    span = hi - lo if hi > lo else hi * 0.01

    def note(x, y, text, color, anchor="center", yshift=0, size=10, bold=False, bg=True):
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>" if bold else text, showarrow=False, xanchor=anchor,
                           yshift=yshift, font=dict(size=size, color=color, family="JetBrains Mono, monospace"),
                           bgcolor=_rgba(T["INK"], .78) if bg else None, borderpad=1.5, row=1, col=1)

    # fair value gaps
    for f in an.fvgs:
        end = f.filled if f.filled >= 0 else (f.broken if f.broken >= 0 else -1)
        is_open = end < 0
        if (not is_open and not filled) or (not is_open and end < w0) or f.i < w0 - 200:
            continue
        col = buy if f.dir == 1 else sell
        fig.add_shape(type="rect", x0=X(f.i - 1), x1=x_end if is_open else X(end), y0=f.bottom, y1=f.top,
                      line=dict(color=_rgba(col, .55 if is_open else .2), width=1),
                      fillcolor=_rgba(col, .16 if is_open else .05), layer="below", row=1, col=1)
        if is_open and labels and lo - span * .1 < f.top < hi + span * .1:
            note(x_end, (f.bottom + f.top) / 2, "FVG", col, anchor="right", size=9, bg=False)
    # premium / discount strip in the margin on the right
    if np.isfinite(an.range_pos) and an.range_hi > an.range_lo:
        eq = (an.range_lo + an.range_hi) / 2
        fig.add_shape(type="line", x0=d.date.iat[-1], x1=x_end, y0=eq, y1=eq,
                      line=dict(color=muted, width=1, dash="dash"), row=1, col=1)
        note(fut[0], eq, "Equilibrium (50%)", muted, anchor="left", yshift=9, size=9, bg=False)
    # structure breaks
    for e in an.events:
        if e.i < w0:
            continue
        col = gold if e.kind == "CHoCH" else (buy if e.dir == 1 else sell)
        fig.add_shape(type="line", x0=X(e.pivot), x1=d.date.iat[e.i], y0=e.level, y1=e.level,
                      line=dict(color=col, width=1.6 if e.kind == "CHoCH" else 1.1,
                                dash="solid" if e.kind == "CHoCH" else "dot"), row=1, col=1)
        if labels:
            mid = d.date.iat[(max(e.pivot, w0) + e.i) // 2]
            note(mid, e.level, e.kind, col, yshift=9 if e.dir == 1 else -9, bold=e.kind == "CHoCH")
    # swing labels
    if labels:
        for s in [s for s in an.swings if s.i >= w0 and s.label][-12:]:
            if True:
                note(d.date.iat[s.i], s.price, s.label, muted, yshift=11 if s.kind == "H" else -11, size=9, bg=False)
    # resting liquidity: the three nearest levels on each side
    lq = smc.liquidity(an)
    st_ = an.setup
    taken_y = [st_.entry, st_.stop, st_.t1, st_.t2] if st_ is not None else []
    for side, col, tag in ((lq["above"][:3], violet, "Buy-side $"), (lq["below"][:3], violet, "Sell-side $")):
        for s in side:
            fig.add_shape(type="line", x0=X(s.i), x1=x_end, y0=s.price, y1=s.price,
                          line=dict(color=_rgba(col, .85), width=1, dash="dash"), row=1, col=1)
            if labels and not any(abs(s.price - y) < span * 0.035 for y in taken_y):
                note(x_end, s.price, ("Equal " + ("highs" if s.kind == "H" else "lows") + " $") if s.equal > 1 else tag,
                     col, anchor="right", yshift=8 if s.kind == "H" else -8, size=9, bg=False)
    # sweeps
    sw = [s for s in an.sweeps if s.i >= w0]
    for direction, sym, col in ((1, "triangle-up", buy), (-1, "triangle-down", sell)):
        pts = [s for s in sw if s.dir == direction]
        if pts:
            off = span * 0.028
            fig.add_trace(go.Scatter(
                x=[d.date.iat[s.i] for s in pts], y=[s.extreme - off * direction for s in pts], mode="markers+text",
                marker=dict(symbol=sym, size=11, color=col, line=dict(color=T["INK"], width=1)),
                text=([""] * (len(pts) - 2) + ["Sweep"] * 2)[-len(pts):] if labels else None,
                textposition="bottom center" if direction == 1 else "top center",
                textfont=dict(size=9, color=col, family="JetBrains Mono, monospace"),
                name="Sell-side sweep" if direction == 1 else "Buy-side sweep", showlegend=False,
                hovertext=[f"{'Sell' if direction == 1 else 'Buy'}-side liquidity {px(s.level)} swept "
                           f"({'low' if direction == 1 else 'high'} {px(s.extreme)})" for s in pts],
                hoverinfo="text"), 1, 1)
    # the live setup
    y_lo, y_hi = lo - span * 0.08, hi + span * 0.08
    if st_ is not None:
        x0 = X(st_.arm)
        fig.add_shape(type="rect", x0=x0, x1=x_end, y0=st_.zone_lo, y1=st_.zone_hi, line=dict(color=blue, width=1),
                      fillcolor=_rgba(blue, .18), row=1, col=1)
        for name, y, col, dash in (("Entry", st_.entry, blue, "solid"), ("Stop", st_.stop, sell, "solid"),
                                   ("T1", st_.t1, buy, "dash"), ("T2", st_.t2, buy, "dash")):
            fig.add_shape(type="line", x0=x0, x1=x_end, y0=y, y1=y, line=dict(color=col, width=1.4, dash=dash),
                          row=1, col=1)
            note(x_end, y, f"{name} {px(y)}", col, anchor="right", yshift=9 if name != "Stop" else -9, bold=True)
        y_lo = min(y_lo, st_.stop - span * 0.06)
        y_hi = max(y_hi, min(st_.t2 + span * 0.08, hi + span * 1.2))
    if live is not None and np.isfinite(live) and live > 0:
        fig.add_shape(type="line", x0=v.date.iat[0], x1=x_end, y0=live, y1=live,
                      line=dict(color=gold, width=1, dash="dot"), row=1, col=1)
        note(v.date.iat[0], live, f"Live {px(live)}", gold, anchor="left", bold=True)
        y_lo, y_hi = min(y_lo, live - span * 0.05), max(y_hi, live + span * 0.05)
    fig.update_layout(
        height=height, paper_bgcolor=T["INK"], plot_bgcolor=T["INK"], showlegend=False,
        font=dict(color=T["TEXT"], family="Inter, system-ui, sans-serif", size=12),
        margin=dict(l=8, r=8, t=14, b=8), hovermode="x unified", bargap=0.25,
        hoverlabel=dict(bgcolor=T["PANEL"], bordercolor=T["LINE"], font=dict(color=T["TEXT"])),
        modebar=dict(orientation="v", bgcolor="rgba(0,0,0,0)", color=muted, activecolor=gold),
        uirevision=f"smc-{an.symbol}-{tf}", xaxis_rangeslider_visible=False)
    fig.update_xaxes(gridcolor=T["GRID"], zeroline=False, color=muted, showspikes=True, spikecolor=muted,
                     spikethickness=1, spikedash="dot", spikemode="across", range=[v.date.iat[0] - step, x_end + step])
    if psx:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(gridcolor=T["GRID"], zeroline=False, color=muted, side="right")
    last = an.last
    dec = 2 if last >= 1 else min(12, 3 - int(np.floor(np.log10(last)))) if last > 0 else 6
    fig.update_yaxes(range=[y_lo, y_hi], tickformat=f",.{dec}~f", row=1, col=1)
    fig.update_yaxes(showticklabels=False, showgrid=False, row=2, col=1)
    return fig


# ------------------------------------------------------------------------------------------------------
# HTML pieces
# ------------------------------------------------------------------------------------------------------
def steps(an: smc.Analysis) -> list:
    """The four steps for the rail: (title, state, detail). state: on / next / skip / off."""
    d, tf, n, st_ = an.d, an.tf, len(an.d), an.setup
    lq = smc.liquidity(an)
    tgt = f"buy-side liquidity {px(lq['above'][0].price)}" if lq["above"] else "liquidity above the range"
    if st_ is not None:
        s1 = (("on", f"{px(st_.sweep.level)} swept on {smc.when(d, st_.sweep.i, tf)}") if st_.sweep
              else ("skip", "no sweep before this break (lower score)"))
        s2 = ("on", f"{st_.event.kind}: close above {px(st_.event.level)} on {smc.when(d, st_.event.i, tf)}")
        if st_.status == "ACTIVE":
            s3 = ("on", f"filled at {px(st_.fill)} on {smc.when(d, st_.fill_i, tf)}")
            s4 = (("on", f"T1 {px(st_.t1)} reached; rest runs to {px(st_.t2)}") if st_.half
                  else ("next", f"T1 {px(st_.t1)}, then T2 {px(st_.t2)}"))
        else:
            s3 = ("next", f"limit at {px(st_.entry)} in the {st_.zone_kind} {px(st_.zone_lo)} – {px(st_.zone_hi)}")
            s4 = ("off", f"T1 {px(st_.t1)}, T2 {px(st_.t2)}")
    else:
        low = d.low.to_numpy(float)
        rec = [s for s in an.sweeps if s.dir == 1 and n - 1 - s.i <= an.p.setup_window
               and not any(e.dir == 1 and e.i >= s.i for e in an.events)
               and low[s.i + 1:].min(initial=np.inf) >= s.extreme]
        if rec:
            s1 = ("on", f"{px(rec[-1].level)} swept on {smc.when(d, rec[-1].i, tf)}")
            s2 = ("next", f"needs a close above {px(an.watch_level)}") if np.isfinite(an.watch_level) else ("off", "")
        else:
            s1 = ("off", f"nearest sell-side liquidity {px(lq['below'][0].price)}" if lq["below"]
                  else "no swing low resting under price")
            s2 = ("off", f"a close above {px(an.watch_level)} ({an.watch_kind})" if np.isfinite(an.watch_level)
                  else "no swing high to break yet")
        s3 = ("off", "a gap left by the break, then a pull-back into it")
        s4 = ("off", tgt)
    return [("Liquidity sweep", *s1), ("Change of character", *s2), ("Fair value gap entry", *s3), ("Targets", *s4)]


def _price(lv: dict) -> float | None:
    try:
        v = float(lv.get("price"))
        return v if np.isfinite(v) and v > 0 else None
    except (TypeError, ValueError, AttributeError):
        return None


def live_strip(an: smc.Analysis, lv: dict, cur: str) -> str:
    """The live price with its distance to every level that matters for this read."""
    price = _price(lv)
    if price is None:
        return (f'<div class="smc-live"><div class="p"><span>Live price</span><b>n/a</b></div>'
                f'<div class="d">Not available right now. Last completed candle closed at <b>{cur} {px(an.last)}</b>; '
                f'the levels below are measured from it.</div><div class="src"><span class="dot off"></span>no live feed</div></div>')
    chg = (price / an.last - 1) * 100 if an.last > 0 else 0.0
    far = lambda y: f"{(y / price - 1) * 100:+.2f}%"                        # noqa: E731
    st_ = an.setup
    bits = []
    if st_ is not None:
        bits += [("Entry", st_.entry), ("Stop", st_.stop), ("Target 1", st_.t1), ("Target 2", st_.t2)]
    else:
        if np.isfinite(an.watch_level):
            bits.append((f"Break above ({an.watch_kind})", an.watch_level))
        lq = smc.liquidity(an)
        if lq["above"]:
            bits.append(("Liquidity above", lq["above"][0].price))
        if lq["below"]:
            bits.append(("Liquidity below", lq["below"][0].price))
    dist = "".join(f'<div class="d">{k} <b>{px(y)}</b> {far(y)}</div>' for k, y in bits)
    t = lv.get("time")
    try:
        age = max(0, int(time.time() - float(t))) if t else None
    except (TypeError, ValueError):
        age = None
    src = str(lv.get("source", "live")) + (f", {age}s ago" if age is not None and age < 86400 else "")
    stale = bool(lv.get("stale")) or (age is not None and age > 120)
    return (f'<div class="smc-live"><div class="p"><span>Live price, {cur}</span><b>{px(price)}</b>'
            f'<i class="{"up" if chg >= 0 else "dn"}">{chg:+.2f}% vs last close</i></div>{dist}'
            f'<div class="src"><span class="dot{" off" if stale else ""}"></span>{src}</div></div>')


def hero(an: smc.Analysis, cur: str) -> str:
    tone = ACT_TONE.get(an.action, "off")
    st_ = an.setup
    ring = (f'<div class="smc-ring" style="--v:{st_.score}"><i>{st_.score}</i></div>'
            f'<div class="smc-ring-l"><b>Grade {st_.grade}</b><br>setup score of 100</div>') if st_ else ""
    rail = "".join(f'<li class="{state}"><span class="n">{k}</span><b>{title}</b><small>{detail}</small></li>'
                   for k, (title, state, detail) in enumerate(steps(an), 1))
    n = len(an.d)
    return (f'<div class="smc-hero {tone}"><div class="smc-top"><div class="smc-id"><b>{an.symbol}</b>'
            f'<span>{smc.TF_LABEL.get(an.tf, an.tf)} candles, last close {cur} {px(an.last)} on '
            f'{smc.when(an.d, n - 1, an.tf)}. Structure {_structure_word(an)}'
            f'{", " + an.zone.lower() if an.zone else ""}.</span></div>'
            f'<div class="smc-right">{ring}<div class="smc-act {tone}">{ACT_TEXT.get(an.action, an.action)}</div></div>'
            f'</div><p class="smc-head">{an.headline}</p><ol class="smc-rail">{rail}</ol></div>')


def ladder(an: smc.Analysis, price: float, cur: str) -> str:
    st_ = an.setup
    if st_ is None:
        return ""
    pct = lambda y: f"{(y / st_.entry - 1) * 100:+.1f}%"                    # noqa: E731
    rows = [(st_.t2, "t", "Target 2", f"{pct(st_.t2)}, {st_.rr2:.1f}R: sell the rest"),
            (st_.t1, "t", "Target 1", f"{pct(st_.t1)}, {st_.rr1:.1f}R: sell half, stop to break-even"),
            (st_.entry, "e", "Entry", f"limit, zone down to {px(st_.zone_lo)}"),
            (st_.stop, "s", "Stop", f"{pct(st_.stop)}: a real stop order")]
    if np.isfinite(price) and price > 0:
        rows.append((price, "now", "Now", f"{(st_.entry / price - 1) * 100:+.1f}% to the entry"))
    rows.sort(key=lambda r: -r[0])
    body = "".join(f'<div class="{c}"><span>{name}</span><b>{px(y)}</b><em>{txt}</em></div>' for y, c, name, txt in rows)
    return f'<div class="smc-box"><h5>The order, {cur}</h5><div class="smc-lad">{body}</div></div>'


def size_box(an: smc.Analysis, ctx) -> str:
    st_ = an.setup
    if st_ is None:
        return ""
    z = smc.size(st_, ctx.account, ctx.risk_pct, ctx.max_pos, ctx.mkt.fractional)
    cur = ctx.cur
    kv = [("Buy", f"{z['units']:,.6g} {ctx.mkt.unit}"), ("Costs", f"{cur} {z['cost']:,.2f}"),
          ("If the stop is hit", f"−{cur} {z['loss']:,.2f}"),
          ("At target 1 (half sold)", f"+{cur} {z['gain1']:,.2f}"),
          ("At target 2 (all sold)", f"+{cur} {z['gain2']:,.2f}")]
    foot = (f"Sized so a stop-out costs {ctx.risk_pct:g}% of {cur} {ctx.account:,.0f}"
            + (f", capped at {ctx.max_pos:g}% of the account in one trade." if z["capped"] else "."))
    return ('<div class="smc-box"><h5>Size for your account</h5>'
            + "".join(f'<div class="smc-kv"><span>{k}</span><b>{v}</b></div>' for k, v in kv)
            + f'<p style="margin:.55rem 0 0;font-size:.76rem;color:{ctx.T["MUTED"]}">{foot} Fees not included.</p></div>')


def score_box(an: smc.Analysis) -> str:
    st_ = an.setup
    if st_ is None:
        return ""
    body = "".join(f'<div class="smc-part"><b>{name}</b><i>{pts}/{mx}</i><u><s style="width:{pts / mx * 100:.0f}%">'
                   f'</s></u><small>{note}</small></div>' for name, pts, mx, note in st_.parts)
    return f'<div class="smc-box"><h5>Why {st_.score} of 100</h5>{body}</div>'


def notes_box(an: smc.Analysis) -> str:
    rows = "".join(f'<div class="smc-note w">{w}</div>' for w in an.warnings)
    rows += "".join(f'<div class="smc-note">{x}</div>' for x in an.notes)
    return f'<div class="smc-box"><h5>What the candles show</h5>{rows}</div>'


def spark(closes, T: dict, entry: float = np.nan, stop: float = np.nan) -> str:
    c = np.asarray(closes, float)
    c = c[np.isfinite(c)]
    if len(c) < 3:
        return ""
    lo, hi = float(c.min()), float(c.max())
    for y in (entry, stop):
        if np.isfinite(y):
            lo, hi = min(lo, y), max(hi, y)
    rng = hi - lo or 1.0
    Y = lambda y: 42 - (y - lo) / rng * 38                                  # noqa: E731
    pts = " ".join(f"{i / (len(c) - 1) * 300:.1f},{Y(y):.1f}" for i, y in enumerate(c))
    col = T["BUY"] if c[-1] >= c[0] else T["SELL"]
    extra = ""
    for y, k in ((entry, T["C1"]), (stop, T["SELL"])):
        if np.isfinite(y):
            extra += (f'<line x1="0" x2="300" y1="{Y(y):.1f}" y2="{Y(y):.1f}" stroke="{k}" stroke-width="1" '
                      f'stroke-dasharray="4 3" vector-effect="non-scaling-stroke"/>')
    return (f'<svg viewBox="0 0 300 46" preserveAspectRatio="none" aria-hidden="true">{extra}'
            f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="1.6" '
            f'vector-effect="non-scaling-stroke"/></svg>')


def coin_card(r, T: dict, cur: str, live: float | None = None) -> str:
    tone = ACT_TONE.get(r.action, "off")
    has = np.isfinite(r.entry)
    if live is not None and has:
        lp = f'<span class="lp">Live {px(live)} ({(r.entry / live - 1) * 100:+.1f}% to entry)</span>'
    elif live is not None:
        lp = f'<span class="lp">Live {px(live)}</span>'
    else:
        lp = f'<span>Last close {px(r.price)}</span>'
    dots = "".join(f'<i class="{"on" if on else ""}">{name}</i>' for name, on in (
        ("Sweep", "Sweep" in r.model or (r.action == "WATCH")), ("CHoCH", "CHoCH" in r.model),
        ("BOS", "BOS" in r.model), ("FVG", "FVG" in r.model), ("Order block", "order block" in r.model)) if on or
        name in ("Sweep", "CHoCH", "FVG"))
    lv = ("".join(f'<div class="{c}"><span>{k}</span><b>{px(v)}</b></div>' for c, k, v in (
        ("e", "Entry", r.entry), ("s", "Stop", r.stop), ("t", "T1", r.t1), ("t", "T2", r.t2))) if has else
        "".join(f'<div><span>{k}</span><b>{px(v)}</b></div>' for k, v in (
            ("Break above", r.next_break), ("Liquidity above", r.liq_above), ("Liquidity below", r.liq_below),
            ("Price", r.price))))
    sub = (f"{r.structure} structure" + (f", {r.zone.lower()}" if r.zone else "")
           + (f", score {r.score} ({r.grade})" if has else ""))
    return (f'<div class="smc-card {tone}"><header><div><b>{r.symbol}</b><small>{sub}</small></div>'
            f'<div class="smc-act {tone}">{ACT_TEXT.get(r.action, r.action)}</div></header>'
            f'{spark(r.closes, T, r.entry, r.stop)}<div class="smc-dots">{lp}{dots}</div>'
            f'<div class="smc-lv">{lv}</div><p>{r.headline}</p></div>')


LEGEND = (("FVG (bullish, open)", "BUY", .35), ("FVG (bearish, open)", "SELL", .35), ("Entry zone", "C1", .5),
          ("CHoCH", "GOLD", 1), ("Liquidity $", "C3", 1))


def _structure_word(an) -> str:
    """Short-term structure and swing structure together, so a pull-back in an uptrend is not called bearish."""
    if an.trend == -1 and an.major == 1:
        return "pull-back inside an uptrend (swing structure up)"
    if an.trend == 1 and an.major == -1:
        return "bounce inside a downtrend (swing structure down)"
    return ["bearish", "neutral", "bullish"][an.trend + 1]


def legend(T: dict) -> str:
    return ('<div class="smc-legend">' + "".join(
        f'<span><i style="background:{_rgba(T[k], a)}"></i>{name}</span>' for name, k, a in LEGEND)
        + "<span>▲ ▼ sweeps</span><span>HH HL LH LL swings</span></div>")


# ------------------------------------------------------------------------------------------------------
# Data + background scan
# ------------------------------------------------------------------------------------------------------
def load(fetch, market: str, sym: str, tf: str):
    """(candles, higher-timeframe bias or None, where the bias comes from)."""
    if tf == "1d" or market != "crypto":
        return fetch(sym), None, ""
    df = data.crypto_intraday(sym, tf, 600)
    b = smc.BIAS_TF.get(tf)
    try:
        hi = fetch(sym) if b == "1d" else data.crypto_intraday(sym, b, 400)
        return df, smc.bias_series(df, hi, b, market), f"{smc.TF_LABEL[b]} structure"
    except Exception:
        return df, None, ""


def judge(fetch, mkt, bench, sym: str):
    """v4.19: the daily trend of one symbol, read the same way the dashboard reads it (verdict.trend). It is the
    judge of direction for every timeframe of this desk. None when the daily history can't be loaded."""
    if not verdict.ENABLED:
        return None
    try:
        raw = fetch(sym)
        key = ("smc_judge", mkt.key, sym.upper(), len(raw), str(raw["date"].iloc[-1]), float(raw["close"].iloc[-1]),
               None if bench is None else len(bench))
        return data.memo(key, lambda: verdict.trend(engine.analyse(raw, mkt, bench)))
    except Exception:
        return None


def _ruled(an: smc.Analysis, tr) -> smc.Analysis:
    return smc.overrule(an, tr.why, tr.turn) if tr is not None and tr.state < 0 else an


def analyse_symbol(ctx, sym: str, tf: str, live: float | None = None) -> smc.Analysis:
    df, bias, src = load(ctx.fetch, ctx.mkt.key, sym, tf)
    tr = judge(ctx.fetch, ctx.mkt, getattr(ctx, "bench", None), sym)
    key = ("smc", ctx.mkt.key, sym.upper(), tf, len(df), str(df["date"].iloc[-1]), smc.STRICT,
           None if bias is None else int(np.asarray(bias).ravel()[-1]), None if live is None else round(float(live), 10),
           None if tr is None else (tr.state, tr.as_of))
    return data.memo(key, lambda: _ruled(smc.analyse(df, sym, ctx.mkt.key, tf, bias=bias, bias_src=src, live=live), tr))


def one_answer(ctx, sym: str, an: smc.Analysis):
    """The combined verdict for the coin on screen (verdict.final): same text as on the dashboard."""
    tr = judge(ctx.fetch, ctx.mkt, getattr(ctx, "bench", None), sym)
    if tr is None:
        return None
    plan = getattr(ctx, "plan", None) if sym.upper() == str(ctx.symbol).upper() else None
    return verdict.final(None, plan, an, tr)


class Scan:
    """Scans a list in a background thread; the page only ever reads the finished table."""

    def __init__(self, key: str, fetch, market: str, tf: str, workers: int = 6, judge=None):
        self.key, self.fetch, self.market, self.tf, self.workers = key, fetch, market, tf, workers
        self.judge = judge                      # v4.19: sym -> verdict.Trend (the daily trend overrules a buy)
        self.items: list = []
        self.table, self.trades = pd.DataFrame(), pd.DataFrame()
        self.funnel: dict = {}
        self.at, self.progress, self.err, self.failed = 0.0, (0, 0), "", {}
        self.lock, self._wake, self._thread = threading.Lock(), threading.Event(), None
        self.seen = time.time()

    @property
    def running(self) -> bool:
        return self.progress[1] > 0 and self.progress[0] < self.progress[1]

    def set_items(self, items: list) -> None:
        items = list(dict.fromkeys(items))
        if items != self.items:
            self.items = items
            self._wake.set()

    def poke(self) -> None:
        self._wake.set()

    def start(self) -> None:
        if not (self._thread and self._thread.is_alive()):
            self._thread = threading.Thread(target=self._loop, daemon=True, name=f"mizan-smc-{self.key}")
            self._thread.start()

    def run_once(self) -> None:
        items = list(self.items)
        self.progress = (0, len(items))
        done = [0]

        def one(sym):
            try:
                df, bias, src = load(self.fetch, self.market, sym, self.tf)
                an = smc.analyse(df, sym, self.market, self.tf, bias=bias, bias_src=src)
                if an.error:
                    return None, None, None, an.error
                tr = self.judge(sym) if self.judge else None
                _ruled(an, tr)
                r = smc.row(an)
                r["daily_trend"] = tr.word if tr is not None else ""
                r["closes"] = an.d.close.tail(48).to_list()
                return r, smc.trades(an), smc.funnel(an), ""
            except Exception as e:
                return None, None, None, f"{type(e).__name__}: {str(e)[:80]}"
            finally:
                done[0] += 1
                self.progress = (done[0], len(items))

        rows, trs, failed = [], [], {}
        fun = dict(setups=0, skipped=0, expired=0, ran_away=0, filled=0)
        with ThreadPoolExecutor(self.workers) as ex:
            for sym, (r, tr, fn, err) in zip(items, ex.map(one, items)):
                if r is None:
                    failed[sym] = err
                    continue
                rows.append(r)
                if tr is not None and len(tr):
                    trs.append(tr)
                for k in fun:
                    fun[k] += fn.get(k, 0)
        table = pd.DataFrame(rows)
        if len(table):
            table = table.sort_values(["_rank", "score"], ascending=[True, False]).reset_index(drop=True)
        with self.lock:
            self.table, self.failed, self.funnel = table, failed, fun
            self.trades = pd.concat(trs, ignore_index=True) if trs else pd.DataFrame()
            self.at, self.progress = time.time(), (len(items), len(items))

    def _loop(self) -> None:
        while True:
            if self.items and time.time() - self.seen < 3600:
                try:
                    self.err = ""
                    self.run_once()
                except Exception as e:
                    self.err = f"{type(e).__name__}: {str(e)[:120]}"
                    self.progress = (0, 0)
            self._wake.wait(REFRESH.get(self.tf, 600.0))
            self._wake.clear()


_SCANS: dict = {}
_SL = threading.Lock()


def get_scan(ctx, scope: str, tf: str, cap: int) -> Scan:
    scope_id = f"SIDEBAR:{ctx.uni_name}" if scope == "SIDEBAR" or not ctx.is_crypto else scope
    key = f"{ctx.mkt.key}:{scope_id}:{tf}:{cap}:{ctx.years}:{'strict' if smc.STRICT else 'all'}"
    with _SL:
        s = _SCANS.get(key)
        if s is None:
            s = _SCANS[key] = Scan(key, ctx.fetch, ctx.mkt.key, tf, workers=6 if ctx.is_crypto else 2,
                                   judge=lambda sym, _f=ctx.fetch, _m=ctx.mkt, _b=getattr(ctx, "bench", None): judge(_f, _m, _b, sym))
            s.start()
        s.seen = time.time()
    if not s.items:
        try:
            syms = list(ctx.universe) if scope == "SIDEBAR" or not ctx.is_crypto else data.crypto_universe(scope)
            s.set_items(syms[:cap])
        except Exception as e:
            s.err = f"couldn't load the list: {type(e).__name__}"
    return s


# ------------------------------------------------------------------------------------------------------
# Views
# ------------------------------------------------------------------------------------------------------
def _tf_pick(ctx, key: str, options: dict, default: str) -> str:
    if not ctx.is_crypto:
        st.caption("PSX: daily candles (the exchange gives no intraday history here).")
        return "1d"
    lab = st.segmented_control("Timeframe", list(options), default=default, key=key) or default
    return options[lab]


def coin_view(ctx, small: bool = False) -> None:
    import dashboard as dsh
    c = st.columns([2.2, 1, 1, 1.2])
    with c[0]:
        tf = _tf_pick(ctx, "smc_tf_small" if small else "smc_tf", TF_SMALL if small else TF_CRYPTO,
                      "15-minute" if small else "Daily")
    labels = c[1].toggle("Labels", value=True, key=f"smc_lab_{small}")
    filled = c[2].toggle("Filled gaps", value=False, key=f"smc_fil_{small}",
                         help="Also draw fair value gaps that price has already filled.")
    sym = (c[3].text_input("Symbol", value=ctx.symbol, key=f"smc_sym_{small}").strip().upper() or ctx.symbol)

    @dsh.live_fragment(ctx.live_every)
    def _strip():
        try:
            st.markdown(live_strip(analyse_symbol(ctx, sym, tf), dsh.live_quote(ctx, sym), ctx.cur),
                        unsafe_allow_html=True)
        except Exception:
            pass
    _strip()

    @dsh.live_fragment(30 if ctx.is_crypto else 120)
    def _live():
        lv = dsh.live_quote(ctx, sym)
        price = _price(lv)
        try:
            an = analyse_symbol(ctx, sym, tf, price)
        except Exception as e:
            st.error(f"Couldn't load {sym} on {smc.TF_LABEL.get(tf, tf)} candles ({type(e).__name__}). "
                     "Check the symbol, or try again in a minute.")
            return
        if an.error:
            st.info(f"{sym}: {an.error}.")
            return
        st.markdown(hero(an, ctx.cur), unsafe_allow_html=True)
        vd = one_answer(ctx, sym, an)
        if vd is not None:
            box = {"buy": st.success, "sell": st.warning}.get(vd.tone, st.info)
            box(verdict.markdown(vd, ctx.account, ctx.risk_pct, ctx.max_pos, ctx.mkt.cost_per_side))
        left, right = st.columns([2.5, 1])
        with left:
            st.markdown(legend(ctx.T), unsafe_allow_html=True)
            st.plotly_chart(figure(an, ctx.T, labels=labels, filled=filled, psx=not ctx.is_crypto, live=price),
                            width="stretch",
                            key=f"smc_chart_{small}", config={"displaylogo": False, "scrollZoom": True})
            st.markdown(notes_box(an), unsafe_allow_html=True)
        with right:
            if an.setup is not None:
                st.markdown(ladder(an, price if price else an.last, ctx.cur) + size_box(an, ctx) + score_box(an),
                            unsafe_allow_html=True)
            else:
                bo = an.breakout
                kv = [("Close above (next break)", px(an.watch_level)), ("Close under (breaks down)", px(an.invalid_level)),
                      ("Range low", px(an.range_lo)), ("Range high", px(an.range_hi)),
                      ("Measured move", px(bo.get("next_measured", np.nan)))]
                st.markdown('<div class="smc-box"><h5>Levels to watch</h5>' + "".join(
                    f'<div class="smc-kv"><span>{k}</span><b>{v}</b></div>' for k, v in kv) + "</div>",
                    unsafe_allow_html=True)
                st.caption("No order yet: the ladder, size and score appear when a setup is complete.")
    _live()


def _scan_controls(ctx, key: str, small: bool):
    c = st.columns([1.6, 1.6, 1.3, 1])
    if ctx.is_crypto:
        with c[0]:
            tf = _tf_pick(ctx, f"smc_stf_{key}", TF_SMALL if small else TF_CRYPTO, "15-minute" if small else "4-hour")
        names = list(SCOPES)
        scope = SCOPES[c[1].selectbox("List", names, index=1 if small else 0, key=f"smc_scope_{key}")]
    else:
        tf, scope = "1d", "PSX"
        c[0].markdown(f"Scanning **{ctx.uni_name}**, daily candles")
    show = SHOW[2]
    if key != "bo":
        show = c[2].segmented_control("Show", SHOW, default=SHOW[1], key=f"smc_show_{key}") or SHOW[1]
    cap = int(c[3].number_input("Max symbols", 5, 600, 40 if small else 80, 5, key=f"smc_cap_{key}"))
    return tf, scope, show, cap


def scan_view(ctx, small: bool = False) -> None:
    import dashboard as dsh
    key = "small" if small else "all"
    if small and not ctx.is_crypto:
        st.info("Small trades need intraday candles, which are only available for Binance spot here. "
                "Switch the market to Crypto in the sidebar, or use the daily read for PSX.")
        return
    tf, scope, show, cap = _scan_controls(ctx, key, small)
    sc = get_scan(ctx, scope, tf, cap)
    b = st.columns([1, 2.2, 3])
    if b[0].button("Rescan now", key=f"smc_rescan_{key}", disabled=sc.running):
        sc.poke()
    min_score = b[1].slider("Lowest setup score to show", 0, 100, 60, 5, key=f"smc_min_{key}",
                            help="75+ = grade A (sweep, change of character and gap all present), 60-74 = grade B. "
                                 "Under 60 a step is missing: those are listed in the full table only.")
    if small:
        st.caption("Small trades: the same sweep → CHoCH → FVG model on short candles, taken only with the "
                   "4-hour structure shown as bias. A setup is dropped when target 1 pays less than 3× the fees. "
                   "Stops are close, so use LIMIT entries and a real stop order.")

    @dsh.live_fragment(8)
    def _live():
        with sc.lock:
            table, at = sc.table.copy(), sc.at
        i, n = sc.progress
        state = f"SCANNING {i}/{n}" if sc.running else (f"{len(table)} scanned · {dsh.ago(at)}" if at else "WAITING")
        st.markdown(dsh.badge(state, "neutral" if sc.running else "live"), unsafe_allow_html=True)
        if sc.err:
            st.caption(f":orange[{sc.err}]")
        if table.empty:
            st.caption("First scan running: one request per symbol." if sc.running or not at else
                       "Nothing could be scanned. Check the connection to the data source.")
            return
        cnt = table.action.value_counts()
        st.caption(" · ".join(f"{int(cnt.get(a, 0))} {ACT_TEXT[a].lower()}" for a in smc.ACTION_RANK)
                   + (f" · {len(sc.failed)} failed" if sc.failed else ""))
        keep = {SHOW[0]: ["BUY ZONE", "LIMIT ORDER"], SHOW[1]: ["BUY ZONE", "LIMIT ORDER", "WATCH"]}.get(show)
        view = table if keep is None else table[table.action.isin(keep)]
        view = view[(view.score >= min_score) | view.entry.isna()]
        if view.empty:
            st.info("No coin has a complete setup on this timeframe right now. That is a normal answer: the "
                    "model needs a sweep, a break and a gap in sequence. Try another timeframe or a wider list.")
        else:
            top = view.head(12)
            lvs = dsh._bulk_live(ctx, list(top.symbol), fallback=list(top.symbol)[:6])
            st.markdown('<div class="smc-grid">' + "".join(
                coin_card(r, ctx.T, ctx.cur, _price(lvs.get(r.symbol, {}))) for r in top.itertuples()) + "</div>",
                unsafe_allow_html=True)
            st.caption(f"Live prices on {sum(_price(lvs.get(x, {})) is not None for x in top.symbol)} of {len(top)} "
                       "cards, refreshed every 8 seconds. The setups themselves change only when a candle closes.")
        with st.expander(f"Full table ({len(table)})"):
            t = table.drop(columns=["closes", "_rank", "headline", "tf"])
            st.dataframe(t, hide_index=True, width="stretch", column_config={
                "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
                "risk_pct": st.column_config.NumberColumn("Stop %", format="%.1f"),
                "rr": st.column_config.NumberColumn("T2 in R", format="%.1f"),
                "to_entry_pct": st.column_config.NumberColumn("To entry %", format="%+.1f"),
                "next_break_pct": st.column_config.NumberColumn("To next break %", format="%+.1f")})
            st.download_button("Download (CSV)", t.to_csv(index=False).encode(), f"mizan_smc_{tf}.csv", "text/csv",
                               key=f"smc_csv_{key}")
    _live()


def breakout_view(ctx) -> None:
    import dashboard as dsh
    tf, scope, _, cap = _scan_controls(ctx, "bo", False)
    sc = get_scan(ctx, scope, tf, cap)
    near = st.slider("“About to break” means within this % of the level", 0.5, 10.0, 3.0, 0.5, key="smc_bo_near")

    @dsh.live_fragment(8)
    def _live():
        with sc.lock:
            t, at = sc.table.copy(), sc.at
        i, n = sc.progress
        st.markdown(dsh.badge(f"SCANNING {i}/{n}" if sc.running else (f"{len(t)} scanned · {dsh.ago(at)}" if at
                                                                      else "WAITING"),
                              "neutral" if sc.running else "live"), unsafe_allow_html=True)
        if t.empty:
            st.caption("Scan running…" if sc.running or not at else "Nothing could be scanned.")
            return
        cfg = {"symbol": "Symbol", "breakout": "Status", "last_break": "Last break", "action": "Action",
               "structure": "Structure", "zone": "Zone", "sweep": "Last sweep",
               "price": st.column_config.NumberColumn("Price", format="%.6g"),
               "breakout_level": st.column_config.NumberColumn("Broke above", format="%.6g"),
               "next_break": st.column_config.NumberColumn("Breaks above", format="%.6g"),
               "next_break_pct": st.column_config.NumberColumn("Away %", format="%+.1f"),
               "liq_above": st.column_config.NumberColumn("Liquidity target", format="%.6g"),
               "liq_below": st.column_config.NumberColumn("Liquidity below", format="%.6g")}
        hold = t[t.breakout.isin(["HOLDING", "RETEST HELD"])]
        fake = t[t.breakout.isin(["FAILED", "LOST"])]
        soon = t[(t.next_break_pct > 0) & (t.next_break_pct <= near)].sort_values("next_break_pct")
        a, b = st.columns(2)
        with a:
            st.markdown(f"**Broke out and holding ({len(hold)})**")
            st.caption("A close above a swing high that has not been lost. RETEST HELD is the stronger one.")
            st.dataframe(hold[["symbol", "breakout", "price", "breakout_level", "liq_above", "last_break", "action"]],
                         hide_index=True, width="stretch", column_config=cfg)
        with b:
            st.markdown(f"**Fake-outs ({len(fake)})**")
            st.caption("Closed back under the level: the high was a liquidity grab. No buy until it is reclaimed.")
            st.dataframe(fake[["symbol", "breakout", "price", "breakout_level", "liq_below", "last_break"]],
                         hide_index=True, width="stretch", column_config=cfg)
        st.markdown(f"**About to break ({len(soon)})**")
        st.caption("Price is under its last swing high by the % shown. The break needs a CLOSE above the level, "
                   "not a wick. The liquidity target is the next resting high above it.")
        st.dataframe(soon[["symbol", "structure", "price", "next_break", "next_break_pct", "liq_above", "zone",
                           "sweep"]], hide_index=True, width="stretch", column_config=cfg)
    _live()
    an = None
    try:
        an = analyse_symbol(ctx, ctx.symbol, tf)
    except Exception:
        pass
    if an is not None and not an.error:
        bo = an.breakout
        st.markdown(f"#### {ctx.symbol} on {smc.TF_LABEL.get(tf, tf)} candles")
        if bo.get("status"):
            box = {"HOLDING": st.success, "RETEST HELD": st.success, "FAILED": st.warning, "LOST": st.warning,
                   "RECLAIMED": st.info, "PULL-BACK": st.info}[bo["status"]]
            box(f"**{bo['status']}**: {bo['kind']} above {px(bo['level'])} on {bo['when']}. It {bo['text']} "
                f"Measured-move target {px(bo['target'])} (the height of the leg added to the level).")
        else:
            st.info("No close above a swing high in the last 15 candles.")
        if np.isfinite(bo.get("next_level", np.nan)):
            st.markdown(f"Next level: a close above **{px(bo['next_level'])}** would be a {bo['next_kind']}"
                        + (f". First liquidity target **{px(bo['next_target'])}**" if np.isfinite(bo["next_target"]) else "")
                        + f", measured move **{px(bo['next_measured'])}**.")


def _stats_table(tb: pd.DataFrame) -> None:
    st.dataframe(tb, hide_index=True, width="stretch", column_config={
        "setups": "Group", "trades": "Trades", "won": st.column_config.NumberColumn("Won %", format="%.0f"),
        "avg_r": st.column_config.NumberColumn("Avg R", format="%+.2f"),
        "pf": st.column_config.NumberColumn("Profit factor", format="%.2f"),
        "total_r": st.column_config.NumberColumn("Total R", format="%+.1f"),
        "oos_trades": "Later 40%: trades", "oos_r": st.column_config.NumberColumn("Later 40%: avg R", format="%+.2f"),
        "coins_positive": "Symbols positive"})


def backtest_view(ctx) -> None:
    st.markdown("#### The same rules, replayed candle by candle")
    st.caption("Limit at the top of the gap, stop under the swept low, half off at target 1 then break-even, "
               "the rest at target 2 or out after the time limit. Fees and slippage included. One trade at a time.")
    c = st.columns([2.2, 2])
    with c[0]:
        tf = _tf_pick(ctx, "smc_bt_tf", TF_CRYPTO, "Daily")
    try:
        an = analyse_symbol(ctx, ctx.symbol, tf)
    except Exception as e:
        an = None
        st.error(f"Couldn't load {ctx.symbol} ({type(e).__name__}).")
    if an is not None and not an.error:
        tr, fn = smc.trades(an), smc.funnel(an)
        s = smc.stats(tr)
        st.markdown(f"**{ctx.symbol}, {smc.TF_LABEL.get(tf, tf)}, {len(an.d)} candles:** {fn['setups']} setups → "
                    f"{fn['filled']} filled, {fn['skipped']} not tradable (stop too wide or fees), "
                    f"{fn['ran_away']} ran without a pull-back, {fn['expired']} expired.")
        if s["n"]:
            st.markdown(f"Closed trades: **{s['n']}**, won **{s['win']:.0f}%**, average **{s['avg_r']:+.2f}R**, "
                        f"total **{s['total_r']:+.1f}R**, worst {s['worst']:+.2f}R.")
            st.dataframe(tr.drop(columns=["arm_i", "symbol", "sweep", "kind", "zone"]), hide_index=True,
                         width="stretch", column_config={"ret": st.column_config.NumberColumn("Return %", format="%+.2f"),
                                                         "r": st.column_config.NumberColumn("R", format="%+.2f")})
        else:
            st.caption("No closed trade in this history.")
        if s["n"] < 20:
            st.warning(f"{s['n']} trades is far too few to judge a rule. Read it as an example of how the trades "
                       "play out, not as a win rate.")
    hits = [x for k, x in _SCANS.items() if x.at and len(x.trades) and k.startswith(ctx.mkt.key + ":")]
    if hits:
        sc = max(hits, key=lambda x: x.at)
        tb = sc.trades.copy()
        tb["oos"] = False
        for _, g in tb.groupby("symbol"):
            tb.loc[g.index[int(len(g) * smc.IS_FRAC):], "oos"] = True
        f = sc.funnel
        st.markdown(f"#### Across the last scan ({tb.symbol.nunique()} symbols, {smc.TF_LABEL.get(sc.tf, sc.tf)})")
        st.caption(f"{f.get('setups', 0)} setups → {f.get('filled', 0)} filled, {f.get('skipped', 0)} not "
                   f"tradable, {f.get('ran_away', 0)} ran away, {f.get('expired', 0)} expired. "
                   "“Later 40%” = each symbol's most recent trades, as a rough check that the result is not "
                   "only from one old period.")
        _stats_table(smc.study_table(tb))
    st.markdown("#### Largest test so far: 12 pairs of real intraday candles, every setup against the two filters")
    ev = pd.DataFrame(smc.EVIDENCE, columns=["Rules", "Part of the history", "Trades", "Won %", "Avg R", "Profit factor"])
    st.dataframe(ev, hide_index=True, width="stretch", column_config={
        "Won %": st.column_config.NumberColumn(format="%.1f"), "Avg R": st.column_config.NumberColumn(format="%+.2f"),
        "Profit factor": st.column_config.NumberColumn(format="%.2f")})
    st.warning(smc.EVIDENCE_NOTE + " The data is one 20-day window of January 2018 (ten alt/BTC pairs) and 11 days of "
               "late 2025 (BTC and XRP against USDT): a narrow sample. Run `python smc.py --research FOLDER` on your "
               "own 5-minute files to repeat it.")
    st.markdown("#### Bundled study: real daily candles of PORTAL, XAI, PIXEL")
    try:
        tr, fun = data.memo(("smc_study",), lambda: smc.study("."))
        st.dataframe(fun, hide_index=True, width="stretch")
        _stats_table(smc.study_table(tr))
        st.caption(f"{len(tr)} closed trades on 3 coins. That is not evidence of an edge in either direction. "
                   "Open “Every coin”, let a scan finish, and this page adds the replay across that whole list.")
    except Exception as e:
        st.caption(f"The bundled study could not run here ({type(e).__name__}).")


def _calc_row(an: smc.Analysis, capital: float, risk: float, max_pos: float, ctx) -> dict:
    r = smc.row(an)
    st_ = an.setup
    m = (smc.money(st_.entry, st_.stop, st_.t1, st_.t2, capital, risk, max_pos, ctx.mkt.key, ctx.mkt.fractional)
         if st_ is not None else smc.money(np.nan, np.nan, np.nan, np.nan, capital, risk))
    s = smc.stats(smc.trades(an))
    return dict(r, **m, tested=s["n"], tested_win=s["win"], tested_r=s["avg_r"],
                per_trade=s["avg_r"] * capital * risk / 100 if s["n"] else np.nan)


def calculator_view(ctx) -> None:
    cur, T = ctx.cur, ctx.T
    st.markdown("#### Profit calculator")
    st.caption("Type your capital. The calculator sizes every open SMC setup for it on each timeframe, after fees, "
               "and names the one to prefer. Profit figures are what the plan pays IF the target is reached; the "
               "loss figure is what it costs if the stop is hit.")
    c = st.columns([1.3, 1, 1, 1.2])
    capital = float(c[0].number_input(f"Your capital ({cur})", 10.0, 1e12, float(ctx.account), 50.0, key="smc_calc_cap"))
    risk = float(c[1].number_input("Risk per trade (%)", 0.1, 10.0, float(min(max(ctx.risk_pct, 0.1), 10.0)), 0.1,
                                   key="smc_calc_risk", help="The share of your capital you lose if the stop is hit."))
    max_pos = float(c[2].number_input("Largest position (%)", 1.0, 100.0, float(ctx.max_pos), 1.0, key="smc_calc_pos",
                                      help="The most of your capital that goes into one trade."))
    sym = c[3].text_input("Symbol", value=ctx.symbol, key="smc_calc_sym").strip().upper() or ctx.symbol
    if risk > 2:
        st.warning(f"{risk:g}% risk per trade means ten losses in a row cost about {100 - 100 * (1 - risk / 100) ** 10:.0f}% "
                   "of the capital. Most traders stay at 1% or under.")
    tfs = list(TF_CRYPTO.items()) if ctx.is_crypto else [("Daily", "1d")]
    rows = []
    with st.spinner(f"Reading {sym} on {len(tfs)} timeframe{'s' if len(tfs) > 1 else ''}…"):
        for label, tf in tfs:
            try:
                an = analyse_symbol(ctx, sym, tf)
                if an.error:
                    rows.append(dict(tf_label=label, action="NO DATA", headline=an.error, score=0, entry=np.nan, units=0))
                else:
                    rows.append(dict(_calc_row(an, capital, risk, max_pos, ctx), tf_label=label))
            except Exception as e:
                rows.append(dict(tf_label=label, action="NO DATA", headline=f"couldn't load ({type(e).__name__})",
                                 score=0, entry=np.nan, units=0))
    import dashboard as dsh

    @dsh.live_fragment(ctx.live_every)
    def _strip():
        lv = dsh.live_quote(ctx, sym)
        p_ = _price(lv)
        st.markdown(f'<div class="smc-live"><div class="p"><span>{sym} live price, {cur}</span><b>'
                    f'{px(p_) if p_ else "n/a"}</b></div><div class="d">{"" if p_ else "No live feed right now: "}'
                    f'{f"With your capital that buys <b>{capital * max_pos / 100 / p_:,.6g}</b> {ctx.mkt.unit} at most ({max_pos:g}% position limit)." if p_ else "sizes below use the setup entry price."}'
                    f'</div><div class="src"><span class="dot{"" if p_ else " off"}"></span>{lv.get("source", "") if p_ else "no live feed"}</div></div>',
                    unsafe_allow_html=True)
    _strip()
    best = smc.best_pick(rows)
    if best is not None:
        st.markdown(
            f'<div class="smc-hero buy"><div class="smc-top"><div class="smc-id"><b>{sym}: use the {best["tf_label"]} setup</b>'
            f'<span>{best["model"]}, score {best["score"]} (grade {best["grade"]}). {ACT_TEXT[best["action"]]} at '
            f'{px(best["entry"])}, stop {px(best["stop"])}, targets {px(best["t1"])} and {px(best["t2"])}.</span></div>'
            f'<div class="smc-right"><div class="smc-ring" style="--v:{best["score"]}"><i>{best["score"]}</i></div></div></div>'
            f'<div class="smc-calc"><div><span>Buy</span><b>{best["units"]:,.6g} {ctx.mkt.unit}</b><small>{cur} {best["cost"]:,.2f}'
            f' of your {cur} {capital:,.0f}</small></div>'
            f'<div class="s"><span>If the stop is hit</span><b>−{cur} {best["loss"]:,.2f}</b><small>−{best["pct_loss"]:.2f}% of capital</small></div>'
            f'<div class="t"><span>If only target 1 is reached</span><b>+{cur} {best["gain1"]:,.2f}</b><small>half sold, rest out at break-even</small></div>'
            f'<div class="t"><span>If target 2 is reached</span><b>+{cur} {best["gain2"]:,.2f}</b><small>+{best["pct2"]:.2f}% of capital, '
            f'{best["rr"]:.1f}× the loss</small></div></div></div>', unsafe_allow_html=True)
        if best["capped"]:
            st.caption(f"The position is capped at {max_pos:g}% of your capital, so the loss at the stop is smaller than "
                       f"{risk:g}%. Raise “Largest position” to use the full risk.")
    else:
        st.info(f"{sym} has no open SMC setup on any timeframe right now, so there is nothing to size. "
                "The table shows what each timeframe is waiting for. The list under it sizes the open setups of "
                "the coins you have scanned.")
    tbl = pd.DataFrame([dict(Timeframe=r["tf_label"], Action=ACT_TEXT.get(r["action"], r["action"].title()),
                             Score=r.get("score", 0), Entry=r.get("entry", np.nan), Stop=r.get("stop", np.nan),
                             Cost=r.get("cost", np.nan) if r.get("units", 0) else np.nan,
                             Loss=-r.get("loss", np.nan) if r.get("units", 0) else np.nan,
                             T1=r.get("gain1", np.nan) if r.get("units", 0) else np.nan,
                             T2=r.get("gain2", np.nan) if r.get("units", 0) else np.nan,
                             Tested=r.get("tested", 0), Won=r.get("tested_win", np.nan), AvgR=r.get("tested_r", np.nan),
                             PerTrade=r.get("per_trade", np.nan), Now=r.get("headline", "")) for r in rows])
    money_fmt = st.column_config.NumberColumn
    cfg = {"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
           "Entry": money_fmt("Entry", format="%.6g"), "Stop": money_fmt("Stop", format="%.6g"),
           "Cost": money_fmt(f"Costs ({cur})", format="%.2f"), "Loss": money_fmt(f"At the stop ({cur})", format="%+.2f"),
           "T1": money_fmt(f"At target 1 ({cur})", format="%+.2f"), "T2": money_fmt(f"At target 2 ({cur})", format="%+.2f"),
           "Tested": money_fmt("Past trades", help="Closed trades of these rules on this symbol and timeframe in the loaded history."),
           "Won": money_fmt("Won %", format="%.0f"), "AvgR": money_fmt("Avg R", format="%+.2f"),
           "PerTrade": money_fmt(f"Past average per trade ({cur})", format="%+.2f",
                                 help="Average R of the past trades × the money you risk per trade."),
           "Now": st.column_config.TextColumn("What it says now", width="large")}
    st.markdown(f"**{sym} on every timeframe, sized for {cur} {capital:,.0f} at {risk:g}% risk**")
    st.dataframe(tbl, hide_index=True, width="stretch", column_config=cfg)
    enough = [r for r in rows if r.get("tested", 0) >= 20]
    if enough:
        top = max(enough, key=lambda r: r["tested_r"])
        st.caption(f"By past results the {top['tf_label']} timeframe did best on {sym}: {top['tested']} trades, "
                   f"{top['tested_win']:.0f}% won, {top['tested_r']:+.2f}R on average "
                   f"({cur} {top['per_trade']:+,.2f} per trade at your risk). Past results do not repeat on demand.")
    else:
        st.caption("No timeframe has 20 past trades on this symbol, so the pick above goes by the setup score, not by "
                   "past results. The “Past average per trade” column is an example, not an expectation.")

    # every open setup from the scans already run (Every coin / Small trades), sized for this capital
    st.markdown("#### Every open setup you have scanned, sized for your capital")
    parts = []
    for k, sc in list(_SCANS.items()):
        if k.startswith(ctx.mkt.key + ":") and sc.at and len(sc.table):
            with sc.lock:
                t = sc.table[sc.table.action.isin(smc.TRADABLE) & sc.table.entry.notna()].copy()
            t["Timeframe"] = smc.TF_LABEL.get(sc.tf, sc.tf)
            parts.append(t)
    if not parts or not sum(len(p) for p in parts):
        st.caption("Nothing yet. Open “Every coin” or “Small trades”, pick a timeframe and let the scan finish; do "
                   "that for each timeframe you want compared. Their open setups then appear here, ranked.")
        return
    allr = pd.concat(parts, ignore_index=True).drop_duplicates(["symbol", "Timeframe"])
    m = [smc.money(r.entry, r.stop, r.t1, r.t2, capital, risk, max_pos, ctx.mkt.key, ctx.mkt.fractional)
         for r in allr.itertuples()]
    for col in ("units", "cost", "loss", "gain1", "gain2", "rr"):
        allr[col] = [x[col] for x in m]
    allr = allr[allr.units > 0].sort_values(["score", "rr"], ascending=False).reset_index(drop=True)
    if allr.empty:
        st.caption("The scanned setups are too large for this capital (a whole share costs more than the position limit).")
        return
    b = allr.iloc[0]
    st.success(f"Best open setup in your scans: **{b.symbol}, {b.Timeframe}** ({b.model}, score {int(b.score)}). "
               f"Buy {b.units:,.6g} at {px(b.entry)} = {cur} {b.cost:,.2f}. Stop {px(b.stop)}: −{cur} {b.loss:,.2f}. "
               f"Target 1 {px(b.t1)}: +{cur} {b.gain1:,.2f}. Target 2 {px(b.t2)}: +{cur} {b.gain2:,.2f}.")
    by_tf = allr.groupby("Timeframe").agg(setups=("symbol", "count"), score=("score", "mean"),
                                          loss=("loss", "mean"), gain2=("gain2", "mean")).reset_index()
    st.dataframe(by_tf, hide_index=True, width="stretch", column_config={
        "setups": "Open setups", "score": money_fmt("Average score", format="%.0f"),
        "loss": money_fmt(f"Average loss at the stop ({cur})", format="%.2f"),
        "gain2": money_fmt(f"Average profit at target 2 ({cur})", format="%+.2f")})
    show = allr[["symbol", "Timeframe", "action", "score", "model", "entry", "stop", "t1", "t2", "cost", "loss",
                 "gain1", "gain2", "rr"]].assign(loss=lambda x: -x.loss, action=lambda x: x.action.map(ACT_TEXT))
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "symbol": "Symbol", "action": "Action", "model": "Setup",
        "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
        "entry": money_fmt("Entry", format="%.6g"), "stop": money_fmt("Stop", format="%.6g"),
        "t1": money_fmt("Target 1", format="%.6g"), "t2": money_fmt("Target 2", format="%.6g"),
        "cost": money_fmt(f"Costs ({cur})", format="%.2f"), "loss": money_fmt(f"At the stop ({cur})", format="%+.2f"),
        "gain1": money_fmt(f"At target 1 ({cur})", format="%+.2f"),
        "gain2": money_fmt(f"At target 2 ({cur})", format="%+.2f"),
        "rr": money_fmt("Profit ÷ loss", format="%.1f")})
    st.caption("Ranked by setup score, then by profit at target 2 per unit of loss. These are separate trades: "
               "taking several at once multiplies the risk, so the losses add up if they all stop out. "
               "Fees and stop slippage are included; a gap through the stop can lose more.")
    _ = T


GUIDE = (
    ("Swing high / swing low", "A high with lower highs on both sides (or a low with higher lows). It counts only "
     "after the candles on its right have closed, so the newest swing is always a few candles old. HH, HL, LH, LL "
     "say whether it is higher or lower than the swing before it."),
    ("Break of structure (BOS)", "A candle CLOSES beyond the last swing in the direction the market was already "
     "going. The trend continues. A wick through the level does not count."),
    ("Change of character (CHoCH)", "A candle closes beyond the last swing AGAINST the trend: the first close "
     "above a lower high in a downtrend. It is the earliest sign that control changed hands, and it is wrong often "
     "enough that it needs the other steps."),
    ("Liquidity", "Stop orders collect just above swing highs (buy-side) and just under swing lows (sell-side). "
     "Two or more swings at the same price, equal highs or equal lows, are a bigger pool. Price is drawn to them."),
    ("Liquidity sweep", "A candle trades through a swing low, takes the stops, and closes back above it (or is "
     "reclaimed by a close within two candles). Sellers were trapped. The same above a high traps buyers: for a "
     "spot trader that is a place to take profit, not to buy."),
    ("Fair value gap (FVG)", "Three candles where the third candle's low is above the first candle's high. Price "
     "moved so fast that nothing traded in between. Price often comes back to that gap before it continues, which "
     "is why the entry is a limit order at the top of the gap."),
    ("Order block", "The last down candle before the move that broke structure. Used as the entry zone when the "
     "move left no gap. It scores lower than a gap."),
    ("Premium and discount", "The middle of the last 50 candles' range is equilibrium. Under it is discount, where "
     "longs have room to the range high. Above it is premium, where a long is paying up."),
    ("The trade", "Entry: limit at the top of the gap. Stop: under the swept low minus a quarter of the average "
     "candle range. Target 1: the nearest resting high 1R to 3R away, sell half and move the stop to break-even. "
     "Target 2: the next resting high, sell the rest. Cancel the limit if price reaches target 1 without it."),
    ("What this is not", "It does not see orders, institutions or intent: it reads price candles with fixed rules. "
     "The bundled back-test is far too small to prove an edge. Spot only, so a bearish read means stand aside."),
)


def guide_view(ctx) -> None:
    st.markdown('<div class="smc-guide">' + "".join(f"<div><b>{k}</b><p>{v}</p></div>" for k, v in GUIDE) + "</div>",
                unsafe_allow_html=True)


def render(ctx) -> None:
    st.markdown(css(ctx.T), unsafe_allow_html=True)
    st.markdown("### Smart money desk")
    st.caption("Market structure read from completed candles: liquidity sweep, change of character, fair value gap, "
               "then the order with its stop and targets. Spot only, long setups; a bearish read means no buy.")
    smc.STRICT = st.toggle(
        "Strict filter: only setups that agree with the trend, and not bought in premium", value=True, key="smc_strict",
        help="On (v4.18): a long setup is skipped when the bigger picture is not up (intraday: the higher-timeframe "
             "structure; daily: refused when the 50-day trend is down), when this timeframe's own swing structure is "
             "not up (a bounce inside a downtrend), or when the entry sits in the top 38% of the 50-candle range. "
             "Off: every setup, as in v4.15. Tested figures for all three are in the Back-test view.")
    st.caption(f":orange[Tested honestly: in the largest test so far (356 real intraday trades) these rules lost money. "
               f"Won {smc.EVIDENCE[1][3]:.0f}% with every setup, {smc.EVIDENCE[3][3]:.0f}% with the v4.16 filter, "
               f"{smc.EVIDENCE[5][3]:.0f}% with trend agreement (about break-even, on only 26 trades). No rule here is "
               "a proven edge. Use the desk to read structure and plan levels; paper-trade before risking money. "
               "Details: Back-test.]")
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="smc_view", label_visibility="collapsed") or VIEWS[0]
    if view == VIEWS[0]:
        coin_view(ctx)
    elif view == VIEWS[1]:
        scan_view(ctx)
    elif view == VIEWS[2]:
        st.markdown(f"#### {ctx.symbol}: small-trade read")
        coin_view(ctx, small=True) if ctx.is_crypto else None
        st.markdown("#### Small trades across a list")
        scan_view(ctx, small=True)
    elif view == "Profit calculator":
        calculator_view(ctx)
    elif view == "Breakouts & targets":
        breakout_view(ctx)
    elif view == "Back-test":
        backtest_view(ctx)
    else:
        guide_view(ctx)
