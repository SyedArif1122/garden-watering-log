"""Repeat trading: buy the dip, take a fixed profit, wait for the next dip, buy again.

Rules (all decided with prices known at the time, no look-ahead):
- Entry "dip": a buy limit order sits at (highest high of the last `lookback` bars) × (1 − dip%).
  If a bar trades down to it, you are filled at that price (or at the open, if it opened lower).
- Entry "signal": buy at the next open after a day with a Buy signal (score ≥ +2).
- Filters (checked on the previous close): only while price is above its 200-day average
  (long-term uptrend), and never right after an Exit signal (score ≤ −2).
- Exit: a sell limit at buy × (1 + take-profit%); optional stop-loss % below the buy; optional
  time limit. If the stop and the target are both touched in one bar, it counts as the stop.
- One position at a time, the same amount invested each cycle (profits are not reinvested).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import engine


@dataclass
class Cycle:
    buy_i: int
    buy: float
    sell_i: int
    sell: float
    shares: float
    pnl: float            # after costs, in money
    pnl_pct: float
    reason: str           # target / stop / time / open
    bars: int
    worst_pct: float      # deepest dip below the buy price while holding


@dataclass
class Result:
    cycles: list[Cycle] = field(default_factory=list)
    open: Cycle | None = None
    buy_line: np.ndarray = field(default_factory=lambda: np.array([]))
    allowed: np.ndarray = field(default_factory=lambda: np.array([]))
    total: float = 0.0
    wins: int = 0
    losses: int = 0
    win_rate: float = float("nan")
    avg_days: float = float("nan")
    max_days: int = 0
    worst_cycle: float = 0.0
    worst_dip: float = 0.0
    in_market_pct: float = 0.0
    buy_hold: float = float("nan")
    last_year_total: float = 0.0
    last_year_cycles: int = 0
    next_buy: float = float("nan")       # where tomorrow's buy order would sit (if flat)
    next_sell: float = float("nan")      # where the sell order sits (if holding)
    next_stop: float = float("nan")
    filter_ok: bool = True
    filter_why: str = ""


def _shares(capital: float, price: float, cost: float, lot: int, fractional: bool) -> float:
    raw = capital / (price * (1 + cost))
    if fractional:
        return float(np.floor(raw * 1e6) / 1e6)
    lot = max(1, int(lot))
    return float(int(raw // lot) * lot)


def run(d: pd.DataFrame, capital: float, dip_pct: float, tp_pct: float, sl_pct: float = 0.0,
        max_bars: int = 0, lookback: int = 20, entry: str = "dip", trend_filter: bool = True,
        avoid_exit: bool = True, cost_pct: float = 0.2, lot: int = 1, fractional: bool = False,
        start: int = 0) -> Result:
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sc = d["score"].to_numpy(float)
    sma = d["sma200"].to_numpy(float) if "sma200" in d else np.full(len(d), np.nan)
    n, cost = len(d), cost_pct / 100
    hi = pd.Series(h).rolling(lookback, min_periods=max(3, lookback // 2)).max().shift(1).to_numpy()
    buy_line = hi * (1 - dip_pct / 100)
    ok = np.ones(n, bool)                                   # filters, as known at the previous close
    prev_c, prev_sma, prev_sc = np.r_[np.nan, c[:-1]], np.r_[np.nan, sma[:-1]], np.r_[np.nan, sc[:-1]]
    if trend_filter:
        ok &= ~(np.isfinite(prev_sma) & (prev_c <= prev_sma))
    if avoid_exit:
        ok &= ~(np.isfinite(prev_sc) & (prev_sc <= engine.SELL))
    res = Result(buy_line=buy_line, allowed=ok)
    pos = None
    held = 0
    for t in range(max(start, 1), n):
        if pos is None:
            fill = np.nan
            if not ok[t]:
                continue
            if entry == "signal":
                if np.isfinite(prev_sc[t]) and prev_sc[t] >= engine.BUY:
                    fill = o[t]
            elif np.isfinite(buy_line[t]) and l[t] <= buy_line[t]:
                fill = min(o[t], buy_line[t])
            if np.isfinite(fill) and fill > 0:
                sh = _shares(capital, fill, cost, lot, fractional)
                if sh > 0:
                    pos = dict(i=t, px=fill, sh=sh, tp=fill * (1 + tp_pct / 100),
                               sl=fill * (1 - sl_pct / 100) if sl_pct > 0 else -np.inf, low=l[t])
            continue
        held += 1
        pos["low"] = min(pos["low"], l[t])
        out = None
        if o[t] <= pos["sl"]:
            out = (o[t], "stop")
        elif o[t] >= pos["tp"]:
            out = (o[t], "target")
        elif l[t] <= pos["sl"]:
            out = (pos["sl"], "stop")
        elif h[t] >= pos["tp"]:
            out = (pos["tp"], "target")
        elif max_bars and t - pos["i"] >= max_bars:
            out = (c[t], "time")
        if out:
            res.cycles.append(_close(pos, t, out[0], out[1], cost))
            pos = None
    if pos is not None:
        res.open = _close(pos, n - 1, c[-1], "open", cost)
        res.next_sell, res.next_stop = pos["tp"], pos["sl"] if np.isfinite(pos["sl"]) else np.nan
    else:
        top = np.nanmax(h[-lookback:]) if n >= 3 else np.nan
        res.next_buy = top * (1 - dip_pct / 100) if entry == "dip" else np.nan
    # today's filter, for tomorrow's order
    why = []
    if trend_filter and np.isfinite(sma[-1]) and c[-1] <= sma[-1]:
        why.append("price is below its 200-day average (long-term downtrend)")
    if avoid_exit and np.isfinite(sc[-1]) and sc[-1] <= engine.SELL:
        why.append("today's signal says Exit")
    if entry == "signal" and not (np.isfinite(sc[-1]) and sc[-1] >= engine.BUY):
        why.append("there is no Buy signal today")
    res.filter_ok, res.filter_why = not why, "; ".join(why)
    _summarise(res, d, capital, cost, lot, fractional, start, held)
    return res


def _close(pos: dict, t: int, px: float, reason: str, cost: float) -> Cycle:
    sh = pos["sh"]
    pnl = sh * px * (1 - cost) - sh * pos["px"] * (1 + cost)
    return Cycle(pos["i"], pos["px"], t, px, sh, pnl, pnl / (sh * pos["px"]) * 100, reason, t - pos["i"],
                 (pos["low"] / pos["px"] - 1) * 100)


def _summarise(res: Result, d: pd.DataFrame, capital: float, cost: float, lot: int, fractional: bool,
               start: int, held: int) -> None:
    cy = res.cycles
    res.total = float(sum(x.pnl for x in cy))
    res.wins = sum(1 for x in cy if x.pnl > 0)
    res.losses = len(cy) - res.wins
    if cy:
        res.win_rate = res.wins / len(cy) * 100
        res.avg_days = float(np.mean([x.bars for x in cy]))
        res.max_days = int(max(x.bars for x in cy))
        res.worst_cycle = float(min(x.pnl for x in cy))
        res.worst_dip = float(min(x.worst_pct for x in cy))
    if res.open:
        res.worst_dip = min(res.worst_dip, res.open.worst_pct)
        res.max_days = max(res.max_days, res.open.bars)
    span = len(d) - max(start, 1)
    res.in_market_pct = held / span * 100 if span > 0 else 0.0
    s0 = max(start, 1)
    first = float(d["open"].iloc[s0]) if len(d) > s0 else np.nan
    if first > 0:
        sh = _shares(capital, first, cost, lot, fractional)
        res.buy_hold = sh * float(d["close"].iloc[-1]) * (1 - cost) - sh * first * (1 + cost)
    cut = d["date"].max() - pd.DateOffset(years=1)
    recent = [x for x in cy if d["date"].iloc[x.sell_i] >= cut]
    res.last_year_total = float(sum(x.pnl for x in recent))
    res.last_year_cycles = len(recent)


def table(res: Result, d: pd.DataFrame) -> pd.DataFrame:
    rows = [dict(buy_date=d["date"].iloc[x.buy_i].strftime("%d %b %Y"), buy=x.buy,
                 sell_date=d["date"].iloc[x.sell_i].strftime("%d %b %Y") if x.reason != "open" else "still holding",
                 sell=x.sell, days=x.bars, result=x.pnl, result_pct=x.pnl_pct, worst_dip=x.worst_pct,
                 how={"target": "Profit taken", "stop": "Stop-loss", "time": "Time limit", "open": "Open"}[x.reason])
            for x in res.cycles + ([res.open] if res.open else [])]
    return pd.DataFrame(rows)[::-1].reset_index(drop=True) if rows else pd.DataFrame()


def grid(d: pd.DataFrame, capital: float, dips=(2, 3, 5, 7, 10), tps=(2, 3, 5, 8, 12), **kw) -> pd.DataFrame:
    """Total profit for each dip% × take-profit% pair, other settings unchanged."""
    out = []
    for dp in dips:
        for tp in tps:
            r = run(d, capital, dp, tp, **kw)
            out.append(dict(dip=dp, tp=tp, total=r.total, cycles=len(r.cycles), win_rate=r.win_rate))
    return pd.DataFrame(out)
