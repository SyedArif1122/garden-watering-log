"""Profit planner: turn "I have X to invest, buy at A, sell at B" into a full plan, and check it
against this symbol's own history.

Two styles:
- Quick profit: a small, fixed target (e.g. +PKR 1,000 to 2,000) reached in days.
- Long term: a bigger target over months, only in a healthy long-term uptrend.

The replay buys the next open after every matching past day and asks: with this exact target
and stop (in %), which came first, and how many days did it take? Costs are included. A day
where both the target and the stop were touched counts as a loss (we can't know which came first).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import engine


def shares_for(capital: float, price: float, lot: int = 1, fractional: bool = False,
               cost_pct: float = 0.2) -> float:
    """Most shares the capital buys after the buy-side cost, in whole lots."""
    if price <= 0 or capital <= 0:
        return 0.0
    raw = capital / (price * (1 + cost_pct / 100))
    if fractional:
        return math.floor(raw * 1e6) / 1e6
    lot = max(1, int(lot))
    return float(int(raw // lot) * lot)


def round_tick(x: float, tick: float, up: bool) -> float:
    if tick <= 0:
        return x
    n = x / tick
    return round((math.ceil(n - 1e-9) if up else math.floor(n + 1e-9)) * tick, 10)


def net_result(shares: float, buy: float, sell: float, cost_pct: float) -> tuple[float, float]:
    """(net profit or loss after costs on both sides, total costs)."""
    c = cost_pct / 100
    costs = shares * buy * c + shares * sell * c
    return shares * (sell - buy) - costs, costs


def sell_price_for_profit(shares: float, buy: float, profit: float, cost_pct: float, tick: float) -> float:
    """Lowest sell price (on the tick grid) that makes `profit` after costs."""
    if shares <= 0:
        return float("nan")
    c = cost_pct / 100
    p = (profit + shares * buy * (1 + c)) / (shares * (1 - c))
    return round_tick(p, tick, up=True)


def replay(d: pd.DataFrame, idx, tp_pct: float, sl_pct: float, hold: int, cost_pct: float) -> pd.DataFrame:
    """Buy the next open after each bar in idx; exit at +tp_pct, -sl_pct or after `hold` bars."""
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, rows = len(d), []
    cc = cost_pct / 100
    for i in idx:
        i = int(i)
        if i + 1 >= n:
            continue
        e = o[i + 1]
        if not (e > 0):
            continue
        tp, sl = e * (1 + tp_pct / 100), e * (1 - sl_pct / 100)
        last = min(i + hold, n - 1)
        out, px, bars = "time", c[last], last - i
        for k in range(i + 1, last + 1):
            if k > i + 1 and o[k] <= sl:                       # gapped through the stop
                out, px, bars = "stop", o[k], k - i
                break
            if k > i + 1 and o[k] >= tp:                       # gapped through the target
                out, px, bars = "target", o[k], k - i
                break
            hit_t, hit_s = h[k] >= tp, l[k] <= sl
            if hit_s:                                          # includes same-bar ties: count as a loss
                out, px, bars = "stop", sl, k - i
                break
            if hit_t:
                out, px, bars = "target", tp, k - i
                break
        unfinished = out == "time" and i + hold > n - 1
        ret = (px * (1 - cc)) / (e * (1 + cc)) - 1
        rows.append(dict(i=i, outcome=out, bars=bars, ret_pct=ret * 100, unfinished=unfinished))
    return pd.DataFrame(rows, columns=["i", "outcome", "bars", "ret_pct", "unfinished"])


def odds_row(name: str, r: pd.DataFrame) -> dict:
    r = r[~r.unfinished] if len(r) else r
    n = len(r)
    if n == 0:
        return dict(group=name, cases=0, target_pct=np.nan, stop_pct=np.nan, time_pct=np.nan,
                    median_days=np.nan, avg_ret=np.nan)
    hit = r[r.outcome == "target"]
    return dict(group=name, cases=n, target_pct=(r.outcome == "target").mean() * 100,
                stop_pct=(r.outcome == "stop").mean() * 100, time_pct=(r.outcome == "time").mean() * 100,
                median_days=float(hit.bars.median()) if len(hit) else np.nan, avg_ret=float(r.ret_pct.mean()))


@dataclass
class Plan:
    style: str                      # "quick" or "long"
    shares: float
    invested: float
    buy: float
    sell: float
    stop: float
    target_pct: float
    stop_pct: float
    profit: float                   # net, after costs, if the target is hit
    loss: float                     # net, after costs, if the stop is hit (negative)
    costs: float
    rr: float
    breakeven_wr: float             # win rate needed just to break even at this reward:risk
    hold: int
    atr_pct: float
    odds: pd.DataFrame = field(default_factory=pd.DataFrame)
    expected: float = float("nan")  # average PKR result per trade, on the signal days (history)
    verdict: str = ""
    tone: str = "wait"
    reasons: list[tuple[str, str]] = field(default_factory=list)   # (pass|warn|fail, text)
    realism: str = ""


def build(d: pd.DataFrame, capital: float, buy: float, sell: float, stop: float, hold: int,
          cost_pct: float, style: str = "quick", lot: int = 1, fractional: bool = False,
          similar_dates: list | None = None, readiness: str = "") -> Plan:
    shares = shares_for(capital, buy, lot, fractional, cost_pct)
    profit, costs = net_result(shares, buy, sell, cost_pct)
    loss, _ = net_result(shares, buy, stop, cost_pct)
    tp_pct, sl_pct = (sell / buy - 1) * 100, (1 - stop / buy) * 100
    rr = profit / abs(loss) if loss < 0 else float("inf")
    be = abs(loss) / (profit + abs(loss)) * 100 if profit > 0 and loss < 0 else float("nan")
    r = d.iloc[-1]
    atr_pct = float(r.atr / r.close * 100) if r.atr > 0 else float("nan")
    p = Plan(style, shares, shares * buy, buy, sell, stop, tp_pct, sl_pct, profit, loss, costs, rr, be,
             hold, atr_pct)

    n = len(d)
    all_idx = np.arange(max(30, 0), n - 1)
    rows = [odds_row("Any day", replay(d, all_idx, tp_pct, sl_pct, hold, cost_pct))]
    if style == "quick":
        sig = np.flatnonzero((d.score >= engine.BUY).fillna(False).to_numpy())
        rows.append(odds_row("Days with a Buy signal", replay(d, sig, tp_pct, sl_pct, hold, cost_pct)))
        strong = np.flatnonzero((d.score >= engine.BUY_STRONG).fillna(False).to_numpy())
        rows.append(odds_row("Days with a Strong buy", replay(d, strong, tp_pct, sl_pct, hold, cost_pct)))
    else:
        lt = (d.close > d.sma200) & (d.wk_trend > 0)
        rows.append(odds_row("Long-term uptrend days", replay(d, np.flatnonzero(lt.fillna(False).to_numpy()),
                                                              tp_pct, sl_pct, hold, cost_pct)))
    if similar_dates:
        pos = np.flatnonzero(d.date.dt.strftime("%Y-%m-%d").isin(similar_dates).to_numpy())
        rows.append(odds_row("Days most like today", replay(d, pos, tp_pct, sl_pct, hold, cost_pct)))
    p.odds = pd.DataFrame(rows)

    # how realistic is the target for the time allowed?
    if np.isfinite(atr_pct) and atr_pct > 0:
        need = tp_pct / atr_pct
        if style == "quick":
            p.realism = ("Small move: about {:.1f} of a typical day's swing. Often reached in a few days."
                         if need <= 1.5 else
                         "About {:.1f} typical daily swings: reachable, but usually takes several days."
                         if need <= 3 else
                         "About {:.1f} typical daily swings: that's a swing trade, not a quick one. "
                         "Expect weeks, or lower the target.").format(need)
        else:
            p.realism = f"The target is {tp_pct:+.1f}%, about {need:.0f} typical daily swings away."

    # verdict
    reasons: list[tuple[str, str]] = []
    sc = float(r.score)
    key = "Days with a Buy signal" if style == "quick" else "Long-term uptrend days"
    krow = p.odds[p.odds.group == key].iloc[0] if (p.odds.group == key).any() else None
    if style == "quick":
        reasons.append(("pass" if sc >= engine.BUY else "fail",
                        f"Today's signal score is {sc:+.1f} ({'a Buy' if sc >= engine.BUY else 'not a Buy yet'})."))
    else:
        above = bool(r.close > r.sma200) if pd.notna(r.sma200) else None
        reasons.append(("pass" if above else "fail" if above is False else "warn",
                        "Price is above its 200-day average." if above else
                        "Price is below its 200-day average: the long-term trend is down." if above is False
                        else "Not enough history for a 200-day average."))
        wk = r.wk_trend
        reasons.append(("pass" if wk > 0 else "fail" if wk < 0 else "warn",
                        "Weekly trend is up." if wk > 0 else "Weekly trend is down." if wk < 0 else "Weekly trend is flat."))
    if krow is not None and krow.cases >= 10:
        st = "pass" if krow.target_pct >= be + 5 else "warn" if krow.target_pct >= be else "fail"
        reasons.append((st, f"In the past, on {key.lower()}, this exact target came before the stop "
                            f"{krow.target_pct:.0f}% of the time ({int(krow.cases)} cases); you need "
                            f"{be:.0f}% to break even at this target and stop."))
        p.expected = float(krow.avg_ret) / 100 * p.invested
        reasons.append(("pass" if p.expected > 0 else "fail",
                        f"Average result per trade in those cases: {krow.avg_ret:+.2f}% "
                        f"(about {p.expected:+,.0f} on this amount)."))
    else:
        reasons.append(("warn", f"Fewer than 10 past {key.lower()} to test this target on. Treat it as a guess."))
    if np.isfinite(rr):
        reasons.append(("pass" if rr >= 1 else "warn" if rr >= 0.6 else "fail",
                        f"You risk {abs(loss):,.0f} to make {profit:,.0f} (reward:risk {rr:.2f})."))
    if style == "quick" and np.isfinite(atr_pct) and sl_pct < 0.6 * atr_pct:
        reasons.append(("warn", f"The stop is only {sl_pct:.1f}% away, less than a typical day's swing "
                                f"({atr_pct:.1f}%): normal noise may hit it."))
    if readiness:
        reasons.append(("fail" if readiness.startswith(("Skip", "Not a buy")) else "pass",
                        f"Trade check says: {readiness}."))
    fails = sum(1 for s, _ in reasons if s == "fail")
    warns = sum(1 for s, _ in reasons if s == "warn")
    if profit <= 0:
        p.verdict, p.tone = "The target doesn't cover the costs", "sell"
    elif fails == 0 and warns <= 1:
        p.verdict, p.tone = "Good plan: history and today's signal support it", "buy"
    elif fails <= 1:
        p.verdict, p.tone = "Possible, but the odds are thin", "wait"
    else:
        p.verdict, p.tone = "Skip for now", "sell"
    p.reasons = reasons
    return p
