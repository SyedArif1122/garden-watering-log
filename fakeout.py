"""Breakout check (v4.6): is a breakout REAL, FAILED (a fake-out), or being RE-TESTED?

What real data says (572 breakout trades, 10 biggest Binance coins, 2018-2026, fees, slippage and hourly
order included; backtest.py / BACKTEST.md):

* A daily CLOSE back below the breakout level within 3 days is the clearest fake-breakout sign: only 16% of those
  trades still ended in profit (average -0.32R). Breakouts that held: 55% winners, +1.03R on average.
* The textbook "quality" checks did NOT separate good from bad breakouts: a strong close, a big margin above the
  level, or very high volume. Big, stretched breakout candles (more than 3 ATR above the 21-day average) earned
  less on average (0.44R vs 1.03R in the training years) but still earned something.
* Rules built on these (quality filter, wait-for-confirmation entry, sell on a failed close, don't chase, partial
  profit) did NOT improve the account overall on that data: each cut some losers and as many winners.
  So the default plan keeps the stop. The warning is information: you may exit early to keep the loss small,
  knowing that about 1 in 6 such trades would have recovered.
* PSX was not in that data. Low-priced, low-float PSX stocks (like many "penny" names) are easier to push
  through a level and drop back, so fake-outs may be more common there: test with
  `python backtest.py --market psx --fail-exit 3` (and the other switches) on your computer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import pro

FAIL_DAYS = 3
STATS = dict(fell_back_win=16, fell_back_r=-0.32, held_win=55, held_r=1.03, n=572)
PENNY_PSX = 20.0                 # PSX price under Rs 20: penny-stock behaviour (thin, easy to move)


def latest_breakout(raw: pd.DataFrame, lookback: int = 15) -> dict | None:
    """The most recent breakout (20-day or 50-day high) in the last `lookback` candles, with its level."""
    d = pro.compute(raw)
    if len(d) < 60:
        return None
    best = None
    for key in pro.BO_KEYS:
        lvl = pro.breakout_level(d, key)
        cond = pro._conditions(d)[key].to_numpy(bool)
        # also count a plain close above the level (without the setup's extra filters): that's what people see
        plain = d.close.to_numpy(float) > lvl
        hits = np.nonzero((cond | plain)[-lookback:])[0]
        if len(hits):
            idx = [len(d) - lookback + int(x) for x in hits]
            i = idx[-1]
            closes = d.close.to_numpy(float)
            # the ORIGINAL breakout: the earliest breakout day whose level every close since has stayed above
            # (a re-test followed by a new high is the same breakout, not a new one)
            for b in reversed(idx[:-1]):
                if np.all(closes[b:i + 1] > lvl[b]):
                    i = b
            cand = dict(key=key, i=i, level=float(lvl[i]), setup=bool(cond[i]))
            if best is None or cand["i"] > best["i"] or (cand["i"] == best["i"] and key == "breakout"):
                best = cand
    if best is None:
        return None
    best["d"] = d
    return best


def check(raw: pd.DataFrame, market: str = "psx", screener_row: dict | None = None) -> dict:
    """Plain-language breakout analysis for the latest candles.

    status: NO BREAKOUT / HOLDING / FAILED (closed back below the level within 3 days) / RETEST HELD (dipped to
    the level and closed above it) / LOST (fell back later)."""
    b = latest_breakout(raw)
    if b is None:
        return dict(status="NO BREAKOUT", notes=["No close above the 20-day or 50-day high in the last 15 days."],
                    facts=[])
    d, i, lvl = b["d"], b["i"], b["level"]
    r = d.iloc[i]
    atr = float(r.atr) if np.isfinite(r.atr) and r.atr > 0 else np.nan
    after = d.iloc[i + 1:]
    closes = after.close.to_numpy(float)
    lows = after.low.to_numpy(float)
    rng = float(r.high - r.low)
    clv = (float(r.close) - float(r.low)) / rng if rng > 0 else np.nan
    margin = (float(r.close) - lvl) / atr if atr == atr else np.nan
    ext = (float(r.close) - float(r.ema21)) / atr if atr == atr else np.nan
    below = np.nonzero(closes < lvl)[0]
    if len(below) and below[0] < FAIL_DAYS:
        status = "FAILED"
    elif len(below):
        status = "LOST"
    elif len(lows) and (lows <= lvl * 1.005).any():
        status = "RETEST HELD"
    else:
        status = "HOLDING"
    last = float(d.close.iloc[-1])
    facts = [
        ("Broke", f"{'50-day' if b['key'] == 'trend50' else '20-day'} high {lvl:.6g} on "
                  f"{pd.Timestamp(r.date).date()} ({len(after)} candle{'s' if len(after) != 1 else ''} ago)"),
        ("Breakout close", f"{float(r.close):.6g}: {margin:+.2f} ATR above the level, closed at "
                           f"{clv * 100:.0f}% of the day's range" if margin == margin else f"{float(r.close):.6g}"),
        ("Volume that day", f"{float(r.rvol):.1f}× normal" if np.isfinite(r.rvol) else "unknown"),
        ("Stretch", f"{ext:.1f} ATR above the 21-day average" + (" (stretched)" if ext > 3 else "")
         if ext == ext else "unknown"),
        ("Now", f"{last:.6g} ({(last / lvl - 1) * 100:+.1f}% vs the level)"),
    ]
    notes = {
        "FAILED": [f"FAKE-BREAKOUT WARNING: it closed back below {lvl:.6g} within {FAIL_DAYS} days. On real data "
                   f"only {STATS['fell_back_win']}% of such trades ended in profit (average {STATS['fell_back_r']:+.2f}R"
                   f") vs {STATS['held_win']}% when the level held. Don't buy it now. If you hold it: the tested plan "
                   "keeps the stop (about 1 in 6 recover), or exit now to keep the loss small."],
        "LOST": [f"It held for a few days, then closed back below {lvl:.6g}: the breakout has lost its support."],
        "RETEST HELD": [f"Price came back to the level {lvl:.6g} and closed above it: old resistance acting as support "
                        "(a classic sign the breakout is real)."],
        "HOLDING": [f"Every close since the breakout stayed above {lvl:.6g}. Watch for a close back below it in the "
                    f"first {FAIL_DAYS} days: that is the fake-out sign."],
    }[status]
    if margin == margin and margin < 0.1:
        notes.append("It only poked through the level (under 0.1 ATR): wait for a clear close above.")
    if clv == clv and clv < 0.4:
        notes.append("The breakout day closed in the bottom of its range (long upper wick): sellers pushed back.")
    if market == "psx":
        if last < PENNY_PSX:
            notes.append(f"Price under Rs {PENNY_PSX:g}: penny-stock moves are easy to push through a level and drop "
                         "back. Smaller size; PSX fake-outs weren't in the tested data.")
        ff = (screener_row or {}).get("free_float", np.nan)
        if isinstance(ff, (int, float)) and np.isfinite(ff) and ff < 20:
            notes.append(f"Free float only {ff:.0f}%: few shares trade, breakouts are easier to fake.")
    return dict(status=status, level=lvl, key=b["key"], date=str(pd.Timestamp(r.date).date()), facts=facts,
                notes=notes, margin=margin, clv=clv, ext=ext, rvol=float(r.rvol) if np.isfinite(r.rvol) else np.nan)


def trade_warning(daily: pd.DataFrame, opened, entry: float, lookback: int = 20) -> str:
    """For an open trade: warn if the breakout it bought (the one whose level is nearest the entry, in the last
    `lookback` candles) closed back below its level within FAIL_DAYS candles and is still below it."""
    try:
        d = pro.compute(daily)
    except Exception:
        return ""
    if len(d) < 60 or not entry > 0:
        return ""
    c = d.close.to_numpy(float)
    n = len(d)
    for key in pro.BO_KEYS:
        lvl = pro.breakout_level(d, key)
        for b in range(n - 1, max(0, n - lookback) - 1, -1):
            if not (c[b] > lvl[b] and (b == 0 or c[b - 1] <= lvl[b - 1])):
                continue                                   # not the first close above a level
            if not (0.85 * entry <= lvl[b] <= 1.02 * entry):
                continue                                   # a different breakout than the one this trade bought
            nxt = c[b + 1:b + 1 + FAIL_DAYS]
            if len(nxt) and (nxt < lvl[b]).any() and c[-1] < lvl[b]:
                return (f"Fake-breakout warning: a close back below the breakout level {lvl[b]:.6g}, and it's still "
                        f"below. Only {STATS['fell_back_win']}% of those ended in profit on real data. Keep the stop, "
                        "or sell now to keep the loss small.")
    return ""
