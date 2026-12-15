"""Short-term trades for Mizan: one-day trades and short swings (2-10 days).

Plain pandas/numpy, no network, so it can be tested offline. Works on the
frame returned by engine.analyse().

The key question this module answers honestly:
    "If I buy tomorrow and set a small target, how often did that target
     get hit before the stop, on THIS symbol, on days like today?"

How the odds are counted (daily candles)
----------------------------------------
For every past day that looked like today, the trade is replayed on the
following candle(s) with the same entry rule and the same target and stop
distances, measured in ATRs so they adapt to volatility:
  * target only touched        -> win at the target
  * stop only touched          -> loss at the stop
  * BOTH touched on one candle -> counted as a LOSS. A daily candle doesn't
                                  say which came first, so we assume the worst.
  * neither touched            -> sold at that day's close (time exit)
Costs are paid on both sides. Nothing after the signal day is used to decide
whether to take the trade, so there is no look-ahead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import guards

TP_LEVELS = (0.25, 0.4, 0.5, 0.75, 1.0, 1.5)    # targets to test, in ATRs
SWING_TP_LEVELS = (0.5, 1.0, 1.5, 2.0, 3.0)
MIN_SAMPLE = 30                                  # fewer cases than this = don't trust it
BUYSTOP_BUFFER = 0.05                            # buy-stop sits this many ATRs above the high

SETUPS = {
    "Breakout continuation": ("buy", "open",
        "Closed above its 20-bar high near the top of the day's range on good volume. "
        "Breakouts often follow through the next session."),
    "Pullback bounce": ("buy", "open",
        "A sharp 2-day dip (RSI-2 under 10) inside a long-term uptrend. Short, sharp dips in "
        "uptrends often bounce within 1-3 sessions."),
    "Squeeze (range tightening)": ("buy", "stop",
        "Today's range was the narrowest of the last 7 bars or sat inside yesterday's. A bigger "
        "move usually follows, so only buy if price breaks above today's high."),
    "Momentum": ("buy", "open",
        "Closed strong (top of its range) above rising short averages with improving MACD."),
    "Weak (avoid buying)": ("avoid", "open",
        "Below the long-term trend and the 9-bar EMA. Long-only trades fight the tide here."),
    "No clear edge": ("wait", "open",
        "Nothing stands out. Most days are like this; skipping them is part of the edge."),
}
ENTRY_TEXT = {
    "open": "Buy at the next session's open",
    "stop": "Buy only if price trades above today's high (buy-stop)",
}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


# ----------------------------------------------------------------------------
# Features and setups
# ----------------------------------------------------------------------------
def add_short_term(d: pd.DataFrame) -> pd.DataFrame:
    """Add short-term features, the day-trade bias (-5..+5) and the setup name."""
    d = d.copy()
    for col in ("open", "high", "low", "close", "volume", "rel_vol", "macd_hist", "trend_ref",
                "ema20", "res20", "atr"):
        if col in d:
            d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    c, h, l = d["close"], d["high"], d["low"]
    d["ema9"] = c.ewm(span=9, adjust=False, min_periods=5).mean()
    delta = c.diff()
    g, lo = _wilder(delta.clip(lower=0), 2), _wilder(-delta.clip(upper=0), 2)
    d["rsi2"] = (100 - 100 / (1 + g / lo.replace(0, np.nan))).where(lo != 0, 100).where(g.notna())
    rng = h - l
    d["day_range_pct"] = rng / c * 100
    d["close_pos"] = ((c - l) / rng.replace(0, np.nan)).fillna(0.5)
    d["nr7"] = rng <= rng.rolling(7, min_periods=7).min()
    inside = d["cdl_inside_bar"] if "cdl_inside_bar" in d else (h <= h.shift(1)) & (l >= l.shift(1))
    d["squeeze"] = (d["nr7"] | inside).fillna(False).astype(bool)
    d["hi55"] = h.rolling(55, min_periods=20).max().shift(1)

    up = c > c.shift(1)
    heavy = d["rel_vol"] >= 1.5
    hist_up = d["macd_hist"] > d["macd_hist"].shift(1)
    trend_up = c > d["trend_ref"]
    bias = (np.where((c > d.ema9) & (d.ema9 > d.ema20), 1, np.where((c < d.ema9) & (d.ema9 < d.ema20), -1, 0))
            + np.where(d.close_pos >= 0.7, 1, np.where(d.close_pos <= 0.3, -1, 0))
            + np.where(heavy & up, 1, np.where(heavy & ~up, -1, 0))
            + np.where(hist_up, 1, np.where(d["macd_hist"].notna(), -1, 0))
            + np.where(trend_up, 1, -1))
    d["day_bias"] = pd.Series(bias, index=d.index).astype(float)

    brk = (c > d["res20"]) & (d.close_pos >= 0.6) & (d["rel_vol"] >= 1.2)
    pull = (d["rsi2"] < 10) & trend_up
    sq = d["squeeze"] & (c > d["ema20"]) & trend_up
    mom = (c > d.ema9) & (d.ema9 > d.ema20) & (d.close_pos >= 0.7) & hist_up
    weak = ~trend_up & (c < d.ema9)
    setup = np.select([brk.fillna(False), pull.fillna(False), sq.fillna(False), mom.fillna(False),
                       weak.fillna(False)], list(SETUPS)[:5], default="No clear edge")
    d["day_setup"] = setup
    d.loc[d["atr"].isna() | (d.index < 20), "day_setup"] = "No clear edge"
    return d


def bias_word(b: float) -> tuple[str, str]:
    if _nan(b):
        return "No read yet", "wait"
    if b >= 3:
        return "Bullish next-day bias", "buy"
    if b <= -3:
        return "Bearish next-day bias", "sell"
    return "Neutral next-day bias", "wait"


def pivots(d: pd.DataFrame) -> dict[str, float]:
    """Classic floor pivots and Camarilla levels from the latest completed candle."""
    r = d.iloc[-1]
    H, L, C = float(r.high), float(r.low), float(r.close)
    P = (H + L + C) / 3
    rng = H - L
    return {"R2": P + rng, "R1": 2 * P - L, "Pivot": P, "S1": 2 * P - H, "S2": P - rng,
            "Camarilla H3": C + rng * 1.1 / 4, "Camarilla L3": C - rng * 1.1 / 4}


# ----------------------------------------------------------------------------
# Replay engine
# ----------------------------------------------------------------------------
def simulate(d: pd.DataFrame, idx, tp_atr: float, sl_atr: float, hold: int = 1,
             entry: str = "open", cost: float = 0.002) -> pd.DataFrame:
    """Replay one trade after each signal bar in `idx`.

    entry 'open' buys at the next bar's open; 'stop' buys only if the next bar
    trades above the signal bar's high (+ a small buffer). Target and stop are
    tp_atr / sl_atr ATRs (ATR of the signal bar) from the fill price.
    """
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    n = len(d)
    rows = []
    for i in idx:
        if i + hold > n - 1:
            continue
        a = atr[i]
        if not (a > 0):
            continue
        j = i + 1
        if entry == "stop":
            trig = h[i] + BUYSTOP_BUFFER * a
            if h[j] < trig:
                rows.append(dict(i=i, filled=False))
                continue
            e = max(o[j], trig)
        else:
            e = o[j]
        tp, sl = e + tp_atr * a, e - sl_atr * a
        out, px_out, bars = "time", c[i + hold], hold
        for k in range(j, i + hold + 1):
            if k > j and o[k] <= sl:
                out, px_out = "stop", o[k]
            elif k > j and o[k] >= tp:
                out, px_out = "target", o[k]
            else:
                hit_tp, hit_sl = h[k] >= tp, l[k] <= sl
                if hit_tp and hit_sl:
                    out, px_out = "both", sl
                elif hit_sl:
                    out, px_out = "stop", sl
                elif hit_tp:
                    out, px_out = "target", tp
            if out != "time":
                bars = k - i
                break
        touched = h[j:i + hold + 1].max() >= tp
        ret = (px_out / e) * (1 - cost) ** 2 - 1
        best = (tp / e) * (1 - cost) ** 2 - 1 if out == "both" else ret
        rows.append(dict(i=i, filled=True, entry=e, outcome=out, ret=ret * 100, ret_best=best * 100,
                         touched=bool(touched), bars=bars))
    return pd.DataFrame(rows, columns=["i", "filled", "entry", "outcome", "ret", "ret_best", "touched", "bars"])


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 100.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, (mid - half) * 100), min(100.0, (mid + half) * 100)


def summarise(sim: pd.DataFrame) -> dict:
    """Odds and average result from a replay."""
    tried = len(sim)
    f = sim[sim["filled"].astype(bool)] if tried else sim
    n = len(f)
    if n == 0:
        return dict(tried=tried, n=0, fill=0.0, p_target=np.nan, lo=np.nan, hi=np.nan, p_stop=np.nan,
                    p_both=np.nan, p_time=np.nan, p_touch=np.nan, avg=np.nan, avg_best=np.nan,
                    time_avg=np.nan, win_rate=np.nan, avg_bars=np.nan)
    k = int((f.outcome == "target").sum())
    lo, hi = _wilson(k, n)
    t = f[f.outcome == "time"]
    tgt = f[f.outcome == "target"]
    return dict(
        tried=tried, n=n, fill=n / tried * 100,
        p_target=k / n * 100, lo=lo, hi=hi,
        p_stop=(f.outcome == "stop").mean() * 100, p_both=(f.outcome == "both").mean() * 100,
        p_time=(f.outcome == "time").mean() * 100, p_touch=f.touched.mean() * 100,
        avg=f.ret.mean(), avg_best=f.ret_best.mean(),
        time_avg=t.ret.mean() if len(t) else np.nan,
        win_rate=(f.ret > 0).mean() * 100,
        avg_bars=tgt.bars.mean() if len(tgt) else np.nan)


def similar_days(d: pd.DataFrame, setup: str | None = None) -> np.ndarray:
    """Indexes of past bars with the same setup (all scored bars if setup is None)."""
    ok = d["atr"].notna() & (d.index >= 20)
    if setup is not None:
        ok &= d["day_setup"] == setup
    return np.flatnonzero(ok.to_numpy())     # simulate() skips bars without enough future


def odds_table(d: pd.DataFrame, idx, levels=TP_LEVELS, sl_atr: float = 0.75, hold: int = 1,
               entry: str = "open", cost: float = 0.002) -> pd.DataFrame:
    """One row per target level: how often it was hit first, and what a trade earned on average."""
    r = d.iloc[-1]
    atr_pct = r.atr / r.close * 100 if r.close else np.nan
    rows = []
    for tp in levels:
        s = summarise(simulate(d, idx, tp, sl_atr, hold, entry, cost))
        rows.append(dict(tp_atr=tp, tp_pct=tp * atr_pct, sl_pct=sl_atr * atr_pct, **s))
    return pd.DataFrame(rows)


def best_level(tbl: pd.DataFrame, min_n: int = MIN_SAMPLE) -> pd.Series | None:
    """The target with the best average result after costs, if any is positive and well sampled."""
    ok = tbl[(tbl.n >= min_n) & (tbl.avg > 0)]
    if ok.empty:
        return None
    return ok.loc[ok.avg.idxmax()]


# ----------------------------------------------------------------------------
# Next-session plan
# ----------------------------------------------------------------------------
@dataclass
class DayPlan:
    setup: str
    tone: str                  # buy / avoid / wait
    why: str
    bias: float
    bias_label: str
    entry_mode: str            # open / stop
    entry_text: str
    entry: float               # estimated fill (close for 'open', trigger for 'stop')
    stop: float
    sl_atr: float
    hold: int
    atr: float
    levels: pd.DataFrame       # odds per target level for days like today
    base_levels: pd.DataFrame  # same, for every day (baseline)
    sample_note: str
    pick: pd.Series | None     # suggested target row (from the matched or baseline sample)
    pick_from: str
    target: float | None
    target2: float | None
    units: float = 0.0
    capital: float = 0.0
    risk_amount: float = 0.0
    profit_at_target: float = 0.0
    notes: list[str] = field(default_factory=list)


def day_plan(d: pd.DataFrame, cost: float = 0.002, sl_atr: float = 0.75, hold: int = 1,
             entry_mode: str | None = None, account: float = 0.0, risk_pct: float = 1.0,
             max_pos_pct: float = 25.0, fractional: bool = False) -> DayPlan:
    """Plan for the next session (hold=1) or a short swing (hold=2..10) from the latest bar."""
    if "day_setup" not in d:
        d = add_short_term(d)
    r = d.iloc[-1]
    setup = str(r.day_setup)
    tone, default_entry, why = SETUPS[setup]
    guard_note = ""
    import engine as _eng
    block = _eng.GUARD_MODE == "block"
    if tone == "buy" and bool(r.get("g_pump", False)):           # v4.7 guards (guards.py, set by engine)
        guard_note = "Pump coin: " + "; ".join(guards.why(r)) + ". See the Quick tab for a small-profit plan."
        if block:
            tone, guard_note = "wait", "Blocked by the pump guard: " + "; ".join(guards.why(r)) + "."
    elif tone == "buy" and bool(r.get("g_market_block", False)):
        guard_note = "BTC is below its trend: use half size."
        if block:
            tone, guard_note = "wait", "Blocked: the crypto market (BTC) is below its trend, no new buys."
    if tone == "buy" and bool(r.get("g_psx_trap", False)) and _eng.PSX_TRAPS != "off":   # v4.14 (psxguard.py)
        import psxguard
        guard_note = "PSX trap warning: " + "; ".join(psxguard.why(r)) + "."
        if _eng.PSX_TRAPS == "block":
            tone, guard_note = "wait", "Blocked (PSX trap): " + "; ".join(psxguard.why(r)) + "."
    mode = entry_mode or default_entry
    atr = float(r.atr) if not _nan(r.atr) else float(r.close) * 0.02
    entry = float(r.high + BUYSTOP_BUFFER * atr) if mode == "stop" else float(r.close)
    stop = entry - sl_atr * atr
    levels_list = TP_LEVELS if hold == 1 else SWING_TP_LEVELS

    same = similar_days(d, setup)
    every = similar_days(d, None)
    levels = odds_table(d, same, levels_list, sl_atr, hold, mode, cost)
    base = odds_table(d, every, levels_list, sl_atr, hold, mode, cost)
    n_same = int(levels.n.max()) if len(levels) else 0
    if n_same >= MIN_SAMPLE:
        pick, pick_from = best_level(levels), f"{n_same} past '{setup}' days on this symbol"
        note = f"Based on {n_same} past days with the same setup on this symbol."
    else:
        pick, pick_from = best_level(base), f"all {int(base.n.max()) if len(base) else 0} past days on this symbol"
        note = (f"Only {n_same} past days had this setup, too few to trust, so the suggestion uses "
                "every past day instead.")
    target = target2 = None
    if pick is not None:
        target = entry + float(pick.tp_atr) * atr
        higher = [x for x in levels_list if x > pick.tp_atr]
        target2 = entry + (higher[0] if higher else pick.tp_atr * 1.5) * atr

    notes = []
    piv = pivots(d)
    if target is not None:
        blockers = [(k, v) for k, v in piv.items() if entry * 1.001 < v < target]
        if blockers:
            k, v = min(blockers, key=lambda kv: kv[1])
            notes.append(f"{k} ({v:,.4g}) sits between entry and target: expect some selling there.")
    if not _nan(r.rsi2) and r.rsi2 > 90:
        notes.append(f"RSI-2 is {r.rsi2:.0f}: very short-term overbought, so next-day gains are often small.")
    if not _nan(r.rel_vol) and r.rel_vol < 0.6:
        notes.append("Volume is thin today; fills on a small target can be poor.")
    if tone == "avoid":
        notes.append("Long-only rules: this is a day to stay out, not to short.")
    if guard_note:
        notes.insert(0, guard_note)

    units = cap = risk_amt = prof = 0.0
    risk = entry - stop
    if account > 0 and risk > 0:
        u = account * risk_pct / 100 / risk
        u = min(u, account * max_pos_pct / 100 / entry)
        units = math.floor(u * 1e6) / 1e6 if fractional else float(int(u))
        cap, risk_amt = units * entry, units * risk
        if target is not None:
            prof = units * ((target / entry) * (1 - cost) ** 2 - 1) * entry
    b_label, _ = bias_word(r.day_bias)
    return DayPlan(setup, tone, why, float(r.day_bias), b_label, mode, ENTRY_TEXT[mode], entry, stop,
                   sl_atr, hold, atr, levels, base, note, pick, pick_from, target, target2,
                   units, cap, risk_amt, prof, notes)


def setup_history(d: pd.DataFrame, sl_atr: float = 0.75, tp_atr: float = 0.5, hold: int = 1,
                  cost: float = 0.002) -> pd.DataFrame:
    """For each setup: how often it appeared and how a fixed small target did after it."""
    if "day_setup" not in d:
        d = add_short_term(d)
    rows = []
    for name, (tone, mode, _) in SETUPS.items():
        idx = similar_days(d, name)
        s = summarise(simulate(d, idx, tp_atr, sl_atr, hold, mode, cost))
        rows.append(dict(setup=name, entry=ENTRY_TEXT[mode], seen=len(idx), trades=s["n"],
                         p_target=s["p_target"], p_stop=s["p_stop"] + (s["p_both"] or 0)
                         if s["n"] else np.nan, avg=s["avg"]))
    every = similar_days(d, None)
    s = summarise(simulate(d, every, tp_atr, sl_atr, hold, "open", cost))
    rows.append(dict(setup="Any day (baseline)", entry=ENTRY_TEXT["open"], seen=len(every), trades=s["n"],
                     p_target=s["p_target"], p_stop=s["p_stop"] + (s["p_both"] or 0) if s["n"] else np.nan,
                     avg=s["avg"]))
    return pd.DataFrame(rows)


def target_odds(d: pd.DataFrame, mask: pd.Series, risk_atr: float, reward_r: float = 1.5,
                hold: int = 20, cost: float = 0.002) -> dict:
    """Odds that a swing target (reward_r × the stop distance) is hit before the stop within
    `hold` bars, replayed after every past bar where `mask` is true."""
    idx = np.flatnonzero(mask.fillna(False).to_numpy())
    idx = idx[idx < len(d) - 1]
    risk_atr = max(0.3, float(risk_atr)) if not _nan(risk_atr) else 2.0
    return summarise(simulate(d, idx, reward_r * risk_atr, risk_atr, hold, "open", cost))


# ----------------------------------------------------------------------------
# Already holding: book a small profit and get out
# ----------------------------------------------------------------------------
@dataclass
class HolderPlan:
    buy: float
    qty: float
    close: float
    pnl_pct: float             # after costs if sold at today's close
    pnl_amount: float
    breakeven: float           # sell price that returns exactly your money after costs
    goal_pct: float
    goal_price: float          # sell price that nets goal_pct after costs
    stop: float
    stop_why: str
    status: str                # goal / profit / loss
    tone: str                  # buy / wait / sell
    headline: str
    steps: list[str]
    levels: pd.DataFrame       # sell levels with odds of being reached before the stop
    hold: int
    sample: int


def _net_price(buy: float, net_pct: float, cost: float) -> float:
    """Sell price that leaves net_pct profit after paying `cost` on both the buy and the sell."""
    return buy * (1 + net_pct / 100) * (1 + cost) / (1 - cost)


def holder_plan(d: pd.DataFrame, buy: float, qty: float = 0.0, goal_pct: float = 1.0, hold: int = 3,
                cost: float = 0.002, fallback_stop: float | None = None,
                exit_warnings: int = 0, signal_tone: str = "wait") -> HolderPlan:
    """What to do with a position you already own when the aim is a small, safe profit."""
    r = d.iloc[-1]
    close = float(r.close)
    atr = float(r.atr) if not _nan(r.atr) and r.atr > 0 else close * 0.02
    be = _net_price(buy, 0.0, cost)
    goal = _net_price(buy, goal_pct, cost)
    pnl_pct = ((close * (1 - cost)) / (buy * (1 + cost)) - 1) * 100
    pnl_amt = qty * (close * (1 - cost) - buy * (1 + cost))

    # Protective stop: lock in breakeven once there's room, otherwise the normal stop.
    if close >= be + 0.75 * atr:
        stop = max(be, close - 1.0 * atr)
        why = ("breakeven or better: the trade can no longer turn into a loss" if stop == be
               else "1 × ATR under today's close, locking in part of your profit")
    else:
        stop = fallback_stop if fallback_stop and fallback_stop < close else close - 1.5 * atr
        why = "the plan's normal stop, under recent support or 2 × ATR"
    stop = min(stop, close - 0.25 * atr)

    # Odds of reaching each sell level from today's price before the stop, within `hold` days
    idx = similar_days(d, None)
    sl_atr = max(0.25, (close - stop) / atr)
    wanted = [("Breakeven (money back)", 0.0), ("+0.5% net", 0.5), ("+1% net", 1.0), ("+2% net", 2.0),
              ("+3% net", 3.0)]
    wanted = [w for w in wanted if abs(w[1] - goal_pct) > 1e-9] + [(f"Your goal (+{goal_pct:g}% net)", goal_pct)]
    wanted.sort(key=lambda w: w[1])
    rows = []
    for name, net in wanted:
        price = _net_price(buy, net, cost)
        dist = (price - close) / atr
        if dist <= 0:
            rows.append(dict(level=name, price=price, from_now=(price / close - 1) * 100,
                             atrs=dist, p_target=100.0, p_touch=100.0, p_stop=0.0, n=np.nan,
                             note="Already reached: you can sell at this price now"))
            continue
        s = summarise(simulate(d, idx, dist, sl_atr, hold, "open", 0.0))
        rows.append(dict(level=name, price=price, from_now=(price / close - 1) * 100, atrs=dist,
                         p_target=s["p_target"], p_touch=s["p_touch"],
                         p_stop=(s["p_stop"] or 0) + (s["p_both"] or 0) if s["n"] else np.nan,
                         n=s["n"], note="" if dist <= 1.5 else "Big ask for a few days"))
    levels = pd.DataFrame(rows).drop_duplicates("level")
    lv = levels.set_index("level")
    gname = f"Your goal (+{goal_pct:g}% net)"

    def odds(name):
        return lv.loc[name, "p_target"] if name in lv.index else np.nan

    sell_now_txt = (f"Sell at the next session's open, or place a limit SELL at {close:,.4g} (today's close)")
    if close >= goal:
        status, tone = "goal", "buy"
        headline = f"Goal reached: you're up {pnl_pct:+.2f}% after costs. Book it."
        steps = [f"{sell_now_txt} to lock in the profit.",
                 f"Want a little more? Sell at least half now and set a stop at {stop:,.4g} on the rest: "
                 f"{why}.",
                 "Don't move the target higher once it's hit: the point was to secure cash."]
    elif close >= be:
        status, tone = "profit", "wait"
        headline = (f"In a small profit ({pnl_pct:+.2f}% after costs), not yet at your +{goal_pct:g}% goal.")
        steps = [f"Place a limit SELL order at {goal:,.4g}. It fills by itself if price gets there. "
                 f"History: reached within {hold} day{'s' if hold > 1 else ''} about {odds(gname):.0f}% "
                 "of the time from a spot like this.",
                 f"Place a stop at {stop:,.4g}: {why}.",
                 f"If neither fills within {hold} day{'s' if hold > 1 else ''}, sell at the close and free "
                 "the cash for a better setup."]
    else:
        status, tone = "loss", "sell"
        headline = (f"Slightly above your buy price, but after costs you'd still be {pnl_pct:+.2f}% if you sold now."
                    if close >= buy else f"Below your buy price ({pnl_pct:+.2f}% after costs).")
        steps = [f"Your 'money back' price is {be:,.4g}. A limit SELL there gets you out with no loss. "
                 f"History: reached within {hold} day{'s' if hold > 1 else ''} about "
                 f"{odds('Breakeven (money back)'):.0f}% of the time.",
                 f"Keep the stop at {stop:,.4g}: {why}. Don't lower it: small losses stay small.",
                 "Don't buy more to 'average down' unless the Signal tab shows a fresh Buy."]
    if exit_warnings >= 2 or signal_tone == "sell":
        tone = "sell"
        headline += " Warning signs are active."
        steps.insert(0, f"{exit_warnings} exit warning{'s are' if exit_warnings != 1 else ' is'} triggered"
                        + (" and the daily signal says Exit" if signal_tone == "sell" else "")
                        + ". Selling at the next open is the safer choice; don't wait for a target.")
    return HolderPlan(buy, qty, close, pnl_pct, pnl_amt, be, goal_pct, goal, stop, why, status, tone,
                      headline, steps, levels, hold, len(idx))
