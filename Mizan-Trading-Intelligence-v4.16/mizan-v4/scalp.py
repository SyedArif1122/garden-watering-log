"""Scalping: very short trades on intraday candles (5-minute, 15-minute or 1-hour), long only.

Plain pandas/numpy, no network, so it is tested offline. data.py downloads the candles.

How a scalp signal is made
--------------------------
1. Indicators on the intraday candles: EMA 9 / 21 / 50, the session VWAP (volume-weighted average
   price, restarted each day), RSI-7, ATR-14 and volume against its 20-candle average.
2. Three long setups are looked for on the LAST COMPLETED candle (never the one still forming):
     Trend pullback   EMAs lined up 9 > 21 > 50 and price above VWAP; the candle dipped to the
                      EMA 21 and closed back above the EMA 9.
     VWAP reclaim     the candle closed back above VWAP on heavier volume while the EMA 50 rises.
     Range breakout   the candle closed above the high of the last 20 candles on 1.5x volume,
                      near the top of its own range.
3. The same setup is then replayed on this symbol's own recent candles (about 1,000) for several
   target sizes: bought at the next candle's open, stop 1 ATR below, fees paid on both sides. If one
   candle touched both target and stop it counts as a LOSS. A trade that reaches neither within the
   time limit is sold at that candle's close.
4. The most reliable target that still pays after fees becomes the TP. If no target pays after
   fees, there is NO signal, however good the chart looks. Fees decide most scalps: a 0.2% round
   trip eats a 0.3% target almost entirely.

PSX has no free multi-day intraday history, so step 3 can't be done for PSX shares. For PSX the
"scalp" is Mizan's small-profit day trade (tested on daily candles in board.py), and this module adds
a LIVE CONFIRMATION from today's ticks: is price above today's VWAP, above the opening range, and
still under the buy limit?
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import board
import daytrade

PKT = timezone(timedelta(hours=5))
INTERVALS = {"5m": 5, "15m": 15, "1h": 60}
DEFAULT_INTERVAL = "15m"
COST = 0.001                 # fee per side as a fraction (Binance spot is 0.1%): CHECK YOUR EXCHANGE
SLIPPAGE = 0.0002            # added to each side: scalps rarely fill at the exact price
TP_ATR = (0.75, 1.0, 1.5, 2.0, 3.0)
SL_ATR = 1.0
HOLD_BARS = {"5m": 12, "15m": 8, "1h": 6}        # time limit: 1 h, 2 h, 6 h
MIN_N = 30                   # past cases of the setup needed to trust the replay
MIN_HIT = 40.0               # target hit first in at least this % of past cases
MIN_AVG = 0.03               # average result per trade after fees, %
FRESH_BARS = 2               # the signal is good for this many candles after it forms
CHASE_ATR = 0.15             # don't buy more than this many ATRs above the signal candle's close
SETUPS = ("Trend pullback", "VWAP reclaim", "Range breakout")
WHY = {
    "Trend pullback": "Short-term trend is up (EMA 9 > 21 > 50, price above VWAP). The candle dipped to the "
                      "EMA 21 and closed back above the EMA 9: buyers defended the dip.",
    "VWAP reclaim": "Price closed back above today's VWAP on heavier volume while the EMA 50 is rising: buyers "
                    "took control of the session again.",
    "Range breakout": "Closed above the high of the last 20 candles on 1.5x normal volume, near the top of the "
                      "candle: a fresh push higher.",
}


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


# ----------------------------------------------------------------------------
# Indicators and setups
# ----------------------------------------------------------------------------
def prepare(bars: pd.DataFrame, tz_hours: float = 0.0) -> pd.DataFrame:
    """Add the intraday indicators and the setup name of every candle.

    bars: date (UTC, naive), open, high, low, close, volume, oldest first, completed candles only.
    tz_hours: the VWAP restarts at midnight in this UTC offset (0 for crypto, 5 for PSX)."""
    d = bars.copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    for c_ in ("open", "high", "low", "close", "volume"):
        d[c_] = pd.to_numeric(d[c_], errors="coerce").astype("float64")
    d = d.dropna(subset=["close"]).reset_index(drop=True)
    c, h, l, v = d.close, d.high, d.low, d.volume.fillna(0)
    d["ema9"] = c.ewm(span=9, adjust=False, min_periods=9).mean()
    d["ema21"] = c.ewm(span=21, adjust=False, min_periods=21).mean()
    d["ema50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    delta = c.diff()
    g, lo = _wilder(delta.clip(lower=0), 7), _wilder(-delta.clip(upper=0), 7)
    d["rsi"] = (100 - 100 / (1 + g / lo.replace(0, np.nan))).where(lo != 0, 100).where(g.notna())
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = _wilder(tr, 14)
    d["rel_vol"] = v / v.rolling(20, min_periods=5).mean().shift(1).replace(0, np.nan)
    day = (d.date + pd.Timedelta(hours=tz_hours)).dt.normalize()
    tp = (h + l + c) / 3
    w = v.where(v > 0, 1e-12)                                  # candles without volume still count a little
    d["vwap"] = (tp * w).groupby(day).cumsum() / w.groupby(day).cumsum()
    d["hi20"] = h.rolling(20, min_periods=20).max().shift(1)
    rng = (h - l).replace(0, np.nan)
    d["close_pos"] = ((c - l) / rng).fillna(0.5)

    up = (d.ema9 > d.ema21) & (d.ema21 > d.ema50)
    pull = up & (c > d.vwap) & (l <= d.ema21 * 1.001) & (c > d.ema9) & (c > d.open) & d.rsi.between(40, 70)
    rec = (c > d.vwap) & (pc <= d.vwap.shift(1)) & (d.rel_vol >= 1.3) & (d.ema50 > d.ema50.shift(5)) & (c > d.open)
    brk = (c > d.hi20) & (d.rel_vol >= 1.5) & (d.close_pos >= 0.7) & (c > d.ema50)
    d["setup"] = np.select([brk.fillna(False), pull.fillna(False), rec.fillna(False)],
                           [SETUPS[2], SETUPS[0], SETUPS[1]], default="")
    d.loc[d.atr.isna() | d.ema50.isna(), "setup"] = ""
    return d


def odds(d: pd.DataFrame, setup: str, hold: int, cost: float = COST + SLIPPAGE) -> pd.DataFrame:
    """One row per target size: how the setup did on this symbol's own past candles, after fees."""
    idx = np.flatnonzero((d.setup == setup).to_numpy())
    rows = []
    for tp in TP_ATR:
        s = daytrade.summarise(daytrade.simulate(d, idx, tp, SL_ATR, hold, "open", cost))
        rows.append(dict(tp_atr=tp, **s))
    return pd.DataFrame(rows)


def all_setups(d: pd.DataFrame, interval: str = DEFAULT_INTERVAL, cost: float = COST + SLIPPAGE) -> pd.DataFrame:
    """Every setup's record on this symbol (for the 'does scalping this coin pay?' table)."""
    hold = HOLD_BARS.get(interval, 8)
    out = []
    for name in SETUPS:
        t = odds(d, name, hold, cost)
        pk = board.reliable_pick(t, MIN_N)
        seen = int((d.setup == name).sum())
        if pk is None:
            best = t.loc[t.avg.idxmax()] if t.avg.notna().any() else None
            out.append(dict(setup=name, seen=seen, tp_atr=np.nan, p=np.nan if best is None else best.p_target,
                            p_stop=np.nan, avg=np.nan if best is None else best.avg, n=int(t.n.max() or 0),
                            pays=False))
        else:
            out.append(dict(setup=name, seen=seen, tp_atr=float(pk.tp_atr), p=float(pk.p_target),
                            p_stop=float((pk.p_stop or 0) + (pk.p_both or 0)), avg=float(pk.avg), n=int(pk.n),
                            pays=bool(pk.avg >= MIN_AVG and pk.p_target >= MIN_HIT)))
    return pd.DataFrame(out)


def active_hours(d: pd.DataFrame, top: int = 4) -> list[tuple[int, float]]:
    """The hours (Pakistan time) when this symbol moves most: (hour, average candle range %)."""
    if d.empty:
        return []
    hr = (pd.to_datetime(d.date) + pd.Timedelta(hours=5)).dt.hour
    rng = ((d.high - d.low) / d.close * 100).groupby(hr).mean().dropna()
    return [(int(h_), float(v_)) for h_, v_ in rng.sort_values(ascending=False).head(top).items()]


# ----------------------------------------------------------------------------
# The signal for one symbol
# ----------------------------------------------------------------------------
def signal(bars: pd.DataFrame, symbol: str, interval: str = DEFAULT_INTERVAL, amount: float = 1000.0,
           risk_pct: float = 0.5, cost: float = COST, fractional: bool = True, now: datetime | None = None) -> dict:
    """The scalp signal on the latest completed candle, or the reason there isn't one.

    Always returns a dict with `symbol`, `status` ('signal' / 'no setup' / 'no edge' / 'stale' /
    'too little data') and `why`. A 'signal' also has entry, buy_max, tp, sl, their %, the tested
    odds, the size, the money at TP / SL and how long it stays valid."""
    out = dict(symbol=symbol, interval=interval, status="too little data", why="Fewer than 120 candles.",
               setup="", price=np.nan)
    if bars is None or len(bars) < 120:
        return out
    d = prepare(bars)
    mins = INTERVALS.get(interval, 15)
    hold = HOLD_BARS.get(interval, 8)
    full = cost + SLIPPAGE
    last = d.iloc[-1]
    out.update(price=float(last.close), time=str(last.date), atr_pct=float(last.atr / last.close * 100)
               if last.atr == last.atr else np.nan, rsi=float(last.rsi) if last.rsi == last.rsi else np.nan,
               above_vwap=bool(last.close > last.vwap), trend_up=bool(last.ema9 > last.ema21 > last.ema50))
    # the newest candle (within FRESH_BARS) that fired a setup
    recent = d.tail(FRESH_BARS)
    fired = recent[recent.setup != ""]
    if fired.empty:
        out.update(status="no setup", why="No scalp setup on the last candles. Waiting is the trade.")
        return out
    sig = fired.iloc[-1]
    age = len(d) - 1 - int(fired.index[-1])
    out["setup"] = str(sig.setup)
    t = odds(d.iloc[:int(fired.index[-1]) + 1], sig.setup, hold, full)      # only candles up to the signal
    pk = board.reliable_pick(t, MIN_N)
    if pk is None or pk.avg < MIN_AVG or pk.p_target < MIN_HIT:
        n = int(t.n.max() or 0)
        best = t.loc[t.avg.idxmax()] if t.avg.notna().any() else None
        why = (f"{sig.setup} formed, but it only appeared {n} times here: too few to trust." if n < MIN_N else
               f"{sig.setup} formed, but on this symbol it didn't pay after fees "
               f"(best average {best.avg:+.2f}% a trade, target first {best.p_target:.0f}%). Skip it.")
        out.update(status="no edge", why=why, n=n)
        return out
    atr = float(sig.atr)
    entry = float(sig.close)
    buy_max = entry + CHASE_ATR * atr
    if float(last.close) > buy_max:
        out.update(status="stale", why=f"{sig.setup} formed, but price has already run past the buy limit "
                                       f"({buy_max:.6g}). Don't chase it.")
        return out
    tp, sl = entry + float(pk.tp_atr) * atr, entry - SL_ATR * atr
    risk_unit = buy_max * (1 + full) - sl * (1 - full)
    qty = min(amount / (buy_max * (1 + full)), amount * risk_pct / 100 / risk_unit) if risk_unit > 0 else 0.0
    qty = math.floor(qty * 1e6) / 1e6 if fractional else float(int(qty))
    t_sig = pd.Timestamp(sig.date) + pd.Timedelta(minutes=mins)             # when the signal candle closed
    valid_until = t_sig + pd.Timedelta(minutes=mins * FRESH_BARS)
    exit_by = t_sig + pd.Timedelta(minutes=mins * hold)
    to_pkt = lambda x: (x + pd.Timedelta(hours=5)).strftime("%H:%M")
    out.update(status="signal", why=WHY[sig.setup], entry=entry, buy_max=float(buy_max), tp=float(tp), sl=float(sl),
               tp_pct=(tp / entry - 1) * 100, sl_pct=(sl / entry - 1) * 100, rr=float(pk.tp_atr) / SL_ATR,
               p=float(pk.p_target), p_stop=float((pk.p_stop or 0) + (pk.p_both or 0)), avg=float(pk.avg),
               n=int(pk.n), qty=qty, invest=qty * buy_max,
               profit=board.pnl(qty, buy_max, tp, full), loss=board.pnl(qty, buy_max, sl, full),
               age_bars=age, valid_until=to_pkt(valid_until), exit_by=to_pkt(exit_by), hold_minutes=mins * hold,
               fee_pct=full * 2 * 100)
    return out


def scan(fetch, symbols: list[str], interval: str = DEFAULT_INTERVAL, amount: float = 1000.0, risk_pct: float = 0.5,
         cost: float = COST, progress=None, workers: int = 6) -> pd.DataFrame:
    """One row per symbol (see signal()). fetch(symbol, interval) -> intraday candles."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows = []

    def one(sym):
        try:
            return signal(fetch(sym, interval), sym, interval, amount, risk_pct, cost)
        except Exception as e:
            return dict(symbol=sym, interval=interval, status="error", why=f"{type(e).__name__}: {str(e)[:80]}",
                        setup="", price=np.nan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, s): s for s in symbols}
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if progress:
                progress(i, len(symbols), futs[f])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c_ in ("p", "avg"):
        if c_ not in df:
            df[c_] = np.nan
    order = {"signal": 0, "stale": 1, "no edge": 2, "no setup": 3, "too little data": 4, "error": 5}
    df["_o"] = df.status.map(order).fillna(9)
    return df.sort_values(["_o", "p", "avg"], ascending=[True, False, False]).drop(columns="_o").reset_index(drop=True)


def text(df: pd.DataFrame, interval: str, unit: str = "USD", k: int = 5) -> list[str]:
    """Message lines for the live scalp signals."""
    px = lambda x: f"{x:,.6g}"
    live = df[df.status == "signal"] if len(df) else df
    head = f"SCALP SIGNALS ({interval} candles, {datetime.now(PKT):%H:%M} PKT): {len(live)} of {len(df)} checked"
    bad = int((df.status == "error").sum()) if len(df) else 0
    failed = [f"{bad} of {len(df)} couldn't be loaded (price source unreachable): this is not a 'no signal' result "
              "for them. Try again in a minute."] if bad else []
    if live.empty:
        if bad and bad == len(df):
            return [head] + failed
        return [head, "None right now. Most candles have no setup, and most setups don't pay after fees. "
                      "Waiting costs nothing."] + failed
    out = [head] + failed
    for i, r in enumerate(live.head(k).itertuples(), 1):
        out.append(f"{i}) {r.symbol}: BUY ({r.setup.lower()})")
        out.append(f"   Entry: limit buy near {px(r.entry)}, not above {px(r.buy_max)}; valid until {r.valid_until} PKT")
        out.append(f"   TP {px(r.tp)} ({r.tp_pct:+.2f}%) | SL {px(r.sl)} ({r.sl_pct:+.2f}%) | reward:risk {r.rr:.1f}")
        out.append(f"   Tested: target first {r.p:.0f}%, stopped {r.p_stop:.0f}% of {int(r.n)} past cases; "
                   f"average {r.avg:+.2f}% a trade after {r.fee_pct:.2f}% fees")
        out.append(f"   Size: {r.qty:,.6g} ({unit} {r.invest:,.0f}): +{unit} {r.profit:,.2f} at TP / "
                   f"-{unit} {abs(r.loss):,.2f} at SL. Out by {r.exit_by} PKT if neither.")
    out.append("  Place the TP and the SL the moment you are filled. One scalp at a time. Spot only, no leverage.")
    return out


# ----------------------------------------------------------------------------
# PSX: live confirmation of a small-profit plan from today's ticks
# ----------------------------------------------------------------------------
OPENING_RANGE_MIN = 15


def bars_from_ticks(ticks: pd.DataFrame, minutes: int = 5) -> pd.DataFrame:
    """Candles from ticks (columns: time [UTC seconds], price, optional volume)."""
    if ticks is None or len(ticks) == 0:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
    t = ticks.copy()
    t["date"] = pd.to_datetime(t["time"], unit="s")
    t["volume"] = pd.to_numeric(t["volume"], errors="coerce").fillna(0) if "volume" in t else 0.0
    g = t.sort_values("date").set_index("date").resample(f"{minutes}min")
    b = pd.DataFrame(dict(open=g.price.first(), high=g.price.max(), low=g.price.min(), close=g.price.last(),
                          volume=g.volume.sum())).dropna(subset=["close"]).reset_index()
    return b


def session_state(bars: pd.DataFrame, minutes: int = 5) -> dict:
    """Today's VWAP, opening range and last price from today's candles."""
    if bars is None or bars.empty:
        return {}
    v = bars.volume.where(bars.volume > 0, 1.0)
    tp = (bars.high + bars.low + bars.close) / 3
    k = max(1, OPENING_RANGE_MIN // minutes)
    first = bars.head(k)
    return dict(last=float(bars.close.iloc[-1]), vwap=float((tp * v).sum() / v.sum()),
                or_high=float(first.high.max()), or_low=float(first.low.min()), high=float(bars.high.max()),
                low=float(bars.low.min()), open=float(bars.open.iloc[0]), bars=int(len(bars)),
                or_done=len(bars) > k)


def confirm(entry: float, buy_max: float, tp: float, stop: float, state: dict) -> tuple[str, str, list[str]]:
    """(what to do now, tone, reasons) for a same-day plan given today's session so far.

    Tone: buy / wait / skip / tp / stop."""
    if not state:
        return "No live data yet", "wait", ["Today's ticks aren't available. Use the plan's limit prices."]
    last, vwap = state["last"], state["vwap"]
    why = [f"Price {last:.2f}, today's VWAP {vwap:.2f}, opening range {state['or_low']:.2f}-{state['or_high']:.2f}."]
    if state["high"] >= tp and state["low"] > stop:
        return "TP already touched today: nothing left to buy", "tp", why
    if state["low"] <= stop:
        return "Stop level already touched today: skip", "stop", why + ["The plan failed before you entered."]
    if last > buy_max:
        return f"Above the buy limit ({buy_max:.2f}): don't chase", "skip", \
            why + ["Buying higher shrinks the profit and widens the loss. Wait for a dip back or skip."]
    if not state["or_done"]:
        return "Opening range still forming: wait a few minutes", "wait", why
    ok_vwap, ok_or = last >= vwap, last >= state["or_low"]
    if ok_vwap and ok_or:
        return f"ENTER: limit buy up to {buy_max:.2f}", "buy", \
            why + ["Above VWAP and holding the opening range: buyers are in control today."]
    if not ok_or:
        return "Below the opening range: skip for now", "skip", \
            why + ["It broke under the first 15 minutes' low. Sellers are in control."]
    return "Below VWAP: wait for it to trade back above", "wait", \
        why + ["Under today's average price, buyers are losing so far. A move back above VWAP is the trigger."]
