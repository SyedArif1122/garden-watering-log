"""Risk guards (v4.7): the checks that would have kept the PORTAL/USDT signal of 8-12 Dec 2026 off the board.

What happened (replayed on the real Binance daily candles, see GUARDS.md):
  * 27 Nov PORTAL spiked +231% in one day (high 0.0437), wicked to 0.0562 the next day and closed at 0.0149.
  * That one candle inflated the 14-day ATR from ~7% of the price to ~40%, and it stayed above 20% for weeks.
  * On 8 Dec (+48% day) the Swing engine said BUY (grade B) with a stop 2 ATR away = -65%, and T1 = +97%.
    T1 could not be reached (best high afterwards: +41%), the stop was meaningless, and BTC was RISK-OFF
    (down ~45% from its 90-day high). On 13 Dec PORTAL fell 24%, the score dropped to "Exit / avoid", the
    BUY disappeared from "Top setups now" and the trade was left in a loss.

The guards (pure functions, unit-tested in tests/test_guards.py):

1. **Pump hangover** - a pump day (high >= +40% over the previous close, or a true range >= 4x the normal range
   together with a +20% high) blocks NEW buys for COOLDOWN bars, unless price closes back above the pump's high
   (then it is a real breakout, not a fading spike). The pump day itself is always blocked (chasing).
   PSX rarely triggers it (the daily limit is max(10%, Rs 1)): PSX spikes and lock days have their own guards
   in psxguard.py (v4.14, the ANL case).
2. **Polluted ATR** - while the normal 14-day ATR is more than ATR_POLLUTED x the robust ATR (true ranges capped
   at 3x their recent median), stops and targets built on ATR are not trustworthy: no new buys.
3. **Pump-prone coin** - PRONE_COUNT or more pump days in the last 180 that each gave back at least half of the
   spike within 10 days: a coin that is pumped and dumped repeatedly. No buys.
4. **Stop cap** - the Swing plan's stop may not be more than MAX_STOP_PCT away (crypto 15%, PSX 10%). Wider =
   NO TRADE, not a smaller position: a -65% stop is not a plan.
5. **Crypto market risk-off** - when BTC is below its trend reference, crypto gets no new BUY from the Swing and
   Day planners either (before v4.7 this only blocked "Strong buy"; the Pro desk already required RISK-ON).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PUMP_PCT = 40.0          # high vs previous close, %, = a pump day
PUMP_RANGE_X = 4.0       # or: true range >= this x the median true range of the previous 30 bars ...
PUMP_RANGE_MIN_PCT = 20.0  # ... AND a high at least this % over the previous close
COOLDOWN = 20            # bars after a pump with no new buys (unless the pump high is reclaimed on a close)
ATR_POLLUTED = 1.5       # ATR / robust ATR above this = ATR still inflated by a spike
PRONE_LOOKBACK, PRONE_COUNT, PRONE_GIVEBACK = 180, 3, 0.5
MAX_STOP_PCT = {"crypto": 15.0, "psx": 10.0}


def _tr(d: pd.DataFrame) -> pd.Series:
    if "tr" in d:
        return d["tr"].astype(float)
    prev = d.close.shift(1)
    return pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def robust_atr(d: pd.DataFrame, n: int = 14, cap_x: float = 3.0) -> pd.Series:
    """Wilder ATR on true ranges capped at cap_x x their median of the previous 20 bars, so one pump candle can't
    inflate every stop for weeks. Same as the normal ATR on ordinary days."""
    tr = _tr(d)
    med = tr.rolling(20, min_periods=5).median().shift(1)
    capped = tr.where(med.isna(), np.minimum(tr, cap_x * med))
    return _wilder(capped, n).fillna(capped.expanding(min_periods=3).mean())


def pump_days(d: pd.DataFrame) -> pd.Series:
    """True on pump days."""
    tr = _tr(d)
    prev = d.close.shift(1)
    up = (d.high / prev - 1) * 100
    med = tr.rolling(30, min_periods=10).median().shift(1)
    big = (up >= PUMP_PCT) | ((tr >= PUMP_RANGE_X * med) & (up >= PUMP_RANGE_MIN_PCT))
    return big.fillna(False).astype(bool)


def frame(d: pd.DataFrame) -> pd.DataFrame:
    """Per bar: pump, hangover, polluted ATR, pump-prone and the combined `pump_block` (no new buys)."""
    out = pd.DataFrame(index=d.index)
    p = pump_days(d)
    h, c = d.high.to_numpy(float), d.close.to_numpy(float)
    n = len(d)
    hang = np.zeros(n, bool)
    last_i, pump_hi = -10 ** 9, np.nan
    pv = p.to_numpy()
    for i in range(n):
        if pv[i]:
            pump_hi = h[i] if i - last_i > COOLDOWN or not np.isfinite(pump_hi) else max(pump_hi, h[i])
            last_i = i
        if i == last_i:
            hang[i] = True                                    # never buy the pump candle itself
        elif i - last_i <= COOLDOWN and np.isfinite(pump_hi) and c[i] < pump_hi:
            hang[i] = True
    # pump-prone: pumps that gave back at least PRONE_GIVEBACK of the spike within 10 bars
    prev_c = d.close.shift(1).to_numpy(float)
    low_fwd = d.low[::-1].rolling(10, min_periods=1).min()[::-1].shift(-1).to_numpy(float)
    faded = np.zeros(n, bool)
    for i in np.flatnonzero(pv):
        spike = h[i] - prev_c[i]
        # judged only once the 10 bars have passed (no look-ahead in back-tests)
        if spike > 0 and np.isfinite(low_fwd[i]) and i + 10 < n:
            faded[i] = (h[i] - min(low_fwd[i], c[i])) >= PRONE_GIVEBACK * spike
    faded_known = pd.Series(faded, index=d.index).shift(10, fill_value=False)
    prone = faded_known.astype(int).rolling(PRONE_LOOKBACK, min_periods=1).sum() >= PRONE_COUNT
    atr = d["atr"].astype(float) if "atr" in d else _wilder(_tr(d), 14)
    ratb = atr / robust_atr(d).replace(0, np.nan)
    out["pump"] = p
    out["pump_hangover"] = hang
    out["atr_polluted"] = (ratb > ATR_POLLUTED).fillna(False)
    out["pump_prone"] = prone.fillna(False).astype(bool)
    out["pump_block"] = out.pump_hangover | out.atr_polluted | out.pump_prone
    return out


def why(row) -> list[str]:
    """Plain reasons for a guard row (a dict / Series from frame())."""
    out = []
    if bool(row.get("pump_hangover", False)):
        out.append(f"pump in the last {COOLDOWN} days and price is still under the pump's high (spikes usually fade)")
    if bool(row.get("atr_polluted", False)):
        out.append("volatility (ATR) still inflated by a spike: stop and target would be meaningless")
    if bool(row.get("pump_prone", False)):
        out.append(f"pumped and dumped {PRONE_COUNT}+ times in {PRONE_LOOKBACK} days")
    return out


def stop_too_wide(entry: float, stop: float, market: str) -> tuple[bool, float]:
    """(blocked, stop distance %). A stop at or below zero is always blocked."""
    if not (np.isfinite(entry) and np.isfinite(stop)) or entry <= 0:
        return True, np.nan
    pct = (entry - stop) / entry * 100
    return (stop <= 0 or pct > MAX_STOP_PCT.get(market, 15.0)), pct
