"""PSX trap guards (v4.14): the checks that would have kept the ANL signal of 9 Dec 2026 off the board.

What happened (real PSX daily candles, tests/data/ANL_1d.csv; replayed in tests/test_psxguard.py):

  * ANL traded about 190,000 shares on a normal day (about Rs 1.8 million).
  * 9 Dec: 6.39 million shares (33x a normal day), price from 9.05 to 10.05. That is +Rs 1.00 = +11.05%:
    the UPPER LOCK. Under Rs 10 the PSX limit is Rs 1, not 10%, so the app (which assumed 10%) did not see a lock.
  * The Swing engine scored that candle "Strong buy" and the Pro desk said "20-day breakout, ACTIVE:
    entry 10.05, stop 9.45, target 10.95".
  * 10 Dec: opened 10.25 (gap up), high 10.40, closed 9.74. 11 Dec: low 9.42 (stop hit). 15 Dec: 9.39.
  * The same thing had already happened twice in eight weeks: 19 Oct (locked at 9.60, next close 8.98) and
    23 Nov (high 9.88 on 20x volume, back to 9.34 in two days). Nothing in the app remembered it.
  * The app's own fake-breakout check said FAILED on 10 Dec, but the Swing list kept saying "Strong buy".

Root causes, and the guard for each (all pure functions on daily candles, no look-ahead):

1. LOCK DAY. A close at the upper lock has buyers queued and no sellers: you can't tell a real breakout from a
   one-day push, and the next open gaps. Guard: no new buy on a candle that closes at / next to the upper lock.
   The lock is max(10%, Rs 1) of the previous close (`limit_pct`).
2. SPIKE HANGOVER. A spike day (a high at least 60% of the day's limit above the previous close, a close up at
   least 40% of it, on 4x the median volume; or any lock close) needs proof. Guard:
   no new buy on the spike candle or for HANGOVER candles after it, unless a later close is above the spike's high.
3. SPIKE-AND-FADE HISTORY. A spike that gives back half of its move within 3 candles has "faded". Guard:
   PRONE_COUNT or more faded spikes in PRONE_LOOKBACK candles = a stock that is pushed up and sold into: no
   breakout buys.
4. THIN ON A NORMAL DAY. The old liquidity gate used the 20-day AVERAGE traded value, which the pump day itself
   inflates. Guard: the 20-day MEDIAN of the days BEFORE today (`typical_value`).
5. FAILED BREAKOUT. A close back under the broken level within 3 candles, and still under it. Guard: no new buy
   until price closes back above the level (`failed_breakout`).

`frame()` returns one row per candle; `psx_trap` is the combined "no new buy" flag and `why()` the plain reasons.
Switch: engine.PSX_TRAPS ("block" default, "warn" = show the reasons but keep the BUY, "off").

Honest limits: built and verified on ANL (3 spikes, 3 fades) and checked not to disturb JVDC. PSX history could
not be downloaded in the build sandbox, so run `python backtest.py --market psx --list KMI30` and
`python penny.py --market psx --study` on your computer before trusting it with size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMIT_PCT = 10.0          # PSX daily price limit, % of the previous close ...
LIMIT_MIN_RS = 1.0        # ... or this many rupees, whichever is LARGER (so a Rs 5 stock can move 20% a day)
TICK = 0.01               # PSX price step, rupees
LOCK_TICKS = 3            # a close within this many ticks of the limit price = a lock close
SPIKE_FRAC = 0.6          # day's high at least this share of the day's limit above the previous close ...
SPIKE_MIN_PCT = 5.0       # ... and at least this many %,
SPIKE_CLOSE_FRAC = 0.4    # ... that CLOSED up at least this share of the limit (and 3%): a spike that was already
SPIKE_CLOSE_MIN = 3.0     #     rejected the same day (long upper wick, flat close) is over, nobody is left to chase it
SPIKE_VOL_X = 4.0         # ... on at least this many times the median volume of the previous 20 candles
FADE_BARS = 3             # a spike "faded" when, within this many candles,
FADE_GIVEBACK = 0.5       # a close gave back at least this share of the spike (previous close -> spike high)
HANGOVER = 10             # candles after a spike with no new buy (unless a close is above the spike's high)
PRONE_LOOKBACK = 120      # candles
PRONE_COUNT = 2           # faded spikes in the look-back = spike-and-fade stock
FAIL_DAYS = 3             # same as fakeout.FAIL_DAYS
BO_LOOKBACK = 15          # a breakout older than this is no longer "the" breakout
BO_BARS = 20              # the level: the highest high of the previous BO_BARS candles
BO_MIN_MARGIN = 0.25      # a breakout counts when its close is at least this many ATRs above the level (not a poke)
MIN_TYPICAL_VALUE = 3_000_000.0   # PKR traded on a NORMAL day (20-day median) needed for a BUY in the main engine
MAX_DAY_SHARE = 0.02      # an order bigger than this share of a normal day's traded value is hard to exit


def limit_pct(prev_close, pct: float = LIMIT_PCT, min_rs: float = LIMIT_MIN_RS):
    """The real PSX daily limit in % of the previous close: max(10%, Rs 1). Works on floats and Series."""
    p = pd.to_numeric(prev_close, errors="coerce") if not np.isscalar(prev_close) else float(prev_close)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.fmax(pct, min_rs / np.where(np.asarray(p, float) > 0, np.asarray(p, float), np.nan) * 100)
    if np.isscalar(prev_close):
        return float(out) if np.isfinite(out) else pct
    return pd.Series(out, index=prev_close.index).fillna(pct)


def limit_prices(prev_close: float) -> tuple[float, float]:
    """(lower lock, upper lock) prices for tomorrow, from today's close."""
    p = float(prev_close)
    step = max(p * LIMIT_PCT / 100, LIMIT_MIN_RS)
    return max(round(p - step, 2), TICK), round(p + step, 2)


def tick_pct(price: float, tick: float = TICK) -> float:
    """One price step in % of the price (Rs 0.01 on a Rs 1.50 share = 0.67%)."""
    return tick / price * 100 if price and price > 0 else np.nan


def typical_value(d: pd.DataFrame, n: int = 20) -> pd.Series:
    """PKR (or USD) traded on a NORMAL day: the median of the previous n candles, today excluded, so the pump
    day can't make its own stock look liquid."""
    val = d.close.astype(float) * d.volume.astype(float)
    return val.rolling(n, min_periods=5).median().shift(1)


def _levels(d: pd.DataFrame) -> np.ndarray:
    return d.high.astype(float).rolling(BO_BARS, min_periods=5).max().shift(1).to_numpy(float)


def _atr(d: pd.DataFrame, n: int = 14) -> np.ndarray:
    h, l, c = d.high.astype(float), d.low.astype(float), d.close.astype(float)
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=3).mean().to_numpy(float)


def failed_breakout(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(failed, level) per candle. failed[t] is True when the latest breakout in the last BO_LOOKBACK candles
    (first close at least BO_MIN_MARGIN ATR above the previous 20-candle high) closed back under its level within
    FAIL_DAYS candles and the close of t is still under that level. Uses candles up to t only."""
    c = d.close.to_numpy(float)
    lvl = _levels(d)
    atr = _atr(d)
    n = len(d)
    first = np.zeros(n, bool)
    for i in range(1, n):
        clear = np.isfinite(lvl[i]) and np.isfinite(atr[i]) and c[i] >= lvl[i] + BO_MIN_MARGIN * atr[i]
        first[i] = clear and not (np.isfinite(lvl[i - 1]) and c[i - 1] > lvl[i - 1])
    failed, level = np.zeros(n, bool), np.full(n, np.nan)
    for t in range(n):
        for b in range(t - 1, max(-1, t - BO_LOOKBACK - 1), -1):
            if not first[b]:
                continue
            nxt = c[b + 1:min(t, b + FAIL_DAYS) + 1]
            if len(nxt) and (nxt < lvl[b]).any() and c[t] < lvl[b]:
                failed[t], level[t] = True, lvl[b]
            break                                        # only the most recent breakout counts
    return failed, level


def frame(d: pd.DataFrame, min_value: float = MIN_TYPICAL_VALUE) -> pd.DataFrame:
    """Per candle: limit_pct, lock_up, spike, spike_hangover, fades (faded spikes known so far, last
    PRONE_LOOKBACK candles), spike_prone, bo_failed, bo_level, typical_value, thin, and the combined psx_trap."""
    h, c, v = d.high.to_numpy(float), d.close.to_numpy(float), d.volume.to_numpy(float)
    n = len(d)
    out = pd.DataFrame(index=d.index)
    prev = np.r_[np.nan, c[:-1]]
    lim = limit_pct(pd.Series(prev, index=d.index)).to_numpy(float)
    lim_abs = prev * lim / 100
    with np.errstate(divide="ignore", invalid="ignore"):
        up_hi = (h / prev - 1) * 100
        up_cl = (c / prev - 1) * 100
    lock_up = np.isfinite(prev) & (c >= prev + lim_abs - LOCK_TICKS * TICK - 1e-9) & (up_cl > 0)
    med_vol = pd.Series(v, index=d.index).rolling(20, min_periods=5).median().shift(1).to_numpy(float)
    big_vol = np.isfinite(med_vol) & (med_vol > 0) & (v >= SPIKE_VOL_X * med_vol)
    spike = lock_up | (np.isfinite(up_hi) & (up_hi >= np.fmax(SPIKE_MIN_PCT, SPIKE_FRAC * lim)) & big_vol
                       & (up_cl >= np.fmax(SPIKE_CLOSE_MIN, SPIKE_CLOSE_FRAC * lim)))

    # hangover: after a spike, no new buy until a close above the spike's high (or HANGOVER candles pass)
    hang = np.zeros(n, bool)
    last_i, spike_hi = -10 ** 9, np.nan
    for i in range(n):
        if spike[i]:
            spike_hi = h[i] if (i - last_i > HANGOVER or not np.isfinite(spike_hi)) else max(spike_hi, h[i])
            last_i = i
            hang[i] = True                               # never buy the spike candle itself (that is the chase)
        elif i - last_i <= HANGOVER and np.isfinite(spike_hi) and c[i] <= spike_hi:
            hang[i] = True
        elif i - last_i <= HANGOVER and np.isfinite(spike_hi) and c[i] > spike_hi:
            last_i, spike_hi = -10 ** 9, np.nan          # the spike high was reclaimed on a close: a real move

    # faded spikes, counted only once the FADE_BARS candles after the spike have closed (no look-ahead)
    faded_known = np.zeros(n, bool)
    for i in np.flatnonzero(spike):
        j = i + FADE_BARS
        if j >= n or not np.isfinite(prev[i]):
            continue
        half = prev[i] + (1 - FADE_GIVEBACK) * (h[i] - prev[i])
        if c[i + 1:j + 1].min() <= half:
            faded_known[j] = True
    fades = pd.Series(faded_known.astype(int), index=d.index).rolling(PRONE_LOOKBACK, min_periods=1).sum()
    bo_failed, bo_level = failed_breakout(d)
    tv = typical_value(d)

    out["limit_pct"] = lim
    out["lock_up"] = lock_up
    out["spike"] = spike
    out["spike_hangover"] = hang
    out["fades"] = fades.to_numpy(int)
    out["spike_prone"] = out.fades >= PRONE_COUNT
    out["bo_failed"] = bo_failed
    out["bo_level"] = bo_level
    out["typical_value"] = tv.to_numpy(float)
    out["thin"] = (tv < min_value).fillna(False).to_numpy(bool)
    out["psx_trap"] = out.lock_up | out.spike_hangover | out.spike_prone | out.bo_failed | out.thin
    return out


def why(row, min_value: float = MIN_TYPICAL_VALUE) -> list[str]:
    """Plain reasons for one row of frame()."""
    g = row.get if hasattr(row, "get") else (lambda k, default=None: getattr(row, k, default))
    out = []
    if bool(g("lock_up", False)):
        out.append(f"closed at the upper lock (+{float(g('limit_pct', LIMIT_PCT)):.1f}% = the day's limit): only "
                   "buyers, no sellers. The next open usually gaps and then fades. Wait for a close that holds")
    if bool(g("spike_hangover", False)):
        out.append(f"a volume spike in the last {HANGOVER} days and price has not closed above that spike's high: "
                   "most such spikes are given back")
    if bool(g("spike_prone", False)):
        out.append(f"{int(g('fades', 0))} spikes in the last {PRONE_LOOKBACK} days were given back within "
                   f"{FADE_BARS} days: this share is pushed up and sold into")
    if bool(g("bo_failed", False)):
        lv = float(g("bo_level", np.nan))
        out.append(f"failed breakout: it closed back under {lv:.2f} within {FAIL_DAYS} days and is still under it")
    if bool(g("thin", False)):
        tv = float(g("typical_value", np.nan))
        out.append(f"a normal day trades only Rs {tv / 1e6:.1f} million (needs {min_value / 1e6:.0f}): hard to "
                   "sell without moving the price" if np.isfinite(tv) else "too little trading on a normal day")
    return out


def max_order_value(typical: float, share: float = MAX_DAY_SHARE) -> float:
    """The largest order (PKR) that is still a small part of a normal day's trading."""
    return float(typical) * share if np.isfinite(typical) and typical > 0 else 0.0
