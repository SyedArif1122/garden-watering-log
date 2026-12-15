"""
strategylab.py: v4.12 Strategy Lab. Nine advanced strategies, one honest simulator, a market-regime router.

Why: Mizan's planners each test their own rule in their own way. The lab runs NINE well-known professional
strategies through the SAME realistic simulator on the SAME candles, so you can see which one actually suits a
symbol, and which one the market is in the mood for right now.

Strategies (all on completed daily candles, signal at a close, bought at the NEXT open):

  Trend (need an uptrend)                         Mean reversion (work in ranges)
  - donchian    Turtle 20-day breakout            - rsi2        Connors RSI-2 dip (the v4.8 quick-profit rule)
  - squeeze     TTM squeeze release (BB in KC)    - zscore      Bollinger re-entry (close back inside -2 sigma)
  - pullback    EMA-20 pullback in a 20>50 trend  - divergence  bullish RSI divergence, confirmed
  - nr7         narrowest range of 7 + breakout
  - supertrend  Supertrend flip up
  - rs_mom      relative strength vs the benchmark at a 30-day high (crypto vs BTC)

  adaptive      the REGIME ROUTER: each day the market is classed TREND UP / RANGE / TREND DOWN (EMA-50 slope +
                ADX). Trend days take trend strategies, range days take mean-reversion ones, down-trend days only
                the RSI-2 dip. This is the "use the right tool for the market" idea, tested like everything else.

Simulator (same for all, matches the rest of Mizan): fill = next open + slippage, fees on both sides, a gap above
the signal close by more than 1 ATR is not chased, stop first when stop and target touch in one candle, a gap
through the stop fills at the open, half sold at T1 (1R) then the stop goes to break-even, the rest exits at T2,
a chandelier trail, the strategy's own exit (taken at the NEXT open, never at a close you could not trade) or the
time limit. Stops use the spike-proof ATR (guards.robust_atr) and are clamped to MAX_STOP_PCT.

Honesty tools:
  * walk-forward: each strategy's first 60% of candles vs the last 40% (out-of-sample), side by side.
  * auto-pick: the strategy that was best in-sample is then judged ONLY on the out-of-sample part.
  * grade A / B (crypto): BTC above / below its 20-day average on the signal day (the v4.9 / v4.11 finding).
  * sizing: quarter-Kelly from the tested trades, shrunk toward zero when there are few, capped at your risk %.

CLI:
  python strategylab.py PORTAL                     # live data (Binance), today's state of every strategy
  python strategylab.py --csv tests/data/XAI_1d.csv --bench tests/data/BTC_close_1d.csv
  python strategylab.py --study                    # the bundled real-data study (BACKTEST.md, v4.12)
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

import engine
import guards
import quickprofit

FEE = {"crypto": 0.001, "psx": 0.0020}        # per side (Binance spot / PSX all-in, as elsewhere in Mizan)
SLIP = {"crypto": 0.002, "psx": 0.002}
MAX_STOP_PCT = {"crypto": 20.0, "psx": 10.0}  # a wider stop is clamped to this (the trade still happens, at a closer stop)
CHASE_ATR = 1.0                               # skip when the next open gaps more than this many ATRs over the signal close
WARMUP = 55                                   # candles before the first signal (EMA-50 needs them)
IS_FRAC = 0.60                                # walk-forward: first 60% in-sample, last 40% out-of-sample
FEW = 15                                      # Kelly shrink: weight = n / (n + FEW)
KELLY_FRAC = 0.25                             # quarter-Kelly
B_SIZE = 0.5                                  # grade B: half size
ADX_TREND = 18.0
FRESH_BARS = 3                                # a signal stays "still valid" this many candles


# ------------------------------------------------------------------------------------------------------
# Indicators (all known at the close of their own candle)
# ------------------------------------------------------------------------------------------------------
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    if "date" not in d:
        d = d.reset_index().rename(columns={"index": "date"})
    dt = pd.to_datetime(d["date"])
    d["date"] = dt.dt.tz_localize(None) if dt.dt.tz is not None else dt
    for c in ("open", "high", "low", "close"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["volume"] = pd.to_numeric(d["volume"], errors="coerce").astype(float) if "volume" in d else np.nan
    d = d.dropna(subset=["open", "high", "low", "close"]).sort_values("date").drop_duplicates("date")
    return d[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _bench_close(dates: pd.Series, bench: pd.DataFrame | None) -> np.ndarray:
    """Benchmark close known on each date (as-of merge, never a later close)."""
    if bench is None or len(bench) == 0:
        return np.full(len(dates), np.nan)
    b = bench[["date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    b = b.dropna().drop_duplicates("date").sort_values("date")
    left = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates).reset_index(drop=True)).dt.normalize()
                         .astype("datetime64[ns]")})
    left["_i"] = range(len(left))
    m = pd.merge_asof(left.sort_values("date"), b, on="date").sort_values("_i")
    return m.close.to_numpy(float)


def indicators(df: pd.DataFrame, bench: pd.DataFrame | None = None) -> pd.DataFrame:
    x = _clean(df)
    c, h, lo = x.close, x.high, x.low
    x["atr"] = guards.robust_atr(x)
    x["ema20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    x["ema50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    x["slope50"] = x.ema50 / x.ema50.shift(10) - 1
    x["sma20"] = c.rolling(20).mean()
    x["sd20"] = c.rolling(20).std(ddof=0)
    x["bb_lo"] = x.sma20 - 2 * x.sd20
    # ADX(14)
    up, dn = h.diff(), -lo.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=x.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=x.index)
    prev = c.shift(1)
    tr = pd.concat([h - lo, (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    atr14 = _wilder(tr, 14)
    pdi, mdi = 100 * _wilder(pdm, 14) / atr14, 100 * _wilder(mdm, 14) / atr14
    x["adx"] = _wilder(100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan), 14)
    # RSI-14 and RSI-2
    delta = c.diff()
    g, l_ = _wilder(delta.clip(lower=0), 14), _wilder(-delta.clip(upper=0), 14)
    x["rsi14"] = 100 - 100 / (1 + g / l_.replace(0, np.nan))
    q = quickprofit.indicators(x)
    x["rsi2"], x["sma5"], x["chg"] = q.rsi2, q.sma5, q.chg
    # Donchian / ranges
    x["hh20"] = h.rolling(20).max().shift(1)
    x["ll20"] = lo.rolling(20).min().shift(1)
    x["ll10"] = lo.rolling(10).min().shift(1)
    rng = h - lo
    x["nr7"] = rng <= rng.rolling(7).min()
    # TTM squeeze: Bollinger(20, 2) inside Keltner(20, 1.5 ATR-20)
    katr = _wilder(tr, 20)
    sq = ((x.sma20 + 2 * x.sd20) < (x.ema20 + 1.5 * katr)) & (x.bb_lo > (x.ema20 - 1.5 * katr))
    x["sq_on"] = sq.fillna(False)
    x["sq_run"] = x.sq_on.astype(int).rolling(6).sum()
    x["mom"] = c - ((h.rolling(20).max() + lo.rolling(20).min()) / 2 + x.sma20) / 2
    # Supertrend (engine's implementation)
    line, direc = engine._supertrend(h, lo, c, atr14.bfill(), 3.0)
    x["st_line"], x["st_dir"] = line, direc
    # RSI divergence (engine's, flag raised k bars after the swing: no look-ahead)
    bull, _ = engine._divergence(lo, h, x.rsi14.fillna(50), k=3, lookback=40, hold=4)
    x["bull_div"] = bull
    # Benchmark: relative strength and the A / B grade
    bc = _bench_close(x.date, bench)
    x["bench"] = bc
    if np.isfinite(bc).sum() > 30:
        ratio = c / pd.Series(bc, index=x.index)
        x["rs_high"] = ratio >= ratio.rolling(30).max().shift(1)
        bs = pd.Series(bc, index=x.index)
        x["bench_up"] = (bs > bs.rolling(quickprofit.BTC_MA).mean()).astype(float).where(
            bs.rolling(quickprofit.BTC_MA).count() >= quickprofit.BTC_MA)
    else:
        x["rs_high"] = False
        x["bench_up"] = np.nan
    # Regime
    trend_up = (c > x.ema50) & (x.slope50 > 0) & (x.adx >= ADX_TREND)
    trend_dn = (c < x.ema50) & (x.slope50 < 0)
    x["regime"] = np.where(x.ema50.isna(), "WARMUP", np.where(trend_up, "TREND UP",
                                                              np.where(trend_dn, "TREND DOWN", "RANGE")))
    atrp = x.atr / c
    x["vol_pct"] = atrp.rolling(120, min_periods=40).rank(pct=True) * 100
    return x


# ------------------------------------------------------------------------------------------------------
# Strategies
# ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Strategy:
    key: str
    name: str
    kind: str                                        # "trend" or "reversion"
    signal: Callable[[pd.DataFrame], pd.Series]      # True on a completed close that gives a buy at the next open
    stop: Callable[[pd.DataFrame, int, float], float]   # (x, signal bar, fill) -> stop price
    t1_r: float | None = 1.0                         # sell half here (R); None = no partial
    t2_r: float | None = None                        # sell the rest here (R); None = ride it
    trail_atr: float | None = None                   # chandelier: highest close - k ATR, once +1R or after T1
    exit: Callable[[pd.DataFrame, int, float], bool] | None = None   # close-based exit, taken at the next open
    hold: int = 20
    needs_bench: bool = False
    idea: str = ""
    regimes: tuple = ("TREND UP", "RANGE", "TREND DOWN")


def _b(s) -> pd.Series:
    return pd.Series(s).fillna(False).astype(bool)


def _atr_stop(k: float):
    return lambda x, i, fill: fill - k * x.atr.iat[i]


def _low_stop(n: int, pad: float):
    return lambda x, i, fill: float(x.low.iloc[max(0, i - n + 1):i + 1].min()) - pad * x.atr.iat[i]


STRATEGIES: dict[str, Strategy] = {s.key: s for s in [
    Strategy("donchian", "Turtle breakout (20-day high)", "trend",
             lambda x: _b((x.close > x.hh20) & (x.close > x.ema50)),
             _atr_stop(2.0), t1_r=1.0, trail_atr=3.0,
             exit=lambda x, m, f: x.close.iat[m] < x.ll10.iat[m], hold=40,
             idea="Richard Dennis' Turtles: buy a close above the 20-day high in an uptrend, ride the trend, exit "
                  "under the 10-day low.", regimes=("TREND UP", "RANGE")),
    Strategy("squeeze", "TTM squeeze release", "trend",
             lambda x: _b((x.sq_run.shift(1) >= 5) & ~x.sq_on & (x.mom > 0) & (x.mom > x.mom.shift(1))
                          & (x.close > x.sma20)),
             _atr_stop(1.5), t1_r=1.0, trail_atr=2.5, hold=30,
             idea="John Carter: Bollinger Bands inside the Keltner Channel = volatility coiled. Buy when it releases "
                  "with upward momentum.", regimes=("TREND UP", "RANGE")),
    Strategy("pullback", "EMA-20 pullback in an uptrend", "trend",
             lambda x: _b((x.ema20 > x.ema50) & (x.slope50 > 0) & (x.low <= x.ema20 * 1.01) & (x.close > x.ema20)
                          & (x.close > x.open) & x.rsi14.between(40, 65)),
             _low_stop(3, 0.3), t1_r=1.0, t2_r=2.0, hold=15,
             idea="Buy the dip in a rising market: price touches the 20-day EMA while the 20 is above the 50, and "
                  "closes green back above it.", regimes=("TREND UP",)),
    Strategy("nr7", "NR7 contraction breakout", "trend",
             lambda x: _b(x.nr7.shift(1).fillna(False).astype(bool) & (x.close > x.high.shift(1))
                          & (x.close > x.ema50)),
             lambda x, i, fill: float(x.low.iat[i - 1]) - 0.1 * x.atr.iat[i], t1_r=1.0, t2_r=2.5, trail_atr=2.5,
             hold=12,
             idea="Toby Crabel: the narrowest range of 7 days precedes expansion. Buy the close above that quiet "
                  "day's high, stop under its low.", regimes=("TREND UP", "RANGE")),
    Strategy("supertrend", "Supertrend flip up", "trend",
             lambda x: _b((x.st_dir == 1) & (x.st_dir.shift(1) == -1)),
             lambda x, i, fill: min(float(x.st_line.iat[i]), fill - 0.5 * x.atr.iat[i]), t1_r=1.0,
             exit=lambda x, m, f: x.close.iat[m] < x.st_line.iat[m] or x.st_dir.iat[m] == -1, hold=60,
             idea="ATR band trend follower: buy the flip from down to up, sell when price closes back under the "
                  "line.", regimes=("TREND UP", "RANGE")),
    Strategy("rs_mom", "Relative strength leader", "trend",
             lambda x: _b(x.rs_high & (x.close > x.ema20) & (x.bench_up == 1) & (x.close > x.hh20 * 0.97)),
             _atr_stop(2.0), t1_r=1.0, trail_atr=3.0, hold=30, needs_bench=True,
             idea="Buy what beats the market: the coin / BTC ratio makes a 30-day high while BTC itself is rising.",
             regimes=("TREND UP", "RANGE")),
    Strategy("rsi2", "Connors RSI-2 dip", "reversion",
             lambda x: _b((x.rsi2 < quickprofit.RSI2_MAX) & ~(x.chg > quickprofit.NO_CHASE_PCT)),
             _atr_stop(2.5), t1_r=None,
             exit=lambda x, m, f: x.close.iat[m] > x.sma5.iat[m], hold=5,
             idea="Larry Connors: after a sharp 1-2 day dip (RSI-2 under 10), buy and sell on the bounce back over "
                  "the 5-day average. Mizan's quick-profit rule."),
    Strategy("zscore", "Bollinger re-entry (-2 sigma)", "reversion",
             lambda x: _b((x.close.shift(1) < x.bb_lo.shift(1)) & (x.close > x.bb_lo) & (x.close > x.close.shift(1))),
             _low_stop(3, 0.5), t1_r=1.0,
             exit=lambda x, m, f: x.close.iat[m] > x.sma20.iat[m], hold=10,
             idea="Price closed 2 standard deviations under its 20-day mean, then back inside: buy, exit at the mean.",
             regimes=("RANGE", "TREND UP")),
    Strategy("divergence", "Bullish RSI divergence", "reversion",
             lambda x: _b(x.bull_div & (x.close > x.high.shift(1))),
             _low_stop(10, 0.25), t1_r=1.0, t2_r=2.0, hold=15,
             idea="Price makes a lower low but RSI a higher low (sellers tiring); buy when a close clears the prior "
                  "candle's high.", regimes=("RANGE", "TREND DOWN", "TREND UP")),
]}

ROUTE = {"TREND UP": ["pullback", "donchian", "squeeze", "nr7", "rs_mom", "supertrend"],
         "RANGE": ["zscore", "divergence", "rsi2", "squeeze"],
         "TREND DOWN": ["rsi2"]}
ADAPTIVE = "adaptive"
ADAPTIVE_A = "adaptive_a"
NAMES = {**{k: s.name for k, s in STRATEGIES.items()}, ADAPTIVE: "Adaptive (regime router)",
         ADAPTIVE_A: "Adaptive, grade A days only"}


# ------------------------------------------------------------------------------------------------------
# Simulator
# ------------------------------------------------------------------------------------------------------
def _ret(fill: float, out: float, fee: float) -> float:
    return out / fill * (1 - fee) ** 2 - 1


def _masks(x: pd.DataFrame, keys: list[str]) -> dict[str, np.ndarray]:
    has_bench = bool(np.isfinite(x.bench.to_numpy(float)).sum() > 30)
    out = {}
    for k in keys:
        s = STRATEGIES[k]
        if s.needs_bench and not has_bench:
            out[k] = np.zeros(len(x), bool)
        else:
            out[k] = s.signal(x).to_numpy(bool)
    return out


def routed_masks(x: pd.DataFrame) -> dict[str, np.ndarray]:
    """Adaptive: each strategy may only fire on days whose regime routes to it."""
    m = _masks(x, list(STRATEGIES))
    reg = x.regime.to_numpy()
    return {k: v & np.isin(reg, [r for r, ks in ROUTE.items() if k in ks]) for k, v in m.items()}


def walk(x: pd.DataFrame, s: Strategy, j: int, fill: float, stop: float, market: str = "crypto",
         half: bool = False, start: int | None = None) -> dict:
    """Walk ONE trade bar by bar from its fill bar j with the lab's rules. Used by the back-test (simulate) AND by
    live trade management (tickets.follow), so the advice you get for an open trade is exactly the tested rule.

    Returns ret (fraction, whole position), why, out (exit bar), half (T1 sold), open (True = no exit yet because
    the data ran out before the time limit), and the live state: stop (current), t1, t2, best close, left
    (fraction still held), exit_now (the strategy exit fired on the LAST candle: sell at the next open),
    last_day (the final candle allowed by the time limit)."""
    fee, slip = FEE[market], SLIP[market]
    o, h, l, c, atr = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr"))
    n = len(x)
    risk = fill - stop
    t1 = fill + s.t1_r * risk if s.t1_r else np.nan
    t2 = fill + s.t2_r * risk if s.t2_r else np.nan
    left, ret, best, out, why, exit_now = (0.5 if half else 1.0), 0.0, fill, None, "time", False
    if half:
        stop = max(stop, fill * (1 + 2 * fee))
    last_day = j + s.hold - 1
    last = min(n - 1, last_day)
    first = j if start is None else start          # start > j: the fill bar's own high/low are not used (live entries
    m = j                                          # bought mid-candle, after its high or low may already have printed)
    for m in range(first, last + 1):
        if m > j and o[m] <= stop:                                     # gap through the stop
            ret += left * _ret(fill, o[m] * (1 - slip), fee)
            why, out = ("break-even" if half else "stop"), m
            break
        if l[m] <= stop:                                               # stop first when both touch
            ret += left * _ret(fill, stop * (1 - slip), fee)
            why, out = ("trail / break-even" if half or stop > fill else "stop"), m
            break
        if not half and np.isfinite(t1) and h[m] >= t1:
            ret += 0.5 * _ret(fill, t1, fee)
            left, half = 0.5, True
            stop = max(stop, fill * (1 + 2 * fee))
        if np.isfinite(t2) and h[m] >= t2 and (half or not np.isfinite(t1)):
            ret += left * _ret(fill, t2, fee)
            left, why, out = 0.0, "T2", m
            break
        best = max(best, c[m])
        if s.trail_atr and (half or best >= fill + risk) and np.isfinite(atr[m]):
            stop = max(stop, best - s.trail_atr * atr[m])
        if s.exit is not None and s.exit(x, m, fill) and (s.key != "rsi2" or c[m] > fill * (1 + 2 * fee)):
            if m < n - 1:                                              # RSI-2: the bounce exit only while in profit
                ret += left * _ret(fill, o[m + 1] * (1 - slip), fee)
                why, out = "strategy exit", m + 1
                break
            exit_now = True
    still_open = out is None and m == n - 1 and (m < last_day or exit_now)
    if out is None and not still_open:                                 # time limit: out at the next open
        px = o[m + 1] if m < n - 1 else c[m]
        ret += left * _ret(fill, px * (1 - slip), fee)
        out = min(m + 1, n - 1)
        why = "T1 + time" if half else "time"
    return dict(ret=ret, why=why, out=out, half=half, open=still_open, stop=stop, t1=t1, t2=t2, best=best,
                left=left, exit_now=exit_now, last_day=last_day, risk=risk, m=m)


def simulate(x: pd.DataFrame, keys: list[str], market: str = "crypto", masks: dict | None = None,
             start: int = WARMUP, end: int | None = None) -> pd.DataFrame:
    """One position at a time. At each completed close, the first strategy in `keys` that fires is taken.
    Signals on bars [start, end) only; a trade opened before `end` runs to its own exit."""
    slip, cap = SLIP[market], MAX_STOP_PCT[market] / 100
    masks = masks if masks is not None else _masks(x, keys)
    o, h, l, c, atr = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr"))
    reg, bup = x.regime.to_numpy(), x.bench_up.to_numpy(float)
    n = len(x)
    end = n - 1 if end is None else min(end, n - 1)
    rows = []
    i = max(start, 1)
    while i < end:
        k = next((k for k in keys if masks[k][i]), None)
        if k is None or not np.isfinite(atr[i]):
            i += 1
            continue
        s = STRATEGIES[k]
        j = i + 1
        if o[j] > c[i] + CHASE_ATR * atr[i]:
            i += 1
            continue
        fill = o[j] * (1 + slip)
        stop = s.stop(x, i, fill)
        if not np.isfinite(stop):
            i += 1
            continue
        stop = max(stop, fill * (1 - cap))
        risk = fill - stop
        if risk <= 0 or stop <= 0:
            i += 1
            continue
        w = walk(x, s, j, fill, stop, market)
        ret, why, out, half = w["ret"], w["why"], w["out"], w["half"]
        if w["open"]:                                                      # data ran out: marked at the last close
            ret += w["left"] * _ret(fill, c[-1] * (1 - SLIP[market]), FEE[market])
            out, why = n - 1, "still open"
        g = "A" if bup[i] == 1 else "B" if bup[i] == 0 else "-"
        rows.append(dict(strategy=k, signal=x.date.iat[i], date=x.date.iat[j], fill=fill, stop0=fill - risk,
                         risk_pct=risk / fill * 100, ret=ret * 100, r=ret / (risk / fill), exit=why,
                         bars=out - j + 1, half=half, regime=reg[i], grade=g, sig_i=i, open=bool(w["open"])))
        i = max(out, i + 1)
    cols = ["strategy", "signal", "date", "fill", "stop0", "risk_pct", "ret", "r", "exit", "bars", "half", "regime",
            "grade", "sig_i", "open"]
    return pd.DataFrame(rows, columns=cols)


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return dict(n=0, win=np.nan, avg=np.nan, avg_r=np.nan, pf=np.nan, total=0.0, worst=np.nan, dd=0.0)
    r = tr.r.to_numpy(float)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    eq = np.cumprod(1 + 0.01 * r)                       # 1% of the account risked per trade
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100)
    return dict(n=len(tr), win=float((tr.ret > 0).mean() * 100), avg=float(tr.ret.mean()), avg_r=float(r.mean()),
                pf=float(gains / losses) if losses > 0 else np.inf, total=float((eq[-1] - 1) * 100),
                worst=float(tr.ret.min()), dd=min(dd, 0.0))


def kelly_risk(tr: pd.DataFrame, max_risk_pct: float) -> tuple[float, str]:
    """Quarter-Kelly risk per trade (% of the account) from tested trades, shrunk with few cases, capped."""
    if tr is None or len(tr) < 3:
        return 0.0, "too few tested trades: paper-trade it first"
    r = tr.r.to_numpy(float)
    p = (r > 0).mean()
    w, lo = r[r > 0].mean() if (r > 0).any() else 0.0, -r[r <= 0].mean() if (r <= 0).any() else 0.0
    if w <= 0:
        return 0.0, "no winning trades in the test"
    if lo <= 0:
        lo = 1.0
    b = w / lo
    f = p - (1 - p) / b                                  # Kelly fraction of the account per 1R lost
    shrink = len(r) / (len(r) + FEW)
    risk = max(0.0, KELLY_FRAC * f * shrink * 100)
    if risk <= 0:
        return 0.0, f"negative edge (win {p * 100:.0f}%, payoff {b:.2f}): don't trade it"
    return min(risk, max_risk_pct), f"quarter-Kelly {KELLY_FRAC * f * 100:.1f}% × shrink {shrink:.2f} (n={len(r)})"


# ------------------------------------------------------------------------------------------------------
# Lab: every strategy on one symbol
# ------------------------------------------------------------------------------------------------------
@dataclass
class Lab:
    symbol: str
    market: str
    x: pd.DataFrame
    trades: dict = field(default_factory=dict)
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    now: pd.DataFrame = field(default_factory=pd.DataFrame)
    regime: str = ""
    grade: str = "-"
    split: str = ""
    pick: str = ""
    notes: list = field(default_factory=list)


def _run_all(x: pd.DataFrame, market: str, start: int, end: int | None) -> dict[str, pd.DataFrame]:
    base = _masks(x, list(STRATEGIES))
    out = {k: simulate(x, [k], market, base, start, end) for k in STRATEGIES}
    rm = routed_masks(x)
    order = list(dict.fromkeys(sum(ROUTE.values(), [])))
    out[ADAPTIVE] = simulate(x, order, market, rm, start, end)
    return out


def _exit_text(s: Strategy) -> str:
    parts = []
    if s.t1_r:
        parts.append(f"half at {s.t1_r:g}R, stop to break-even")
    if s.t2_r:
        parts.append(f"rest at {s.t2_r:g}R")
    if s.trail_atr:
        parts.append(f"trail {s.trail_atr:g} ATR under the best close")
    if s.exit is not None:
        parts.append({"donchian": "out under the 10-day low", "supertrend": "out on a close under the Supertrend",
                      "rsi2": "out on the bounce over the 5-day average", "zscore": "out at the 20-day mean"}
                     .get(s.key, "strategy exit"))
    parts.append(f"{s.hold} days max")
    return "; ".join(parts)


def _now_state(x: pd.DataFrame, lab_trades: dict, market: str, account: float, risk_pct: float) -> pd.DataFrame:
    masks = _masks(x, list(STRATEGIES))
    rm = routed_masks(x)
    n = len(x)
    last = x.iloc[-1]
    rows = []
    for k, s in STRATEGIES.items():
        m = masks[k]
        fired = [i for i in range(max(0, n - FRESH_BARS), n) if m[i]]
        state, i0 = "—", None
        if fired:
            i0 = fired[-1]
            age = n - 1 - i0
            moved = (last.close - x.close.iat[i0]) / max(x.atr.iat[i0], 1e-12)
            state = "BUY (next open)" if age == 0 else ("STILL VALID" if moved < CHASE_ATR else "MOVED: don't chase")
        entry = float(last.close)
        stop = s.stop(x, n - 1 if i0 is None else i0, entry) if np.isfinite(last.atr) else np.nan
        if np.isfinite(stop):
            stop = max(stop, entry * (1 - MAX_STOP_PCT[market] / 100))
        risk = entry - stop if np.isfinite(stop) else np.nan
        st_ = stats(lab_trades.get(k))
        kr, why = kelly_risk(lab_trades.get(k), risk_pct)
        g = "A" if last.bench_up == 1 else "B" if last.bench_up == 0 else "-"
        if g == "B":
            kr *= B_SIZE
        qty = account * kr / 100 / risk if risk and risk > 0 and kr > 0 else 0.0
        routed = bool(rm[k][i0]) if i0 is not None else (k in ROUTE.get(str(last.regime), []))
        rows.append(dict(key=k, strategy=s.name, kind=s.kind, state=state, fits_regime=routed,
                         entry=entry, stop=stop, t1=entry + s.t1_r * risk if s.t1_r and risk == risk else np.nan,
                         t2=entry + s.t2_r * risk if s.t2_r and risk == risk else np.nan,
                         stop_pct=risk / entry * 100 if risk == risk else np.nan,
                         n=st_["n"], win=st_["win"], avg_r=st_["avg_r"], pf=st_["pf"],
                         exit=_exit_text(s), risk_pct=kr, qty=qty, sizing=why))
    df = pd.DataFrame(rows)
    order = {"BUY (next open)": 0, "STILL VALID": 1, "MOVED: don't chase": 2, "—": 3}
    df["_o"] = df.state.map(order)
    df["_e"] = df.avg_r.fillna(-9)
    return df.sort_values(["_o", "fits_regime", "_e"], ascending=[True, False, False]).drop(columns=["_o", "_e"])


def run(df: pd.DataFrame, symbol: str = "", market: str = "crypto", bench: pd.DataFrame | None = None,
        account: float = 1000.0, risk_pct: float = 1.0) -> Lab:
    x = indicators(df, bench if market == "crypto" else bench)
    lab = Lab(symbol, market, x)
    if len(x) < WARMUP + 20:
        lab.notes.append(f"Only {len(x)} daily candles: the lab needs at least {WARMUP + 20}.")
        return lab
    split = WARMUP + int((len(x) - WARMUP) * IS_FRAC)
    lab.split = str(x.date.iat[split].date())
    full = _run_all(x, market, WARMUP, None)
    ins = _run_all(x, market, WARMUP, split)
    oos = _run_all(x, market, split, None)
    if np.isfinite(x.bench_up.to_numpy(float)).any():
        for d_ in (full, ins, oos):
            d_[ADAPTIVE_A] = d_[ADAPTIVE][d_[ADAPTIVE].grade == "A"]
    lab.trades = full
    rows = []
    for k in list(STRATEGIES) + [ADAPTIVE] + ([ADAPTIVE_A] if ADAPTIVE_A in full else []):
        a, i_, o_ = stats(full[k]), stats(ins[k]), stats(oos[k])
        ga = stats(full[k][full[k].grade == "A"]) if len(full[k]) else stats(None)
        rows.append(dict(key=k, strategy=NAMES[k], kind=STRATEGIES[k].kind if k in STRATEGIES else "router",
                         n=a["n"], win=a["win"], avg=a["avg"], avg_r=a["avg_r"], pf=a["pf"], total=a["total"],
                         dd=a["dd"], is_r=i_["avg_r"], is_n=i_["n"], oos_r=o_["avg_r"], oos_n=o_["n"],
                         a_n=ga["n"], a_r=ga["avg_r"]))
    t = pd.DataFrame(rows)
    # auto-pick: best in-sample average R with at least 4 trades, judged only out of sample
    cand = t[(t.is_n >= 4) & ~t.key.isin([ADAPTIVE, ADAPTIVE_A]) & (t.is_r > 0)].sort_values("is_r", ascending=False)
    if cand.empty:
        lab.notes.append(f"Auto-pick: no strategy made money here before {lab.split} (4+ trades). Standing aside is "
                         "the tested answer for this symbol.")
    else:
        lab.pick = str(cand.key.iat[0])
        r = t.set_index("key").loc[lab.pick]
        lab.notes.append(f"Auto-pick (best before {lab.split}): {NAMES[lab.pick]}, in-sample {r.is_r:+.2f}R over "
                         f"{int(r.is_n)} trades → after {lab.split}: "
                         + (f"{r.oos_r:+.2f}R over {int(r.oos_n)} trades." if r.oos_n else "no trades yet."))
    t["verdict"] = np.select(
        [t.n < 5, (t.avg_r > 0) & (t.oos_r > 0), (t.avg_r > 0) & ~(t.oos_r > 0)],
        ["too few trades", "EDGE (holds out of sample)", "faded recently"], default="no edge here")
    lab.table = t.sort_values(["avg_r"], ascending=False, na_position="last").reset_index(drop=True)
    last = x.iloc[-1]
    lab.regime = str(last.regime)
    lab.grade = "A" if last.bench_up == 1 else "B" if last.bench_up == 0 else "-"
    lab.now = _now_state(x, full, market, account, risk_pct)
    if np.isfinite(last.vol_pct) and last.vol_pct >= 85:
        lab.notes.append(f"Volatility is high (ATR in the top {100 - last.vol_pct:.0f}% of the last 120 days): "
                         "stops are wider, so the share count is smaller.")
    if lab.grade == "B":
        lab.notes.append("Grade B: BTC is under its 20-day average. Sizes are halved (v4.9 / v4.11 finding).")
    return lab


def consensus(lab: Lab) -> dict:
    """How many strategies with a tested edge on this symbol say BUY today."""
    if lab.now is None or lab.now.empty:
        return dict(buy=0, edge_buy=0, names=[])
    live = lab.now[lab.now.state.isin(["BUY (next open)", "STILL VALID"])]
    good = live[(live.avg_r > 0) & (live.n >= 5)]
    return dict(buy=len(live), edge_buy=len(good), names=list(good.strategy))


# ------------------------------------------------------------------------------------------------------
# Bundled real-data study (BACKTEST.md, v4.12)
# ------------------------------------------------------------------------------------------------------
STUDY = (("PORTAL", "tests/data/PORTAL_long_1d.csv", "crypto"), ("XAI", "tests/data/XAI_1d.csv", "crypto"),
         ("PIXEL", "tests/data/PIXEL_1d.csv", "crypto"))


def study(root: str = ".") -> pd.DataFrame:
    import os
    bench = pd.read_csv(os.path.join(root, "tests/data/BTC_close_1d.csv"))
    rows = []
    for sym, path, mkt in STUDY:
        lab = run(pd.read_csv(os.path.join(root, path)), sym, mkt, bench)
        for k, tr in lab.trades.items():
            if k == ADAPTIVE_A:
                continue
            for _, r in tr.iterrows():
                rows.append(dict(symbol=sym, key=k, oos=r.sig_i >= WARMUP + int((len(lab.x) - WARMUP) * IS_FRAC),
                                 **{c: r[c] for c in ("r", "ret", "grade", "regime")}))
    return pd.DataFrame(rows)


def study_table(tr: pd.DataFrame) -> pd.DataFrame:
    out = []
    for k in list(STRATEGIES) + [ADAPTIVE, ADAPTIVE_A]:
        t = tr[tr.key == k] if k != ADAPTIVE_A else tr[(tr.key == ADAPTIVE) & (tr.grade == "A")]
        a, o_, ga, gb = (stats(t), stats(t[t.oos]), stats(t[t.grade == "A"]), stats(t[t.grade == "B"]))
        per = t.groupby("symbol").r.mean() if len(t) else pd.Series(dtype=float)
        out.append(dict(strategy=NAMES[k], trades=a["n"], won=a["win"], avg_r=a["avg_r"], pf=a["pf"],
                        oos_trades=o_["n"], oos_r=o_["avg_r"], a_trades=ga["n"], a_r=ga["avg_r"],
                        b_trades=gb["n"], b_r=gb["avg_r"], coins_positive=f"{int((per > 0).sum())}/{per.size}"))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------------
def _fmt(v, f="{:+.2f}"):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def report(lab: Lab, cur: str = "$") -> str:
    lines = [f"Strategy Lab · {lab.symbol} ({lab.market}) · regime {lab.regime} · grade {lab.grade} · "
             f"{len(lab.x)} candles, walk-forward split {lab.split}"]
    if lab.table.empty:
        return "\n".join(lines + lab.notes)
    lines.append(f"{'Strategy':34s} {'n':>3s} {'won%':>5s} {'avgR':>6s} {'PF':>5s} {'IS R':>6s} {'OOS R':>6s}  verdict")
    for _, r in lab.table.iterrows():
        lines.append(f"{r.strategy[:34]:34s} {int(r.n):3d} {_fmt(r.win, '{:.0f}'):>5s} {_fmt(r.avg_r):>6s} "
                     f"{_fmt(r.pf, '{:.2f}'):>5s} {_fmt(r.is_r):>6s} {_fmt(r.oos_r):>6s}  {r.verdict}")
    live = lab.now[lab.now.state != "—"]
    lines.append("")
    lines.append("Today:" if len(live) else "Today: no strategy fires.")
    for _, r in live.iterrows():
        lines.append(f"  {r.state:18s} {r.strategy}: entry ~{r.entry:.6g}, stop {r.stop:.6g} ({r.stop_pct:.1f}%), "
                     + (f"T1 {r.t1:.6g}" if np.isfinite(r.t1) else "") + (f", T2 {r.t2:.6g}" if np.isfinite(r.t2) else "")
                     + f" ({r.exit})"
                     + f" · risk {r.risk_pct:.2f}% of account"
                     + ("" if r.fits_regime else " · ⚠ not this regime's tool"))
    c = consensus(lab)
    lines.append(f"Consensus: {c['buy']} strateg{'y says' if c['buy'] == 1 else 'ies say'} BUY, {c['edge_buy']} of them "
                 "with a tested edge here.")
    return "\n".join(lines + [""] + lab.notes)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Mizan Strategy Lab: 9 strategies + regime router, one simulator.")
    ap.add_argument("symbol", nargs="?", default="")
    ap.add_argument("--market", default="crypto", choices=["crypto", "psx"])
    ap.add_argument("--csv", help="daily OHLCV csv (date,open,high,low,close[,volume])")
    ap.add_argument("--bench", help="benchmark csv (date,close), e.g. BTC")
    ap.add_argument("--account", type=float, default=1000.0)
    ap.add_argument("--risk", type=float, default=1.0, help="max risk per trade, %% of the account")
    ap.add_argument("--study", action="store_true", help="run the bundled real-data study")
    a = ap.parse_args(argv)
    if a.study:
        t = study_table(study())
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(t.round(2).to_string(index=False))
        return
    if a.csv:
        df = pd.read_csv(a.csv)
        bench = pd.read_csv(a.bench) if a.bench else None
    else:
        if not a.symbol:
            ap.error("give a symbol or --csv")
        import data
        if a.market == "crypto":
            df, bench = data.crypto_history(data.crypto_base(a.symbol), 2), data.crypto_benchmark(2)
        else:
            df, bench = data.psx_history(a.symbol, 2), None
    print(report(run(df, a.symbol or a.csv, a.market, bench, a.account, a.risk)))


if __name__ == "__main__":
    sys.exit(main())
