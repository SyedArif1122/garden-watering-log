"""Mizan Pro analysis: the full toolkit professional traders use, on one symbol.

What it produces (everything long-only and Shariah-friendly: no shorts, no leverage)
    * 30+ indicators: EMA/SMA ribbon, Hull MA, VWMA, Ichimoku, Supertrend, Parabolic SAR, ADX/DMI,
      MACD, RSI 14 and RSI 2, Stochastic, Stoch RSI, Williams %R, CCI, MFI, Awesome Oscillator,
      Ultimate Oscillator, ROC, ATR, Bollinger, Keltner, TTM squeeze, Donchian, OBV, CMF, Heikin Ashi.
    * A technical rating (moving averages + oscillators, each votes BUY / NEUTRAL / SELL), the same idea
      as the "technical rating" gauges on trading terminals.
    * Multi-timeframe trend: daily, weekly, monthly (+ 4h / 1h for crypto when intraday data is given).
    * Key levels: classic / Fibonacci / Camarilla pivots, Fibonacci retracements and extensions of the
      last swing, volume profile (POC, value-area high/low), swing support/resistance, and CONFLUENCE
      ZONES where several of these agree.
    * Seven trade setups traders actually use, each with an exact entry rule, stop-loss, three targets,
      reward:risk after costs AND a replay of that exact rule on this symbol's own history (how often
      target 1 came before the stop, average result in R, profit factor). The best one that is active
      now is the "best setup".
    * Stop-loss menu (ATR, swing, chandelier, supertrend, Kijun, SAR, pivot, value area) with one
      recommended stop, entry menu (aggressive / pullback / confirmation), and an exit plan for holders.

Honesty rules
    * Replays act on the NEXT bar (no look-ahead), pay costs both ways, and count a bar that touched
      both stop and target as a LOSS (a daily candle can't show which came first).
    * Fewer than 15 past cases = "too few to judge": the setup is shown, but never called validated.
    * Nothing here is a prediction. It is a plan with a defined risk.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import guards
import psxguard

MIN_BARS = 60
MIN_CASES = 15
HOLD_BARS = {"psx": 15, "crypto": 10}


# ============================================================================
# Small helpers
# ============================================================================
def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _ok(*xs) -> bool:
    return all(np.isfinite(_f(x)) for x in xs)


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _wma(s: pd.Series, n: int) -> pd.Series:
    n = max(1, int(n))
    w = np.arange(1, n + 1, dtype=float)
    vals = s.to_numpy(float)
    out = np.full(len(vals), np.nan)
    if len(vals) >= n:
        conv = np.convolve(np.nan_to_num(vals), w[::-1], mode="valid") / w.sum()
        out[n - 1:] = conv
        bad = pd.Series(np.isnan(vals)).rolling(n).max().to_numpy() > 0
        out[bad] = np.nan
    return pd.Series(out, index=s.index)


def tick_round(x: float, ref: float) -> float:
    """Round a price sensibly for its size (PSX ticks are 0.01; crypto can be tiny)."""
    if not _ok(x):
        return np.nan
    a = abs(ref) if _ok(ref) and ref else abs(x)
    dp = 2 if a >= 1 else 4 if a >= 0.01 else 8
    return round(float(x), dp)


# ============================================================================
# Indicators
# ============================================================================
def compute(df: pd.DataFrame) -> pd.DataFrame:
    """Every indicator used by the rating and the setups, on any OHLCV frame (daily or intraday)."""
    d = df[["date", "open", "high", "low", "close", "volume"]].copy()
    d["date"] = pd.to_datetime(d["date"])
    try:
        d["date"] = d["date"].dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d = d.dropna(subset=["close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    for c in ("open", "high", "low"):
        d[c] = d[c].fillna(d.close)
    d["high"] = d[["high", "open", "close"]].max(axis=1)
    d["low"] = d[["low", "open", "close"]].min(axis=1)
    d["volume"] = d.volume.fillna(0)
    o, h, l, c, v = d.open, d.high, d.low, d.close, d.volume
    n = len(d)

    # Moving averages
    for k in (9, 21, 50, 100, 200):
        d[f"ema{k}"] = c.ewm(span=k, adjust=False, min_periods=k).mean()
    for k in (10, 20, 30, 50, 100, 200):
        d[f"sma{k}"] = c.rolling(k).mean()
    d["hma9"] = _wma(2 * _wma(c, 4) - _wma(c, 9), 3)
    d["vwma20"] = (c * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)

    # ATR, ranges
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    d["tr"] = tr
    d["atr"] = _wilder(tr, 14).fillna(tr.expanding(min_periods=3).mean())
    d["atr_pct"] = d.atr / c * 100

    # RSI 14 / RSI 2
    delta = c.diff()
    for k in (14, 2):
        g = _wilder(delta.clip(lower=0), k)
        ls = _wilder(-delta.clip(upper=0), k)
        r = 100 - 100 / (1 + g / ls.replace(0, np.nan))
        d[f"rsi{k}"] = r.where(ls != 0, 100).where(g.notna())

    # MACD
    d["macd"] = c.ewm(span=12, adjust=False, min_periods=12).mean() - c.ewm(span=26, adjust=False, min_periods=26).mean()
    d["macd_sig"] = d.macd.ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_hist"] = d.macd - d.macd_sig

    # Stochastic 14,3,3 ; Stoch RSI ; Williams %R
    ll14, hh14 = l.rolling(14).min(), h.rolling(14).max()
    k_raw = (c - ll14) / (hh14 - ll14).replace(0, np.nan) * 100
    d["stoch_k"] = k_raw.rolling(3).mean()
    d["stoch_d"] = d.stoch_k.rolling(3).mean()
    r14 = d.rsi14
    srsi = (r14 - r14.rolling(14).min()) / (r14.rolling(14).max() - r14.rolling(14).min()).replace(0, np.nan) * 100
    d["stochrsi_k"] = srsi.rolling(3).mean()
    d["stochrsi_d"] = d.stochrsi_k.rolling(3).mean()
    d["willr"] = (hh14 - c) / (hh14 - ll14).replace(0, np.nan) * -100

    # CCI 20, MFI 14, ROC, Momentum, AO, UO
    tp = (h + l + c) / 3
    tpa = tp.to_numpy(float)
    md = pd.Series(np.nan, index=d.index)
    if n >= 20:
        win = np.lib.stride_tricks.sliding_window_view(tpa, 20)
        md.iloc[19:] = np.abs(win - win.mean(axis=1, keepdims=True)).mean(axis=1)
    d["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * md.replace(0, np.nan))
    mf = tp * v
    pos = mf.where(tp > tp.shift(1), 0.0).rolling(14).sum()
    neg = mf.where(tp < tp.shift(1), 0.0).rolling(14).sum()
    d["mfi"] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    d["mfi"] = d.mfi.where(neg != 0, 100).where(pos.notna())
    d["roc"] = c.pct_change(12) * 100
    d["mom"] = c - c.shift(10)
    mid = (h + l) / 2
    d["ao"] = mid.rolling(5).mean() - mid.rolling(34).mean()
    bp = c - pd.concat([l, prev], axis=1).min(axis=1)
    tr_uo = pd.concat([h, prev], axis=1).max(axis=1) - pd.concat([l, prev], axis=1).min(axis=1)
    avg = lambda k: bp.rolling(k).sum() / tr_uo.rolling(k).sum().replace(0, np.nan)  # noqa: E731
    d["uo"] = 100 * (4 * avg(7) + 2 * avg(14) + avg(28)) / 7
    d["bbp"] = h - d.ema21 + (l - d.ema21)            # Elder bull + bear power (EMA 13 ≈ 21 here)

    # ADX / DMI
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    atr14 = _wilder(tr, 14).replace(0, np.nan)
    d["pdi"] = 100 * _wilder(pdm, 14) / atr14
    d["mdi"] = 100 * _wilder(mdm, 14) / atr14
    dx = 100 * (d.pdi - d.mdi).abs() / (d.pdi + d.mdi).replace(0, np.nan)
    d["adx"] = _wilder(dx, 14)

    # Bollinger, Keltner, squeeze, Donchian
    m20, sd20 = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d["bb_mid"], d["bb_up"], d["bb_lo"] = m20, m20 + 2 * sd20, m20 - 2 * sd20
    d["bb_pct"] = (c - d.bb_lo) / (d.bb_up - d.bb_lo).replace(0, np.nan)
    e20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    d["kc_mid"], d["kc_up"], d["kc_lo"] = e20, e20 + 1.5 * d.atr, e20 - 1.5 * d.atr
    d["squeeze_on"] = (d.bb_up < d.kc_up) & (d.bb_lo > d.kc_lo)
    hh20, ll20 = h.rolling(20).max(), l.rolling(20).min()
    d["sqz_mom"] = c - ((hh20 + ll20) / 2 + m20) / 2
    d["dc_hi20"], d["dc_lo20"] = hh20.shift(1), ll20.shift(1)
    d["dc_hi55"], d["dc_lo55"] = h.rolling(55, min_periods=30).max().shift(1), l.rolling(55, min_periods=30).min().shift(1)

    # Ichimoku 9/26/52 (cloud values that apply TODAY are the spans projected 26 bars ago)
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = (tenkan + kijun) / 2
    span_b = (h.rolling(52).max() + l.rolling(52).min()) / 2
    d["tenkan"], d["kijun"] = tenkan, kijun
    d["cloud_a"], d["cloud_b"] = span_a.shift(26), span_b.shift(26)
    d["cloud_top"] = d[["cloud_a", "cloud_b"]].max(axis=1, skipna=False)
    d["cloud_bot"] = d[["cloud_a", "cloud_b"]].min(axis=1, skipna=False)
    d["chikou_ok"] = c > c.shift(26)
    d["span_a_fwd"], d["span_b_fwd"] = span_a, span_b          # for drawing the future cloud

    # Supertrend 10/3 and Parabolic SAR
    d["st_line"], d["st_dir"] = _supertrend(h.to_numpy(), l.to_numpy(), c.to_numpy(), _wilder(tr, 10).to_numpy())
    d["psar"], d["psar_up"] = _psar(h.to_numpy(), l.to_numpy())

    # Volume & money flow
    d["vol_avg20"] = v.rolling(20, min_periods=5).mean().shift(1)
    d["rvol"] = v / d.vol_avg20.replace(0, np.nan)
    d["obv"] = (np.sign(delta).fillna(0) * v).cumsum()
    d["obv_ema"] = d.obv.ewm(span=20, adjust=False).mean()
    rng = (h - l).replace(0, np.nan)
    d["cmf"] = ((((c - l) - (h - c)) / rng).fillna(0) * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    d["traded_value"] = (c * v).rolling(20, min_periods=5).mean()

    # Heikin Ashi trend
    ha_c = (o + h + l + c) / 4
    ha_o = np.empty(n)
    if n:
        ha_o[0] = (o.iloc[0] + c.iloc[0]) / 2
        hc = ha_c.to_numpy()
        for i in range(1, n):
            ha_o[i] = (ha_o[i - 1] + hc[i - 1]) / 2
    d["ha_bull"] = ha_c.to_numpy() > ha_o

    # Structure
    d["swing_lo5"] = l.rolling(5, min_periods=3).min()
    d["swing_lo10"] = l.rolling(10, min_periods=3).min()
    d["chandelier"] = h.rolling(22, min_periods=5).max() - 3 * d.atr
    d["hi_52w"] = h.rolling(252 if n > 300 else max(60, n // 2), min_periods=40).max()
    d["lo_52w"] = l.rolling(252 if n > 300 else max(60, n // 2), min_periods=40).min()
    d["chg_pct"] = c.pct_change() * 100
    return d


def _supertrend(h, l, c, atr, mult=3.0):
    n = len(c)
    line, dirn = np.full(n, np.nan), np.zeros(n)
    hl2 = (h + l) / 2
    up_b, lo_b = hl2 + mult * atr, hl2 - mult * atr
    fu, fl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(fu[i - 1]):
            fu[i], fl[i], dirn[i] = up_b[i], lo_b[i], 1
        else:
            fu[i] = up_b[i] if (up_b[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lo_b[i] if (lo_b[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
            if dirn[i - 1] >= 0:
                dirn[i] = -1 if c[i] < fl[i] else 1
            else:
                dirn[i] = 1 if c[i] > fu[i] else -1
        line[i] = fl[i] if dirn[i] > 0 else fu[i]
    return line, dirn


def _psar(h, l, step=0.02, mx=0.2):
    n = len(h)
    sar, up = np.full(n, np.nan), np.zeros(n, bool)
    if n < 3:
        return sar, up
    bull, af, ep, s = True, step, h[0], l[0]
    for i in range(1, n):
        s = s + af * (ep - s)
        if bull:
            s = min(s, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < s:
                bull, s, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, mx)
        else:
            s = max(s, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > s:
                bull, s, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, mx)
        sar[i], up[i] = s, bull
    return sar, up


# ============================================================================
# Technical rating
# ============================================================================
@dataclass
class Rating:
    value: float                      # -1 .. +1
    label: str                        # Strong sell .. Strong buy
    buy: int
    neutral: int
    sell: int
    rows: list = field(default_factory=list)   # (indicator, value text, BUY/NEUTRAL/SELL)


def _label(v: float) -> str:
    if not np.isfinite(v):
        return "Not enough data"
    return ("Strong buy" if v > 0.5 else "Buy" if v > 0.1 else "Strong sell" if v < -0.5
            else "Sell" if v < -0.1 else "Neutral")


def _vote(rows, name, val, act):
    rows.append((name, val, act))


def _fmt(x, dp=2):
    return "—" if not _ok(x) else f"{x:,.{dp}f}"


def rate_ma(d: pd.DataFrame, i: int = -1) -> Rating:
    r = d.iloc[i]
    c = r.close
    rows: list = []
    for col, name in [("ema9", "EMA 9"), ("ema21", "EMA 21"), ("ema50", "EMA 50"), ("ema100", "EMA 100"),
                      ("ema200", "EMA 200"), ("sma10", "SMA 10"), ("sma20", "SMA 20"), ("sma30", "SMA 30"),
                      ("sma50", "SMA 50"), ("sma100", "SMA 100"), ("sma200", "SMA 200"), ("hma9", "Hull MA 9"),
                      ("vwma20", "VWMA 20"), ("kijun", "Ichimoku base line")]:
        v = r[col]
        if _ok(v):
            _vote(rows, name, _fmt(v, 4 if c < 1 else 2), "BUY" if c > v else "SELL" if c < v else "NEUTRAL")
    if _ok(r.cloud_top, r.cloud_bot, r.tenkan, r.kijun):
        act = ("BUY" if c > r.cloud_top and r.tenkan > r.kijun else
               "SELL" if c < r.cloud_bot and r.tenkan < r.kijun else "NEUTRAL")
        _vote(rows, "Ichimoku cloud", "above" if c > r.cloud_top else "below" if c < r.cloud_bot else "inside", act)
    if _ok(r.st_line):
        _vote(rows, "Supertrend 10/3", _fmt(r.st_line, 4 if c < 1 else 2), "BUY" if r.st_dir > 0 else "SELL")
    if _ok(r.psar):
        _vote(rows, "Parabolic SAR", _fmt(r.psar, 4 if c < 1 else 2), "BUY" if r.psar_up else "SELL")
    return _summary(rows)


def rate_osc(d: pd.DataFrame, i: int = -1) -> Rating:
    r, p = d.iloc[i], d.iloc[i - 1] if len(d) > 1 else d.iloc[i]
    rows: list = []
    if _ok(r.rsi14, p.rsi14):
        a = "BUY" if r.rsi14 < 30 and r.rsi14 > p.rsi14 else "SELL" if r.rsi14 > 70 and r.rsi14 < p.rsi14 else "NEUTRAL"
        _vote(rows, "RSI 14", _fmt(r.rsi14, 1), a)
    if _ok(r.stoch_k, r.stoch_d):
        a = ("BUY" if r.stoch_k < 20 and r.stoch_k > r.stoch_d else
             "SELL" if r.stoch_k > 80 and r.stoch_k < r.stoch_d else "NEUTRAL")
        _vote(rows, "Stochastic 14,3,3", f"{r.stoch_k:.1f} / {r.stoch_d:.1f}", a)
    if _ok(r.cci, p.cci):
        a = "BUY" if r.cci < -100 and r.cci > p.cci else "SELL" if r.cci > 100 and r.cci < p.cci else "NEUTRAL"
        _vote(rows, "CCI 20", _fmt(r.cci, 0), a)
    if _ok(r.adx, r.pdi, r.mdi, p.adx):
        a = ("BUY" if r.adx > 20 and r.pdi > r.mdi and r.adx > p.adx else
             "SELL" if r.adx > 20 and r.mdi > r.pdi and r.adx > p.adx else "NEUTRAL")
        _vote(rows, "ADX 14 (+DI/−DI)", f"{r.adx:.0f} ({r.pdi:.0f}/{r.mdi:.0f})", a)
    if _ok(r.ao, p.ao):
        a = "BUY" if r.ao > 0 and r.ao > p.ao else "SELL" if r.ao < 0 and r.ao < p.ao else "NEUTRAL"
        _vote(rows, "Awesome oscillator", _fmt(r.ao, 4), a)
    if _ok(r.mom, p.mom):
        _vote(rows, "Momentum 10", _fmt(r.mom, 4), "BUY" if r.mom > p.mom else "SELL" if r.mom < p.mom else "NEUTRAL")
    if _ok(r.macd, r.macd_sig):
        _vote(rows, "MACD 12/26/9", f"{r.macd:.4g} / {r.macd_sig:.4g}",
              "BUY" if r.macd > r.macd_sig else "SELL" if r.macd < r.macd_sig else "NEUTRAL")
    if _ok(r.stochrsi_k, r.stochrsi_d):
        a = ("BUY" if r.stochrsi_k < 20 and r.stochrsi_k > r.stochrsi_d else
             "SELL" if r.stochrsi_k > 80 and r.stochrsi_k < r.stochrsi_d else "NEUTRAL")
        _vote(rows, "Stoch RSI 3,3,14,14", f"{r.stochrsi_k:.1f}", a)
    if _ok(r.willr, p.willr):
        a = "BUY" if r.willr < -80 and r.willr > p.willr else "SELL" if r.willr > -20 and r.willr < p.willr else "NEUTRAL"
        _vote(rows, "Williams %R 14", _fmt(r.willr, 1), a)
    if _ok(r.bbp, p.bbp, r.ema21, p.ema21):
        a = ("BUY" if r.ema21 > p.ema21 and r.bbp < 0 and r.bbp > p.bbp else
             "SELL" if r.ema21 < p.ema21 and r.bbp > 0 and r.bbp < p.bbp else "NEUTRAL")
        _vote(rows, "Bull/bear power", _fmt(r.bbp, 4), a)
    if _ok(r.uo):
        _vote(rows, "Ultimate oscillator", _fmt(r.uo, 1), "BUY" if r.uo > 70 else "SELL" if r.uo < 30 else "NEUTRAL")
    if _ok(r.mfi):
        _vote(rows, "Money flow index 14", _fmt(r.mfi, 1), "BUY" if r.mfi < 20 else "SELL" if r.mfi > 80 else "NEUTRAL")
    if _ok(r.cmf):
        _vote(rows, "Chaikin money flow 20", f"{r.cmf:+.3f}", "BUY" if r.cmf > 0.05 else "SELL" if r.cmf < -0.05 else "NEUTRAL")
    if _ok(r.obv, r.obv_ema):
        _vote(rows, "OBV vs its 20 EMA", "above" if r.obv > r.obv_ema else "below",
              "BUY" if r.obv > r.obv_ema else "SELL")
    return _summary(rows)


def _summary(rows) -> Rating:
    b = sum(1 for x in rows if x[2] == "BUY")
    s = sum(1 for x in rows if x[2] == "SELL")
    nn = len(rows) - b - s
    v = (b - s) / len(rows) if rows else np.nan
    return Rating(v, _label(v), b, nn, s, rows)


def rating(d: pd.DataFrame, i: int = -1) -> tuple[Rating, Rating, Rating]:
    """(overall, moving averages, oscillators). Overall = average of the two group values."""
    ma, osc = rate_ma(d, i), rate_osc(d, i)
    vals = [x.value for x in (ma, osc) if np.isfinite(x.value)]
    v = float(np.mean(vals)) if vals else np.nan
    allr = ma.rows + osc.rows
    return Rating(v, _label(v), ma.buy + osc.buy, ma.neutral + osc.neutral, ma.sell + osc.sell, allr), ma, osc


# ============================================================================
# Multi-timeframe
# ============================================================================
def resample(d: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = d.set_index("date")[["open", "high", "low", "close", "volume"]]
    out = x.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out.dropna(subset=["close"]).reset_index()


@dataclass
class TF:
    name: str
    bars: int
    rating: float
    label: str
    trend: str           # Up / Down / Sideways
    detail: str


def _trend(r) -> tuple[str, str]:
    bits, up, dn = [], 0, 0
    if _ok(r.ema21, r.ema50):
        if r.close > r.ema21 > r.ema50:
            up += 1; bits.append("price > EMA21 > EMA50")
        elif r.close < r.ema21 < r.ema50:
            dn += 1; bits.append("price < EMA21 < EMA50")
    if _ok(r.st_line):
        up += r.st_dir > 0; dn += r.st_dir < 0
        bits.append("supertrend " + ("up" if r.st_dir > 0 else "down"))
    if _ok(r.macd, r.macd_sig):
        up += r.macd > r.macd_sig; dn += r.macd < r.macd_sig
    if _ok(r.adx) and r.adx < 18:
        bits.append(f"ADX {r.adx:.0f} (weak trend)")
        return "Sideways", ", ".join(bits)
    return ("Up" if up >= 2 and up > dn else "Down" if dn >= 2 and dn > up else "Sideways"), ", ".join(bits)


def mtf(d_daily: pd.DataFrame, market: str = "psx", intraday: dict | None = None) -> list[TF]:
    frames = []
    for name, fr in (intraday or {}).items():
        if fr is not None and len(fr) >= MIN_BARS:
            frames.append((name, compute(fr)))
    frames.append(("Daily", d_daily))
    wk = "W-FRI" if market == "psx" else "W-SUN"
    for name, rule in (("Weekly", wk), ("Monthly", "ME")):
        try:
            r = resample(d_daily, rule)
            if len(r) >= 20:
                frames.append((name, compute(r)))
        except Exception:
            continue
    out = []
    for name, fr in frames:
        ov, _, _ = rating(fr)
        t, why = _trend(fr.iloc[-1])
        out.append(TF(name, len(fr), ov.value, ov.label, t, why))
    return out


# ============================================================================
# Levels
# ============================================================================
def pivots(h: float, l: float, c: float) -> dict:
    p = (h + l + c) / 3
    rng = h - l
    return {
        "Classic": dict(R3=h + 2 * (p - l), R2=p + rng, R1=2 * p - l, P=p, S1=2 * p - h, S2=p - rng, S3=l - 2 * (h - p)),
        "Fibonacci": dict(R3=p + rng, R2=p + 0.618 * rng, R1=p + 0.382 * rng, P=p, S1=p - 0.382 * rng,
                          S2=p - 0.618 * rng, S3=p - rng),
        "Camarilla": dict(R4=c + rng * 1.1 / 2, R3=c + rng * 1.1 / 4, R2=c + rng * 1.1 / 6, R1=c + rng * 1.1 / 12,
                          S1=c - rng * 1.1 / 12, S2=c - rng * 1.1 / 6, S3=c - rng * 1.1 / 4, S4=c - rng * 1.1 / 2),
    }


def fib_levels(d: pd.DataFrame, lookback: int = 120) -> dict:
    x = d.tail(lookback)
    if len(x) < 20:
        return {}
    i_hi, i_lo = x.high.idxmax(), x.low.idxmin()
    hi, lo = float(x.high.max()), float(x.low.min())
    rng = hi - lo
    if rng <= 0:
        return {}
    up = i_lo < i_hi                       # swing went low -> high: retracements are supports
    lv = {}
    for r in (0.236, 0.382, 0.5, 0.618, 0.786):
        lv[f"{r:.3f}".rstrip("0").rstrip(".")] = hi - r * rng if up else lo + r * rng
    ext = {f"Ext {e}": (lo + e * rng if up else hi - e * rng) for e in (1.272, 1.618)}
    return dict(direction="up" if up else "down", high=hi, low=lo, retrace=lv, ext=ext,
                high_date=d.date[i_hi], low_date=d.date[i_lo])


def volume_profile(d: pd.DataFrame, lookback: int = 120, bins: int = 40) -> dict:
    x = d.tail(lookback)
    lo, hi = float(x.low.min()), float(x.high.max())
    if not (hi > lo) or x.volume.sum() <= 0:
        return {}
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for bl, bh, bv in zip(x.low.to_numpy(), x.high.to_numpy(), x.volume.to_numpy()):
        if bv <= 0:
            continue
        if bh <= bl:
            j = min(bins - 1, max(0, int((bl - lo) / (hi - lo) * bins)))
            vol[j] += bv
            continue
        ov = np.clip(np.minimum(edges[1:], bh) - np.maximum(edges[:-1], bl), 0, None)
        if ov.sum() > 0:
            vol += bv * ov / ov.sum()
    mids = (edges[:-1] + edges[1:]) / 2
    poc_i = int(vol.argmax())
    tot, inside = vol.sum(), vol[poc_i]
    a, b = poc_i, poc_i
    while inside < 0.7 * tot and (a > 0 or b < bins - 1):
        left = vol[a - 1] if a > 0 else -1
        right = vol[b + 1] if b < bins - 1 else -1
        if right >= left:
            b += 1; inside += vol[b]
        else:
            a -= 1; inside += vol[a]
    return dict(poc=float(mids[poc_i]), vah=float(edges[b + 1]), val=float(edges[a]), mids=mids, vol=vol,
                lookback=len(x))


def swing_levels(d: pd.DataFrame, k: int = 3, lookback: int = 250) -> list[dict]:
    x = d.tail(lookback).reset_index(drop=True)
    if len(x) < 2 * k + 5:
        return []
    h, l = x.high.to_numpy(), x.low.to_numpy()
    atr = _f(x.atr.iloc[-1], (h.max() - l.min()) / 50)
    pts = []
    for i in range(k, len(x) - k):
        if h[i] == h[i - k:i + k + 1].max():
            pts.append(h[i])
        if l[i] == l[i - k:i + k + 1].min():
            pts.append(l[i])
    pts.sort()
    clusters: list[list[float]] = []
    for p in pts:
        if clusters and p - clusters[-1][-1] <= 0.5 * atr:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    c = float(x.close.iloc[-1])
    out = [dict(price=float(np.mean(g)), touches=len(g), kind="support" if np.mean(g) < c else "resistance")
           for g in clusters if len(g) >= 2]
    return sorted(out, key=lambda z: abs(z["price"] - c))[:12]


@dataclass
class Zone:
    low: float
    high: float
    mid: float
    kind: str               # support / resistance
    score: int
    members: list


def confluence(d: pd.DataFrame, piv: dict, fib: dict, vp: dict, swings: list[dict]) -> list[Zone]:
    """Cluster every level within 0.4 ATR. A zone where several independent tools agree is stronger."""
    r = d.iloc[-1]
    c, atr = float(r.close), _f(r.atr, float(r.close) * 0.02)
    cand: list[tuple[float, str]] = []
    for name in ("ema21", "ema50", "ema200", "kijun", "bb_mid", "bb_up", "bb_lo", "dc_hi20", "dc_lo20",
                 "hi_52w", "lo_52w", "cloud_top", "cloud_bot"):
        if _ok(r[name]):
            cand.append((float(r[name]), {"ema21": "EMA 21", "ema50": "EMA 50", "ema200": "EMA 200", "kijun": "Kijun",
                                          "bb_mid": "BB mid", "bb_up": "BB upper", "bb_lo": "BB lower",
                                          "dc_hi20": "20-bar high", "dc_lo20": "20-bar low", "hi_52w": "52-wk high",
                                          "lo_52w": "52-wk low", "cloud_top": "Cloud top",
                                          "cloud_bot": "Cloud bottom"}[name]))
    for k_, v_ in piv.get("Classic", {}).items():
        cand.append((v_, f"Pivot {k_}"))
    for k_, v_ in (fib.get("retrace") or {}).items():
        cand.append((v_, f"Fib {k_}"))
    for k_ in ("poc", "vah", "val"):
        if k_ in vp:
            cand.append((vp[k_], {"poc": "Volume POC", "vah": "Value-area high", "val": "Value-area low"}[k_]))
    for s in swings:
        cand.append((s["price"], f"Swing {s['kind'][:3]} ×{s['touches']}"))
    cand = sorted((p, n) for p, n in cand if _ok(p) and 0.6 * c <= p <= 1.5 * c)
    zones: list[list[tuple[float, str]]] = []
    for p, nme in cand:
        if zones and p - zones[-1][0][0] <= 0.4 * atr:
            zones[-1].append((p, nme))
        else:
            zones.append([(p, nme)])
    out = []
    for g in zones:
        ps = [p for p, _ in g]
        mid = float(np.mean(ps))
        names = sorted({n for _, n in g})
        sc = len(names) + sum(min(3, int(n.split("×")[-1]) - 1) for n in names if "×" in n)   # touches add ≤3
        out.append(Zone(min(ps), max(ps), mid, "support" if mid < c else "resistance", sc, names))
    return out


# ============================================================================
# Setups (entry, stop, targets) and their replay on history
# ============================================================================
@dataclass
class Stats:
    n: int = 0
    win: float = np.nan          # % target 1 before stop
    stop_rate: float = np.nan    # % stopped out
    avg_r: float = np.nan        # average result in R after costs
    avg_pct: float = np.nan      # average result in % after costs
    pf: float = np.nan           # profit factor
    breakeven: float = np.nan    # win % needed at this payoff
    recent_r: float = np.nan     # average R of the most recent third
    avg_bars: float = np.nan
    verdict: str = "Too few past cases"
    tone: str = "wait"


@dataclass
class Setup:
    key: str
    name: str
    family: str                  # Trend / Breakout / Mean reversion / Momentum / Reversal
    status: str                  # ACTIVE / FORMING / OFF
    why: str
    entry_type: str              # "Buy stop" / "Limit" / "At close"
    entry: float
    stop: float
    stop_basis: str
    t1: float
    t2: float
    t3: float
    rr1: float                   # reward:risk to T1 after costs
    rr2: float
    risk_pct: float
    hold_bars: int
    exit_rule: str
    stats: Stats = field(default_factory=Stats)
    score: float = 0.0


def _bounded_stop(entry, raw_stop, atr, lo=1.0, hi=3.0):
    """Keep a structural stop between 1 and 3 ATR below entry (inside 1 ATR = noise; beyond 3 = too far)."""
    if not _ok(raw_stop) or raw_stop >= entry:
        return entry - 2 * atr
    dist = entry - raw_stop
    return entry - min(max(dist, lo * atr), hi * atr)


def _rr(entry, stop, tgt, cost):
    if not _ok(entry, stop, tgt) or entry <= stop:
        return np.nan
    return ((tgt - entry) - cost * (entry + tgt)) / ((entry - stop) + cost * (entry + stop))


# v4.6 fake-breakout defences (switches; the back-tested choice is set in BACKTEST.md / below)
BO_KEYS = ("breakout", "trend50")          # setups that buy a breakout above a known level
BO_QUALITY = False      # breakout day must close strong, clearly above the level, on volume
BO_CONFIRM = False      # buy only if the NEXT day trades above the breakout day's high (buy-stop)
QUALITY = dict(clv=0.6, margin_atr=0.2, rvol=1.3)
BO_MAX_EXT = None       # "don't chase": skip breakouts closing more than this many ATR above the 21 EMA
PUMP_GUARD = False      # v4.7 switch: True = no setup fires during a pump hangover (v4.9.1 default: off, warn only)
DIP_KEYS = ("meanrev", "reversal")   # setups that buy a dip toward the base (they don't chase a spike)
PSX_TRAPS = True        # v4.14 (psxguard.py, the ANL case): on PSX no setup fires on a lock close, in a spike
                        # hangover, on a spike-and-fade share, after a failed breakout or on a thin normal day


def breakout_level(d: pd.DataFrame, key: str) -> np.ndarray | None:
    """The level a breakout setup broke (old range high), per bar; None for other setups."""
    if key == "breakout":
        return d.dc_hi20.to_numpy(float)
    if key == "trend50":
        return d.high.rolling(50).max().shift(1).to_numpy(float)
    return None


def breakout_quality(d: pd.DataFrame, level) -> pd.Series:
    """True where a breakout candle looks REAL: close in the top 40% of the day's range (no big upper wick),
    at least 0.2 ATR above the level (not a 1-tick poke), volume at least 1.3x normal."""
    lv = pd.Series(level, index=d.index)
    rng = (d.high - d.low).replace(0, np.nan)
    clv = (d.close - d.low) / rng
    margin = (d.close - lv) / d.atr
    return (clv >= QUALITY["clv"]) & (margin >= QUALITY["margin_atr"]) & (d.rvol >= QUALITY["rvol"])


def _conditions(d: pd.DataFrame) -> dict:
    """Historical boolean series for each setup (computed on bar i, acted on at bar i+1)."""
    c, h, l = d.close, d.high, d.low
    e21, e50, e200 = d.ema21, d.ema50, d.ema200
    trend_ref = e200.fillna(e50)
    uptrend = (c > trend_ref) & (e50 > e50.shift(5))
    sq_prev = d.squeeze_on.shift(1).fillna(False).astype(bool)
    sq_run = d.squeeze_on.astype(int).rolling(5).sum().shift(1) >= 4
    st_flip = (d.st_dir > 0) & (pd.Series(d.st_dir).shift(1) < 0)
    st_recent = st_flip.astype(int).rolling(2, min_periods=1).max().astype(bool)
    cross_cloud = (c > d.cloud_top) & (c.shift(1) <= d.cloud_top.shift(1))
    bull_engulf = (c > d.open) & (c.shift(1) < d.open.shift(1)) & (c >= d.open.shift(1)) & (d.open <= c.shift(1))
    hammer_body = (c - d.open).abs()
    hammer = ((pd.concat([c, d.open], axis=1).min(axis=1) - l) >= 2 * hammer_body) & \
             ((h - pd.concat([c, d.open], axis=1).max(axis=1)) <= hammer_body) & (hammer_body > 0)
    out = {
        "pullback": uptrend & (l <= e21 * 1.005) & (c > e21) & d.rsi14.between(38, 62) & (c > d.open),
        "breakout": (c > d.dc_hi20) & (d.rvol >= 1.5) & (d.adx >= 18) & (c > trend_ref),
        "squeeze": sq_run & ~d.squeeze_on & sq_prev & (d.sqz_mom > 0) & (d.sqz_mom > d.sqz_mom.shift(1)),
        "meanrev": (c > d.sma200.fillna(d.sma100)) & ((d.rsi2 < 10) | (c < d.bb_lo)),
        "momentum": st_recent & (d.macd > d.macd_sig) & (c > e50) & (d.adx >= 15),
        "ichimoku": cross_cloud & (d.tenkan > d.kijun) & d.chikou_ok.fillna(False),
        "reversal": (c.shift(1) < d.bb_lo.shift(1) * 1.01) & (d.rsi14.shift(1) < 35) & (bull_engulf | hammer) &
                    (d.rsi14 > d.rsi14.shift(1)),
        # v4.5: classic trend-following breakout (back-tested on real Binance data 2018-2026, see BACKTEST.md)
        "trend50": (c > h.rolling(50).max().shift(1)) & (c > trend_ref),
    }
    if BO_QUALITY:
        for k in BO_KEYS:
            out[k] = out[k] & breakout_quality(d, breakout_level(d, k))
    if BO_MAX_EXT:
        not_stretched = ((c - e21) / d.atr) <= BO_MAX_EXT
        for k in BO_KEYS:
            out[k] = out[k] & not_stretched
    if PUMP_GUARD:                                # v4.7: no buys in a pump's hangover (guards.py, the PORTAL case)
        ok = ~guards.frame(d).pump_block
        for k in out:
            out[k] = out[k] & ok
    return out


def _plan_arrays(d: pd.DataFrame, key: str) -> tuple[np.ndarray, ...]:
    """Entry trigger, stop and target-1 arrays for every bar, using the same rule as today's plan."""
    h, l, c = d.high.to_numpy(), d.low.to_numpy(), d.close.to_numpy()
    atr = d.atr.to_numpy()
    n = len(d)
    entry = h + 0.05 * atr                        # default: buy stop just above the signal bar's high
    etype = "stop"
    if key == "pullback":
        raw = np.fmin(d.swing_lo5.to_numpy(), d.ema50.to_numpy()) - 0.25 * atr
    elif key == "breakout":
        entry = c.copy()                          # at the close of the breakout bar (next open)
        etype = "close"
        raw = d.dc_hi20.to_numpy() - 1.0 * atr
    elif key == "squeeze":
        raw = d.kc_mid.to_numpy() - 0.5 * atr
    elif key == "meanrev":
        entry = c.copy()
        etype = "close"
        raw = c - 1.5 * atr
    elif key == "momentum":
        raw = d.st_line.to_numpy()
    elif key == "ichimoku":
        raw = np.fmin(d.kijun.to_numpy(), d.cloud_bot.to_numpy()) - 0.1 * atr
    elif key == "trend50":
        entry = c.copy()                          # at the close of the breakout day (next open)
        etype = "close"
        raw = c - 2.5 * atr
    else:                                         # reversal
        raw = d.low.rolling(3, min_periods=1).min().to_numpy() - 0.25 * atr
    if BO_CONFIRM and key in BO_KEYS:             # v4.6: wait for follow-through above the breakout day's high
        entry = h + 0.05 * atr
        etype = "stop"
    dist = entry - raw
    stop = np.where(np.isfinite(raw) & (raw < entry), entry - np.clip(dist, atr, 3 * atr), entry - 2 * atr)
    stop = np.where(np.isfinite(atr), stop, np.nan)
    risk = entry - stop
    if key == "meanrev":
        t1 = np.maximum(d.bb_mid.to_numpy(), entry + 1.0 * risk)
    else:
        t1 = entry + 1.5 * risk
    return entry, stop, t1, etype


def replay(d: pd.DataFrame, key: str, cond: pd.Series, cost: float, hold: int) -> Stats:
    """Replay a setup on history: act on the NEXT bar, first touch of stop or T1 wins, time stop at `hold`."""
    entry, stop, t1, etype = _plan_arrays(d, key)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sig = cond.fillna(False).to_numpy(bool)
    n = len(d)
    rs, pcts, outcomes, bars = [], [], [], []
    i, busy_until = 0, -1
    while i < n - 2:
        if not sig[i] or i <= busy_until or not np.isfinite(stop[i]) or stop[i] >= entry[i]:
            i += 1
            continue
        j = i + 1
        if etype == "stop":
            if h[j] < entry[i]:
                i += 1
                continue
            px_in = max(o[j], entry[i])
        else:
            px_in = o[j]
        sl = stop[i]
        risk = px_in - sl
        tp = px_in + (t1[i] - entry[i]) if etype == "stop" else t1[i]
        if risk <= 0 or tp <= px_in:
            i += 1
            continue
        out_px, res, k = np.nan, "time", j
        for k in range(j, min(n, j + hold)):
            if k > j and o[k] <= sl:                           # gapped through the stop
                out_px, res = o[k], "stop"; break
            if l[k] <= sl:
                out_px, res = sl, "stop"; break                 # both touched = counted as a loss
            if h[k] >= tp:
                out_px, res = (max(o[k], tp) if k > j else tp), "target"; break
        if res == "time":
            out_px = c[k]
        pct = (out_px / px_in) * (1 - cost) ** 2 - 1
        r_mult = (out_px - px_in - cost * (px_in + out_px)) / (risk + cost * (px_in + sl))
        rs.append(r_mult); pcts.append(pct * 100); outcomes.append(res); bars.append(k - j + 1)
        busy_until = k
        i = k + 1
    st_ = Stats(n=len(rs))
    if not rs:
        return st_
    rs_a = np.array(rs)
    st_.win = float(np.mean([x == "target" for x in outcomes]) * 100)
    st_.stop_rate = float(np.mean([x == "stop" for x in outcomes]) * 100)
    st_.avg_r = float(rs_a.mean())
    st_.avg_pct = float(np.mean(pcts))
    gains, losses = rs_a[rs_a > 0].sum(), -rs_a[rs_a <= 0].sum()
    st_.pf = float(gains / losses) if losses > 0 else (np.inf if gains > 0 else np.nan)
    aw = rs_a[rs_a > 0].mean() if (rs_a > 0).any() else 0.0
    al = -rs_a[rs_a <= 0].mean() if (rs_a <= 0).any() else 0.0
    st_.breakeven = float(al / (aw + al) * 100) if aw + al > 0 else np.nan
    third = max(1, len(rs_a) // 3)
    st_.recent_r = float(rs_a[-third:].mean())
    st_.avg_bars = float(np.mean(bars))
    if st_.n < MIN_CASES:
        st_.verdict, st_.tone = f"Too few past cases ({st_.n})", "wait"
    elif st_.avg_r > 0.1 and (st_.pf or 0) >= 1.2 and st_.recent_r > -0.1:
        st_.verdict, st_.tone = "Validated edge on this symbol", "buy"
    elif st_.avg_r > 0:
        st_.verdict, st_.tone = "Small edge (barely above costs)", "wait"
    else:
        st_.verdict, st_.tone = "No edge here: lost money after costs", "sell"
    return st_


SETUP_INFO = {
    "pullback": ("Trend pullback to EMA 21", "Trend",
                 "Uptrend (above the long average, EMA 50 rising); price dipped to the 21 EMA and closed back "
                 "above it with RSI 38-62.",
                 "Exit on a close below EMA 50 or the trailing stop; sell half at T1, trail the rest with EMA 21."),
    "breakout": ("20-bar breakout on volume", "Breakout",
                 "Close above the 20-bar high on at least 1.5× normal volume, ADX ≥ 18, above the long average.",
                 "Exit if price closes back inside the old range (below the breakout level); trail with the "
                 "chandelier stop."),
    "squeeze": ("Volatility squeeze fires up", "Breakout",
                "Bollinger Bands were inside the Keltner Channels (squeeze) for 4+ bars and just released with "
                "rising upside momentum.",
                "Exit when squeeze momentum turns down two bars in a row or on a close below the Keltner middle."),
    "meanrev": ("Oversold dip in an uptrend (RSI-2)", "Mean reversion",
                "Above the 200-bar average but RSI-2 under 10 or a close under the lower Bollinger Band: a short, "
                "sharp dip in a healthy trend.",
                "Exit at the middle Bollinger Band (T1) or after 5 bars; this is a quick trade, not a hold."),
    "momentum": ("Supertrend + MACD momentum", "Momentum",
                 "Supertrend flipped up in the last 2 bars, MACD above its signal, price above EMA 50, ADX ≥ 15.",
                 "Exit on a close below the supertrend line (it is the stop and it trails automatically)."),
    "ichimoku": ("Ichimoku cloud breakout", "Trend",
                 "Close crossed above the cloud, Tenkan above Kijun, and price above where it was 26 bars ago "
                 "(Chikou confirmation).",
                 "Exit on a close below the Kijun (base line)."),
    "trend50": ("50-day high trend breakout", "Trend",
                "Close above the highest high of the last 50 days, above the long average: a new trend leg. The "
                "classic trend-following entry; on real Binance data 2018-2026 the most robust setup (BACKTEST.md).",
                "No fixed target: stop 2.5 ATR under the entry, to break-even after +1.5R, then trail 3 ATR under "
                "the highest close; out after 60 days at most. Expect ~45% winners and a few big ones."),
    "reversal": ("Oversold reversal candle", "Reversal",
                 "Yesterday at/below the lower Bollinger Band with RSI < 35; today a bullish engulfing or hammer "
                 "and RSI turning up.",
                 "Exit if the reversal bar's low breaks; book at T1. Counter-trend: smallest size."),
}


def setups(d: pd.DataFrame, market: str = "psx", cost: float = 0.002) -> list[Setup]:
    if len(d) < MIN_BARS:
        return []
    hold = HOLD_BARS.get(market, 15)
    conds = _conditions(d)
    trap_why, trap_hard = [], False
    if market == "psx" and PSX_TRAPS:
        pf = psxguard.frame(d)
        hard = pf.lock_up | pf.thin                             # nothing fires on a lock close or a thin share
        soft = pf.spike_hangover | pf.spike_prone | pf.bo_failed  # after a spike: dip-buys only, no breakouts
        conds = {k: v & ~hard & (True if k in DIP_KEYS else ~soft)   # history too: the replay is the rule you trade
                 for k, v in conds.items()}
        if bool(pf.psx_trap.iloc[-1]):
            trap_why = psxguard.why(pf.iloc[-1])
            trap_hard = bool(hard.iloc[-1])
    r = d.iloc[-1]
    atr = _f(r.atr, _f(r.close) * 0.02)
    out = []
    fib = fib_levels(d)
    for key, cond in conds.items():
        name, fam, why, exit_rule = SETUP_INFO[key]
        entry_a, stop_a, t1_a, etype = _plan_arrays(d, key)
        e, s = float(entry_a[-1]), float(stop_a[-1])
        if not _ok(e, s) or s >= e or s <= 0:
            continue
        risk = e - s
        t1 = float(t1_a[-1])
        t2, t3 = e + 2.5 * risk, e + 4 * risk
        if fib and fib.get("direction") == "up":
            ext = fib["ext"].get("Ext 1.618")
            if _ok(ext) and ext > t2:
                t3 = float(ext)
        if key == "meanrev":
            t2 = max(float(r.bb_up) if _ok(r.bb_up) else e + 2 * risk, e + 1.5 * risk)
            t3 = max(t2, e + 2.5 * risk)
        active_now = bool(cond.iloc[-1])
        recent = bool(cond.tail(3).any())
        status = "ACTIVE" if active_now else ("RECENT" if recent else "OFF")
        stats = replay(d, key, cond, cost, hold if key != "meanrev" else min(hold, 6))
        if trap_why and (trap_hard or key not in DIP_KEYS):
            why = "BLOCKED today (PSX trap): " + "; ".join(trap_why) + ". Normal rule: " + why
        stp = Setup(key, name, fam, status, why,
                    {"stop": "Buy stop", "close": "At close / next open"}[etype],
                    tick_round(e, e), tick_round(s, e),
                    {"pullback": "swing low / EMA 50 − 0.25 ATR (kept 1-3 ATR)",
                     "breakout": "breakout level − 1 ATR (kept 1-3 ATR)",
                     "squeeze": "Keltner middle − 0.5 ATR (kept 1-3 ATR)",
                     "meanrev": "1.5 × ATR", "momentum": "supertrend line (kept 1-3 ATR)",
                     "ichimoku": "Kijun / cloud bottom (kept 1-3 ATR)",
                     "reversal": "3-bar low − 0.25 ATR (kept 1-3 ATR)",
                     "trend50": "2.5 × ATR under the entry"}[key],
                    tick_round(t1, e), tick_round(t2, e), tick_round(t3, e),
                    _rr(e, s, t1, cost), _rr(e, s, t2, cost), risk / e * 100,
                    hold if key != "meanrev" else min(hold, 6), exit_rule, stats)
        # Ranking: active first, then validated expectancy (shrunk toward 0 when few cases)
        shrink = stats.n / (stats.n + 20) if stats.n else 0
        exp_r = (stats.avg_r if np.isfinite(stats.avg_r) else 0) * shrink
        stp.score = (3 if active_now else 1.5 if recent else 0) + 4 * exp_r + (0.5 if stats.tone == "buy" else 0) \
            - (1 if stats.tone == "sell" else 0)
        out.append(stp)
    return sorted(out, key=lambda z: z.score, reverse=True)


def best_setup(sets: list[Setup]) -> Setup | None:
    """The best setup that is active now (or fired in the last 3 bars) and not shown to lose money."""
    live = [s for s in sets if s.status in ("ACTIVE", "RECENT") and s.stats.tone != "sell"
            and np.isfinite(s.rr1) and s.rr1 >= 1.0]
    return live[0] if live else None


# ============================================================================
# Stop-loss, entry and exit menus
# ============================================================================
def stop_menu(d: pd.DataFrame, vp: dict, piv: dict) -> tuple[list[dict], dict | None]:
    r = d.iloc[-1]
    c, atr = float(r.close), _f(r.atr, float(r.close) * 0.02)
    cands = [("1.5 × ATR", c - 1.5 * atr, "volatility"), ("2 × ATR", c - 2 * atr, "volatility"),
             ("Swing low (10 bars)", _f(r.swing_lo10) - 0.1 * atr, "structure"),
             ("Chandelier (22, 3 ATR)", _f(r.chandelier), "trailing"),
             ("Supertrend 10/3", _f(r.st_line) if r.st_dir > 0 else np.nan, "trailing"),
             ("Ichimoku Kijun", _f(r.kijun) - 0.1 * atr if _f(r.kijun) < c else np.nan, "structure"),
             ("Parabolic SAR", _f(r.psar) if r.psar_up else np.nan, "trailing"),
             ("EMA 50", _f(r.ema50) - 0.1 * atr if _f(r.ema50) < c else np.nan, "trend"),
             ("Pivot S1", _f(piv.get("Classic", {}).get("S1")), "pivot"),
             ("Value-area low", _f(vp.get("val")) - 0.1 * atr if _f(vp.get("val")) < c else np.nan, "volume")]
    out = []
    for name, p, kind in cands:
        if _ok(p) and 0 < p < c:
            dist = c - p
            out.append(dict(method=name, price=tick_round(p, c), dist_pct=dist / c * 100, atr_mult=dist / atr,
                            kind=kind, ok=1.0 <= dist / atr <= 3.0))
    out.sort(key=lambda z: -z["price"])
    pick = None
    good = [z for z in out if z["ok"] and z["kind"] in ("structure", "volume", "trend", "pivot")]
    if good:
        pick = dict(good[0], why="Nearest structural level that is outside normal daily noise (≥1 ATR) and "
                                 "not too far (≤3 ATR).")
    else:
        vol = [z for z in out if z["method"] == "2 × ATR"]
        if vol:
            pick = dict(vol[0], why="No structural level sits 1-3 ATR below price, so a plain 2 × ATR stop is used.")
    return out, pick


def entry_menu(d: pd.DataFrame, zones: list[Zone], vp: dict) -> list[dict]:
    r = d.iloc[-1]
    c, atr = float(r.close), _f(r.atr, float(r.close) * 0.02)
    out = [dict(style="Confirmation (safer)", price=tick_round(float(r.high) + 0.05 * atr, c),
                how=f"Buy stop just above today's high: only fills if buyers push through it.")]
    sup = [z for z in zones if z.kind == "support" and z.mid > c - 2.5 * atr]
    sup.sort(key=lambda z: (-z.score, c - z.mid))
    if sup:
        z = sup[0]
        out.append(dict(style="Pullback (best price)", price=tick_round(z.high, c),
                        how=f"Limit order in the support zone {tick_round(z.low, c)}–{tick_round(z.high, c)} "
                            f"({', '.join(z.members[:4])})."))
    elif _ok(r.ema21) and r.ema21 < c:
        out.append(dict(style="Pullback (best price)", price=tick_round(float(r.ema21), c),
                        how="Limit order at the 21 EMA, the usual pullback level in a trend."))
    out.append(dict(style="Aggressive (now)", price=tick_round(c, c),
                    how="At the market / last close. Only when the setup is ACTIVE; you accept a worse price."))
    if _ok(vp.get("poc")) and vp["poc"] < c:
        out.append(dict(style="Volume POC retest", price=tick_round(vp["poc"], c),
                        how="The price with the most trading in the last 120 bars often acts as a magnet/support."))
    return out


def exit_signals(d: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Exit checks for a holder: (rule, triggered now, detail)."""
    r = d.iloc[-1]
    p = d.iloc[-2] if len(d) > 1 else r
    c = r.close
    hot = d.rsi14.tail(5).max() > 70
    out = [
        ("Close below EMA 21 (short-term trend broken)", bool(_ok(r.ema21) and c < r.ema21 and p.close >= p.ema21),
         f"EMA 21 at {_fmt(r.ema21)}"),
        ("Close below EMA 50 (swing trend broken)", bool(_ok(r.ema50) and c < r.ema50), f"EMA 50 at {_fmt(r.ema50)}"),
        ("Supertrend flipped down", bool(r.st_dir < 0 and p.st_dir > 0), f"line at {_fmt(r.st_line)}"),
        ("Parabolic SAR flipped above price", bool(not r.psar_up and p.psar_up), f"SAR {_fmt(r.psar)}"),
        ("MACD crossed below its signal", bool(_ok(r.macd, r.macd_sig) and r.macd < r.macd_sig and p.macd >= p.macd_sig),
         f"hist {_fmt(r.macd_hist, 4)}"),
        ("RSI was > 70 and is turning down", bool(hot and r.rsi14 < p.rsi14), f"RSI {_fmt(r.rsi14, 1)}"),
        ("Close below the chandelier trailing stop", bool(_ok(r.chandelier) and c < r.chandelier),
         f"chandelier {_fmt(r.chandelier)}"),
        ("Close below the Ichimoku cloud", bool(_ok(r.cloud_bot) and c < r.cloud_bot), f"cloud bottom {_fmt(r.cloud_bot)}"),
        ("Heavy-volume down day (distribution)", bool(c < p.close and _f(r.rvol, 0) >= 1.8),
         f"{_f(r.rvol, 0):.1f}× volume"),
    ]
    return out


# ============================================================================
# Full report
# ============================================================================
@dataclass
class Report:
    ok: bool
    msg: str
    d: pd.DataFrame | None = None
    overall: Rating | None = None
    ma: Rating | None = None
    osc: Rating | None = None
    tfs: list = field(default_factory=list)
    piv_daily: dict = field(default_factory=dict)
    piv_weekly: dict = field(default_factory=dict)
    fib: dict = field(default_factory=dict)
    vp: dict = field(default_factory=dict)
    swings: list = field(default_factory=list)
    zones: list = field(default_factory=list)
    setups: list = field(default_factory=list)
    best: Setup | None = None
    stops: list = field(default_factory=list)
    stop_pick: dict | None = None
    entries: list = field(default_factory=list)
    exits: list = field(default_factory=list)
    verdict: str = "WAIT"
    verdict_why: list = field(default_factory=list)
    expected_range: tuple = (np.nan, np.nan)
    snapshot: dict = field(default_factory=dict)


def analyse(df: pd.DataFrame, market: str = "psx", cost: float = 0.002, intraday: dict | None = None,
            held: bool = False, light: bool = False) -> Report:
    """Full report. light=True (radar) skips the weekly/monthly timeframes and the menus."""
    if df is None or len(df) < MIN_BARS:
        return Report(False, f"Needs at least {MIN_BARS} bars of history (has {0 if df is None else len(df)}).")
    d = compute(df)
    r = d.iloc[-1]
    overall, ma, osc = rating(d)
    tfs = [TF("Daily", len(d), overall.value, overall.label, *_trend(r))] if light else mtf(d, market, intraday)
    piv_d = pivots(float(r.high), float(r.low), float(r.close))
    wk = resample(d, "W-FRI" if market == "psx" else "W-SUN")
    piv_w = pivots(*(float(wk.iloc[-2][k]) for k in ("high", "low", "close"))) if len(wk) >= 2 else {}
    fib = fib_levels(d)
    vp = volume_profile(d)
    sw = swing_levels(d)
    zones = confluence(d, piv_d, fib, vp, sw)
    sets = setups(d, market, cost)
    best = best_setup(sets)
    stops, pick = stop_menu(d, vp, piv_d)
    entries = entry_menu(d, zones, vp)
    exits = exit_signals(d)
    n_exit = sum(1 for _, t, _ in exits if t)

    # Verdict: rating + trend + best setup, long only
    daily = next((t for t in tfs if t.name == "Daily"), None)
    weekly = next((t for t in tfs if t.name == "Weekly"), None)
    why = [f"Technical rating {overall.label} ({overall.buy} buy · {overall.neutral} neutral · {overall.sell} sell)"]
    if daily:
        why.append(f"Daily trend {daily.trend}")
    if weekly:
        why.append(f"Weekly trend {weekly.trend}")
    if best is not None:
        why.append(f"Best setup: {best.name} ({best.stats.verdict.lower()})")
    if n_exit:
        why.append(f"{n_exit} exit warning{'s' if n_exit > 1 else ''} triggered")
    if best is not None and overall.value > 0.1 and (weekly is None or weekly.trend != "Down"):
        verdict = "STRONG BUY" if overall.value > 0.5 and best.stats.tone == "buy" else "BUY"
    elif overall.value < -0.1 or n_exit >= 3:
        verdict = "SELL" if held else "AVOID"
    elif held:
        verdict = "HOLD"
    else:
        verdict = "WAIT"
    atr = _f(r.atr)
    snap = dict(rating=overall.value, rating_label=overall.label, ma_label=ma.label, osc_label=osc.label,
                best=best.name if best else "", best_status=best.status if best else "",
                best_entry=best.entry if best else np.nan, best_stop=best.stop if best else np.nan,
                best_t1=best.t1 if best else np.nan, best_t2=best.t2 if best else np.nan,
                best_rr=best.rr1 if best else np.nan, best_win=best.stats.win if best else np.nan,
                best_n=best.stats.n if best else 0, best_avg_r=best.stats.avg_r if best else np.nan,
                best_verdict=best.stats.verdict if best else "", verdict=verdict,
                active=", ".join(s.name for s in sets if s.status == "ACTIVE"),
                squeeze=bool(r.squeeze_on), trend_d=daily.trend if daily else "", trend_w=weekly.trend if weekly else "")
    return Report(True, "", d, overall, ma, osc, tfs, piv_d, piv_w, fib, vp, sw, zones, sets, best, stops, pick,
                  entries, exits, verdict, why,
                  (float(r.close) - atr, float(r.close) + atr) if _ok(atr) else (np.nan, np.nan), snap)


def quick(df: pd.DataFrame, market: str = "psx", cost: float = 0.002) -> dict:
    """Light version for the radar: rating, verdict and the best setup with its plan and replay stats."""
    try:
        rep = analyse(df, market, cost, light=True)
    except Exception:
        return {}
    if not rep.ok:
        return {}
    return {f"pro_{k}": v for k, v in rep.snapshot.items()}
