"""Signal engine for Mizan v2 (PSX Shariah shares and spot crypto).

Plain pandas/numpy, no network access, so it can be tested offline.
The app feeds it an OHLCV DataFrame (date, open, high, low, close, volume).

Long-only by design: short selling is not Shariah-compliant, so a "sell"
signal means "exit or avoid", never "go short".

How a signal is built
---------------------
1. Twelve rules vote. Their points are added up and scaled to -10..+10.
2. Quality gates then hold a positive score back:
     no Buy at all        -> price below its long-term trend, or too illiquid
     no Strong buy        -> no fresh trigger in the last 3 bars, weekly trend
                             down, wider market in a downtrend, or price
                             stretched too far above its 20-bar EMA
   So "Strong buy" always means: confluence + a fresh trigger + nothing vetoing.
3. The backtest acts on the bar AFTER the signal (next open), so it never
   uses information that wasn't available at the time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

import candles
import guards
import psxguard

BUY_STRONG, BUY, SELL, SELL_STRONG = 5, 2, -2, -5
MIN_DAYS = 10            # fewest bars before any signal is given
TRIGGER_BARS = 3         # a trigger stays "fresh" for this many bars
GUARDS = True            # v4.7 risk guards (guards.py); False = v4.6 behaviour, for comparison
SWING_T1_R, SWING_T2_R = 1.0, 2.0   # v4.11: swing targets in R (v4.6: 1.5 / 3). Closer targets won 52% vs 38% on the
                                    # 71 BUY signals of PORTAL, XAI, PIXEL and JVDC (see README); set 1.5, 3.0 for v4.6
GUARD_MODE = "warn"      # v4.9.1: "warn" = coins stay listed with warnings (default); "block" = v4.7 hard blocks
PSX_TRAPS = "block"      # v4.14 (psxguard.py, the ANL case): "block" = no BUY on a PSX lock day / spike hangover /
                         # spike-and-fade share / failed breakout / thin normal day; "warn" = reasons only; "off"
EXTENDED_ATR = 3.5       # close more than this many ATRs above EMA20 = stretched
RS_BARS = 63             # look-back for relative strength vs the benchmark


@dataclass(frozen=True)
class Market:
    """Per-market settings. Edit these to tune the engine."""
    key: str
    name: str
    currency: str
    cost_per_side: float      # fees + taxes + slippage, as a fraction
    bars_per_year: int
    min_traded_value: float   # 20-bar average traded value needed for a Buy
    week_rule: str            # pandas resample rule for the weekly trend
    fractional: bool          # can you buy a fraction of a unit?
    unit: str


PSX = Market("psx", "PSX Shariah shares", "PKR", 0.0020, 250, 5_000_000, "W-FRI", False, "shares")
CRYPTO = Market("crypto", "Crypto (spot)", "USD", 0.0015, 365, 2_000_000, "W-SUN", True, "coins")

MODE_TEXT = {
    "full": "Full history: every indicator is active.",
    "partial": "Under 200 bars of history: the 50-bar average stands in for the 200-bar trend.",
    "new": "Newly listed: trend is judged against the average price since listing. "
           "Signals are lower confidence until more history builds up.",
}


def px(x: float) -> str:
    """Format a price sensibly whether it is 250,000 or 0.00001234."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    a = abs(x)
    if a >= 1:
        return f"{x:,.2f}"
    if a >= 0.01:
        return f"{x:.4f}"
    return f"{x:.8f}".rstrip("0").rstrip(".")


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# ----------------------------------------------------------------------------
# Indicator helpers
# ----------------------------------------------------------------------------
def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _supertrend(h, l, c, atr, mult=3.0):
    """Return (line, direction) where direction is +1 up / -1 down."""
    n = len(c)
    hl2 = (h + l) / 2
    ub, lb = (hl2 + mult * atr).to_numpy(), (hl2 - mult * atr).to_numpy()
    cv = c.to_numpy()
    line, direction = np.full(n, np.nan), np.zeros(n)
    f_ub = f_lb = np.nan
    d = 1
    for i in range(n):
        if np.isnan(ub[i]):
            continue
        if np.isnan(f_ub):
            f_ub, f_lb = ub[i], lb[i]
            d = 1 if cv[i] >= hl2.iloc[i] else -1
        else:
            f_ub = ub[i] if (ub[i] < f_ub or cv[i - 1] > f_ub) else f_ub
            f_lb = lb[i] if (lb[i] > f_lb or cv[i - 1] < f_lb) else f_lb
            if d == 1 and cv[i] < f_lb:
                d = -1
            elif d == -1 and cv[i] > f_ub:
                d = 1
        line[i] = f_lb if d == 1 else f_ub
        direction[i] = d
    return line, direction


def _divergence(low, high, rsi, k=3, lookback=60, hold=5):
    """RSI divergences between consecutive swing points.

    A swing is only known k bars after it happens, so the flag is raised at
    bar i+k (no look-ahead) and stays on for `hold` bars.
    """
    lo, hi, r = low.to_numpy(), high.to_numpy(), rsi.to_numpy()
    n = len(lo)
    bull, bear = np.zeros(n, bool), np.zeros(n, bool)
    last_lo = last_hi = None
    for i in range(k, n - k):
        if np.isnan(r[i]):
            continue
        if lo[i] <= lo[i - k:i + k + 1].min():
            if (last_lo is not None and i - last_lo <= lookback and lo[i] < lo[last_lo]
                    and r[i] > r[last_lo] + 1 and r[i] < 50):
                bull[i + k:i + k + hold] = True
            last_lo = i
        if hi[i] >= hi[i - k:i + k + 1].max():
            if (last_hi is not None and i - last_hi <= lookback and hi[i] > hi[last_hi]
                    and r[i] < r[last_hi] - 1 and r[i] > 50):
                bear[i + k:i + k + hold] = True
            last_hi = i
    return bull, bear


def _weekly_trend(d: pd.DataFrame, rule: str) -> pd.Series:
    """+1 / -1 / 0 from COMPLETED weeks only (the current week is ignored)."""
    w = d.set_index("date")["close"].resample(rule).last().dropna()
    ema = w.ewm(span=10, adjust=False, min_periods=8).mean()
    wk = pd.DataFrame({"wc": w, "we": ema, "wp": ema.shift(1)}).reset_index()
    m = pd.merge_asof(d[["date"]], wk, on="date", allow_exact_matches=False)
    up = (m.wc > m.we) & (m.we > m.wp)
    dn = (m.wc < m.we) & (m.we < m.wp)
    out = pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=d.index)
    return out.where(m.we.notna().to_numpy() & m.wp.notna().to_numpy())


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame, market: Market = PSX,
                   bench: pd.DataFrame | None = None) -> pd.DataFrame:
    d = df.copy()
    if "is_anomaly" in d.columns:
        d = d[~d["is_anomaly"].astype("object").fillna(False).astype(bool)]
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        # psxdata can return nullable types (Float64/Int64 with pd.NA); make them plain floats
        d[col] = pd.to_numeric(d[col], errors="coerce").astype("float64")
    d = d.dropna(subset=["close"]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low"):          # patch the odd missing field
        d[col] = d[col].fillna(d["close"])
    d["high"] = d[["high", "open", "close"]].max(axis=1)
    d["low"] = d[["low", "open", "close"]].min(axis=1)
    d["volume"] = d["volume"].fillna(0)

    c, h, l, v = d["close"], d["high"], d["low"], d["volume"]

    # Trend
    d["ema20"] = c.ewm(span=20, adjust=False, min_periods=10).mean()
    d["sma50"] = c.rolling(50).mean()
    d["sma200"] = c.rolling(200).mean()
    d["listing_avg"] = c.expanding(min_periods=MIN_DAYS).mean()
    d["trend_ref"] = d["sma200"].fillna(d["sma50"]).fillna(d["listing_avg"])
    d["trend_kind"] = np.where(d["sma200"].notna(), "200-bar average",
                      np.where(d["sma50"].notna(), "50-bar average", "average since listing"))
    d["mode"] = np.where(d["sma200"].notna(), "full", np.where(d["sma50"].notna(), "partial", "new"))
    d["high_since_listing"] = h.cummax()
    d["prev_listing_high"] = h.cummax().shift(1)
    d["wk_trend"] = _weekly_trend(d, market.week_rule)

    # RSI (Wilder)
    delta = c.diff()
    gain = _wilder(delta.clip(lower=0), 14)
    loss = _wilder(-delta.clip(upper=0), 14)
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    d["rsi"] = rsi.where(loss != 0, 100).where(gain.notna())

    # MACD 12/26/9
    d["macd"] = (c.ewm(span=12, adjust=False, min_periods=12).mean()
                 - c.ewm(span=26, adjust=False, min_periods=26).mean())
    d["macd_signal"] = d["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    d["macd_hist"] = d["macd"] - d["macd_signal"]

    # Bollinger 20/2 and squeeze percentile
    mid = c.rolling(20).mean()
    std = c.rolling(20).std(ddof=0)
    d["bb_mid"], d["bb_up"], d["bb_low"] = mid, mid + 2 * std, mid - 2 * std
    d["bb_bw"] = (d["bb_up"] - d["bb_low"]) / mid
    d["bb_bw_pct"] = d["bb_bw"].rolling(120, min_periods=60).apply(
        lambda x: (x <= x[-1]).mean(), raw=True)

    # ATR 14, chandelier stop, supertrend
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    d["atr"] = _wilder(tr, 14).fillna(tr.expanding(min_periods=3).mean())
    d["chandelier"] = h.rolling(22, min_periods=5).max() - 3 * d["atr"]
    st_line, st_dir = _supertrend(h, l, c, _wilder(tr, 10), 3.0)
    d["supertrend"], d["st_dir"] = st_line, st_dir
    d["ext_atr"] = (c - d["ema20"]) / d["atr"].replace(0, np.nan)

    # ADX / DMI 14 (trend strength)
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr14 = _wilder(tr, 14).replace(0, np.nan)
    d["pdi"] = 100 * _wilder(pd.Series(plus_dm, index=d.index), 14) / atr14
    d["mdi"] = 100 * _wilder(pd.Series(minus_dm, index=d.index), 14) / atr14
    dx = 100 * (d["pdi"] - d["mdi"]).abs() / (d["pdi"] + d["mdi"]).replace(0, np.nan)
    d["adx"] = _wilder(dx, 14)

    # Volume and money flow
    d["vol_avg20"] = v.rolling(20, min_periods=5).mean().shift(1)
    d["rel_vol"] = v / d["vol_avg20"].replace(0, np.nan)
    d["obv"] = (np.sign(delta).fillna(0) * v).cumsum()
    rng = (h - l).replace(0, np.nan)
    mfv = (((c - l) - (h - c)) / rng).fillna(0) * v
    d["cmf"] = mfv.rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    d["traded_value"] = (c * v).rolling(20, min_periods=5).mean()

    # Structure
    d["res20"] = h.rolling(20, min_periods=5).max().shift(1)
    d["sup20"] = l.rolling(20, min_periods=5).min().shift(1)
    d["swing_low10"] = l.rolling(10, min_periods=3).min()
    d["high_1y"] = h.rolling(market.bars_per_year, min_periods=60).max()
    d["from_high_pct"] = (c / d["high_1y"] - 1) * 100
    bull_div, bear_div = _divergence(l, h, d["rsi"])
    d["bull_div"], d["bear_div"] = bull_div, bear_div

    # Wider market: benchmark trend and relative strength
    d["bench_up"], d["rs"] = np.nan, np.nan
    if bench is not None and len(bench) >= 60:
        b = bench[["date", "close"]].copy()
        b["date"] = pd.to_datetime(b["date"]).dt.tz_localize(None)
        b = b.dropna().sort_values("date")
        b["b_ref"] = b["close"].rolling(200).mean().fillna(b["close"].rolling(50).mean())
        m = pd.merge_asof(d[["date"]], b.rename(columns={"close": "b_close"}), on="date")
        bc, br = m["b_close"].to_numpy(), m["b_ref"].to_numpy()
        d["bench_close"] = bc                     # v4.9: quick-profit grades dips by BTC's 20-day average
        b20 = pd.Series(bc).rolling(20).mean().to_numpy()
        d["bench_up20"] = np.where(np.isnan(b20) | np.isnan(bc), np.nan, (bc > b20).astype(float))
        d["bench_up"] = np.where(np.isnan(br) | np.isnan(bc), np.nan, (bc > br).astype(float))
        d["rs"] = (c.pct_change(RS_BARS) - pd.Series(bc, index=d.index).pct_change(RS_BARS)) * 100

    d["chg_pct"] = c.pct_change() * 100
    return candles.add_patterns(d)


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
COMPONENTS = ["s_trend", "s_cross", "s_ema", "s_weekly", "s_adx", "s_macd", "s_rsi",
              "s_div", "s_vol", "s_flow", "s_brk", "s_rs"]
PILLARS = {
    "Trend": (["s_trend", "s_cross", "s_ema", "s_weekly", "s_adx"], 6),
    "Momentum": (["s_macd", "s_rsi", "s_div"], 4),
    "Volume": (["s_vol", "s_flow"], 2),
    "Breakout": (["s_brk"], 2),
    "Vs market": (["s_rs"], 1),
}


def _sign(cond_pos, cond_neg, pos, neg, idx):
    out = pd.Series(0.0, index=idx)
    out[cond_pos.fillna(False).astype(bool)] = pos
    out[cond_neg.fillna(False).astype(bool)] = neg
    return out


def _recent(flag: pd.Series, n: int = TRIGGER_BARS) -> pd.Series:
    return flag.fillna(False).astype(int).rolling(n, min_periods=1).max().astype(bool)


def score_frame(d: pd.DataFrame, market: Market = PSX) -> pd.DataFrame:
    """Add component scores, the raw score and the gated final score."""
    d = d.copy()
    idx, c = d.index, d["close"]
    up_day = c > c.shift(1)
    full = d.sma200.notna()

    d["s_trend"] = (_sign(full & (c > d.sma200), full & (c < d.sma200), 2, -2, idx)
                    + _sign(~full & (c > d.trend_ref), ~full & (c < d.trend_ref), 1, -1, idx))
    d["s_cross"] = (_sign(full & (d.sma50 > d.sma200), full & (d.sma50 < d.sma200), 1, -1, idx)
                    + _sign(~full & (d.ema20 > d.sma50), ~full & (d.ema20 < d.sma50), 1, -1, idx))
    d["s_ema"] = _sign(c > d.ema20, c < d.ema20, 1, -1, idx)
    d["s_weekly"] = _sign(d.wk_trend > 0, d.wk_trend < 0, 1, -1, idx)
    trending = d.adx >= 20
    d["s_adx"] = _sign(trending & (d.pdi > d.mdi), trending & (d.mdi > d.pdi), 1, -1, idx)

    bull = d.macd > d.macd_signal
    cross_up = bull & ~bull.shift(1, fill_value=False) & d.macd_signal.shift(1).notna()
    cross_dn = ~bull & bull.shift(1, fill_value=False) & d.macd_signal.notna()
    d["macd_cross_up"], d["macd_cross_dn"] = _recent(cross_up), _recent(cross_dn)
    d["s_macd"] = (_sign(bull, ~bull & d.macd_signal.notna(), 1, -1, idx)
                   + _sign(d.macd_cross_up, d.macd_cross_dn, 1, -1, idx))

    rsi_up = d.rsi > d.rsi.shift(1)
    in_uptrend = c > d.trend_ref
    rsi_buy = ((d.rsi < 30) & rsi_up) | (d.rsi.between(40, 55) & rsi_up & in_uptrend)
    d["s_rsi"] = _sign(rsi_buy, (d.rsi > 75) | ((d.rsi < 45) & ~rsi_up & ~in_uptrend), 1, -1, idx)
    d["s_div"] = _sign(d.bull_div, d.bear_div, 1, -1, idx)

    heavy = d.rel_vol >= 1.5
    d["s_vol"] = _sign(heavy & up_day, heavy & ~up_day, 1, -1, idx)
    d["s_flow"] = _sign(d.cmf > 0.05, d.cmf < -0.05, 1, -1, idx)

    brk_up = (c > d.res20) | (d.res20.isna() & (c > d.prev_listing_high))
    brk_dn = c < d.sup20
    d["s_brk"] = (_sign(brk_up & heavy, brk_dn & (d.rel_vol >= 1.2), 2, -2, idx)
                  + _sign(brk_up & ~heavy, brk_dn & ~(d.rel_vol >= 1.2), 1, -1, idx))
    d["s_rs"] = _sign(d.rs > 3, d.rs < -3, 1, -1, idx)

    has_bench = d["rs"].notna().any()
    max_raw = 15 if has_bench else 14
    d["raw_score"] = (d[COMPONENTS].sum(axis=1) / max_raw * 10).round(1).clip(-10, 10)

    # Fresh triggers: something has to actually happen for a Strong buy
    st_flip = (d.st_dir > 0) & (d.st_dir.shift(1) < 0)
    d["trigger"] = (_recent(brk_up) | d.macd_cross_up | _recent(rsi_buy)
                    | d.bull_div.astype(bool) | _recent(st_flip))
    d["trig_brk"], d["trig_st"] = _recent(brk_up), _recent(st_flip)

    # Quality gates
    d["g_downtrend"] = (c < d.trend_ref).fillna(False)
    d["g_illiquid"] = (d.traded_value < market.min_traded_value).fillna(False)
    d["g_no_trigger"] = ~d["trigger"]
    d["g_weekly_down"] = (d.wk_trend < 0).fillna(False)
    d["g_market_down"] = (d.bench_up == 0)
    d["g_extended"] = ((d.ext_atr > EXTENDED_ATR) | (d.rsi > 80)).fillna(False)
    # v4.7 guards (guards.py): pump hangover / inflated ATR / pump-prone coin; crypto risk-off blocks BUY too
    gf = guards.frame(d)
    for col in ("pump_hangover", "atr_polluted", "pump_prone", "pump_block"):
        d[col] = gf[col].to_numpy()
    d["g_pump"] = d.pump_block if GUARDS else False
    d["g_market_block"] = (d.g_market_down & (market.key == "crypto")) if GUARDS else False
    # v4.14 PSX trap guards (psxguard.py): lock close, spike hangover, spike-and-fade share, failed breakout,
    # too thin on a NORMAL day (median, so the pump day can't make itself look liquid)
    trap_cols = ("lock_up", "spike_hangover", "spike_prone", "bo_failed", "thin", "psx_trap")
    if market.key == "psx" and PSX_TRAPS != "off":
        pf = psxguard.frame(d)
        for col in trap_cols + ("fades", "bo_level", "typical_value", "limit_pct"):
            d[col] = pf[col].to_numpy()
    else:
        for col in trap_cols:
            d[col] = False
        d["fades"], d["bo_level"], d["typical_value"], d["limit_pct"] = 0, np.nan, np.nan, np.nan
    d["g_psx_trap"] = d.psx_trap.astype(bool)
    no_buy = d.g_downtrend | d.g_illiquid
    if PSX_TRAPS == "block":
        no_buy = no_buy | d.g_psx_trap
    if GUARD_MODE == "block":
        no_buy = no_buy | d.g_pump | d.g_market_block
    no_strong = d.g_no_trigger | d.g_weekly_down | d.g_market_down | d.g_extended

    s = d["raw_score"].copy()
    s = s.where(~(no_strong & (s >= BUY_STRONG)), BUY_STRONG - 0.1)
    s = s.where(~(no_buy & (s >= BUY)), BUY - 0.1)
    d["score"] = s
    d.loc[d.index < MIN_DAYS - 1, ["score", "raw_score"]] = np.nan
    return d


def label_for(score: float) -> tuple[str, str]:
    """Return (label, tone) where tone is buy / sell / wait."""
    if _nan(score):
        return "Not enough data", "wait"
    if score >= BUY_STRONG:
        return "Strong buy", "buy"
    if score >= BUY:
        return "Buy", "buy"
    if score <= SELL_STRONG:
        return "Strong exit", "sell"
    if score <= SELL:
        return "Exit / avoid", "sell"
    return "Wait", "wait"


def pillars(d: pd.DataFrame) -> list[tuple[str, float, int]]:
    """(name, points, max points) for each group of rules on the latest bar."""
    r = d.iloc[-1]
    out = []
    for name, (cols, mx) in PILLARS.items():
        if name == "Vs market" and _nan(r.rs):
            continue
        out.append((name, float(sum(r[col] for col in cols)), mx))
    return out


def gate_notes(d: pd.DataFrame) -> list[str]:
    """Why a good raw score was held back (empty if nothing is vetoing)."""
    r = d.iloc[-1]
    if _nan(r.raw_score) or r.raw_score < BUY:
        return []
    notes = []
    if r.g_downtrend:
        notes.append(f"price is below its {r.trend_kind}")
    if r.g_illiquid:
        notes.append("average traded value is too thin to enter and exit safely")
    if bool(r.get("g_psx_trap", False)) and PSX_TRAPS != "off":
        notes += [("" if PSX_TRAPS == "block" else "warning: ") + w for w in psxguard.why(r)]
    if bool(r.get("g_pump", False)) and GUARD_MODE == "block":
        notes += guards.why(r)
    if bool(r.get("g_market_block", False)) and GUARD_MODE == "block":
        notes.append("the crypto market (BTC) is below its trend: no new crypto buys until it recovers")
    if r.raw_score >= BUY_STRONG:
        if r.g_no_trigger:
            notes.append(f"no fresh trigger in the last {TRIGGER_BARS} bars (breakout, MACD cross, "
                         "RSI turn, divergence or supertrend flip)")
        if r.g_weekly_down:
            notes.append("the weekly trend is still down")
        if r.g_market_down:
            notes.append("the wider market is below its long-term average")
        if r.g_extended:
            notes.append(f"price is stretched {r.ext_atr:.1f} ATRs above its 20-bar EMA "
                         "(chasing risk; wait for a pullback)")
    return notes


def reasons(d: pd.DataFrame) -> list[tuple[str, int]]:
    """Plain-language reasons for the latest score. Each item: (text, +1/-1/0)."""
    r = d.iloc[-1]
    out: list[tuple[str, int]] = []
    if r["mode"] != "full":
        out.append((f"Only {len(d)} bars of history. {MODE_TEXT[r['mode']]}", 0))
    if not _nan(r.trend_ref):
        up = r.close > r.trend_ref
        out.append((f"Price is {'above' if up else 'below'} its {r.trend_kind} ({px(r.trend_ref)}), "
                    f"so the long-term trend is {'up' if up else 'down'}.", 1 if up else -1))
    if not _nan(r.sma200):
        out.append(("50-bar average is above the 200-bar (golden-cross structure).", 1)
                   if r.sma50 > r.sma200 else
                   ("50-bar average is below the 200-bar (death-cross structure).", -1))
    if not _nan(r.wk_trend) and r.wk_trend != 0:
        out.append(("Weekly trend agrees: last week closed above a rising 10-week EMA.", 1)
                   if r.wk_trend > 0 else
                   ("Weekly trend disagrees: last week closed below a falling 10-week EMA.", -1))
    if not _nan(r.ema20):
        out.append(("Price is holding above the 20-bar EMA.", 1) if r.close > r.ema20
                   else ("Price has slipped below the 20-bar EMA.", -1))
    if not _nan(r.adx):
        if r.adx < 20:
            out.append((f"ADX {r.adx:.0f}: no real trend, so the market is choppy and "
                        "signals are less reliable.", 0))
        else:
            out.append((f"ADX {r.adx:.0f}: a real trend with buyers in control (+DI above −DI).", 1)
                       if r.pdi > r.mdi else
                       (f"ADX {r.adx:.0f}: a real trend with sellers in control (−DI above +DI).", -1))
    if r.macd_cross_up:
        out.append(("MACD just crossed above its signal line (fresh bullish momentum).", 1))
    elif r.macd_cross_dn:
        out.append(("MACD just crossed below its signal line (fresh bearish momentum).", -1))
    elif not _nan(r.macd_signal):
        out.append(("MACD is above its signal line.", 1) if r.macd > r.macd_signal
                   else ("MACD is below its signal line.", -1))
    if not _nan(r.rsi):
        if r.s_rsi > 0:
            out.append((f"RSI {r.rsi:.0f} is turning up from a pullback zone.", 1))
        elif r.s_rsi < 0:
            out.append((f"RSI {r.rsi:.0f} looks "
                        f"{'overextended' if r.rsi > 75 else 'weak and still falling'}.", -1))
        else:
            out.append((f"RSI {r.rsi:.0f} is neutral.", 0))
    if r.bull_div:
        out.append(("Bullish RSI divergence: price made a lower low but RSI made a higher low.", 1))
    if r.bear_div:
        out.append(("Bearish RSI divergence: price made a higher high but RSI made a lower high.", -1))
    if r.s_vol > 0:
        out.append((f"Buyers stepped in: volume is {r.rel_vol:.1f}× its 20-bar average on an up bar.", 1))
    elif r.s_vol < 0:
        out.append((f"Sellers in control: volume is {r.rel_vol:.1f}× average on a down bar.", -1))
    if not _nan(r.cmf) and r.s_flow != 0:
        out.append((f"Money flow (CMF {r.cmf:+.2f}) shows accumulation.", 1) if r.s_flow > 0
                   else (f"Money flow (CMF {r.cmf:+.2f}) shows distribution.", -1))
    if r.s_brk > 0 and _nan(r.res20):
        out.append(("Closed at a new high since listing.", 1))
    elif r.s_brk > 0:
        out.append(("Closed above its 20-bar high (breakout).", 1))
    elif r.s_brk < 0:
        out.append(("Closed below its 20-bar low (breakdown).", -1))
    if not _nan(r.rs) and r.s_rs != 0:
        out.append((f"Outperforming the market by {r.rs:+.0f} points over {RS_BARS} bars.", 1)
                   if r.s_rs > 0 else
                   (f"Lagging the market by {r.rs:+.0f} points over {RS_BARS} bars.", -1))
    if not _nan(r.bench_up):
        out.append(("Wider market is above its long-term average (supportive backdrop).", 1)
                   if r.bench_up else
                   ("Wider market is below its long-term average (most breakouts fail in "
                    "weak markets).", -1))
    if r.cdl_name:
        out.append((f"Latest candle: {r.cdl_name} ({candles.BIAS_WORD[int(r.cdl_bias)]}). "
                    "Candle patterns are context only and don't change the score.", int(r.cdl_bias)))
    held = gate_notes(d)
    if held:
        out.append((f"Held back from a higher rating (raw score {r.raw_score:+.1f}) because "
                    + "; ".join(held) + ".", 0))
    return out


# ----------------------------------------------------------------------------
# Breakout guidance
# ----------------------------------------------------------------------------
@dataclass
class Breakout:
    status: str
    tone: str  # buy / sell / wait
    advice: str
    resistance: float
    support: float
    notes: list[str] = field(default_factory=list)


def breakout_view(d: pd.DataFrame) -> Breakout:
    r = d.iloc[-1]
    c = r.close
    res = r.res20 if not _nan(r.res20) else r.prev_listing_high
    sup = r.sup20 if not _nan(r.sup20) else d["low"].iloc[:-1].min()
    rv = 0 if _nan(r.rel_vol) else r.rel_vol
    notes: list[str] = []
    if r["mode"] != "full":
        first = d.iloc[0]
        notes.append(
            f"Listed {len(d)} bars ago. First open {px(first.open)}, high since listing "
            f"{px(r.high_since_listing)}, now {(c / first.open - 1) * 100:+.1f}% since listing. "
            "New listings swing hard, so use smaller positions.")
        if c >= r.high_since_listing * 0.98:
            notes.append("Trading near its highest price since listing (price discovery). "
                         "There's no older resistance above, so the trailing stop matters most.")
    if not _nan(r.bb_bw_pct) and r.bb_bw_pct <= 0.10:
        notes.append("Bollinger Bands are in a squeeze (tightest 10% of the last 6 months). "
                     "A large move often follows, so watch the range edges closely.")
    if not _nan(r.from_high_pct) and r.from_high_pct >= -3 and r["mode"] == "full":
        notes.append(f"Within {abs(r.from_high_pct):.1f}% of its 1-year high: little overhead "
                     "supply from trapped buyers.")
    dist_res = (res - c) / c * 100

    if c > res and rv >= 1.5:
        b = Breakout("Breakout confirmed", "buy",
                     f"Closed above resistance {px(res)} on {rv:.1f}× volume. Safer entry: wait for a "
                     f"pullback that holds above {px(res)}. Aggressive entry: near the latest close.",
                     res, sup)
    elif c > res:
        b = Breakout("Breakout without volume", "wait",
                     f"Price is above {px(res)} but volume is only {rv:.1f}× average. Low-volume "
                     "breakouts often fail, so wait for a close with at least 1.5× volume.", res, sup)
    elif c < sup and rv >= 1.2:
        b = Breakout("Breakdown", "sell",
                     f"Closed below support {px(sup)} with heavy volume. Avoid new buys; holders "
                     "should review their stop.", res, sup)
    elif c < sup:
        b = Breakout("Weak breakdown", "sell",
                     f"Slipped below support {px(sup)} on light volume. Not confirmed yet, but avoid "
                     "buying until it reclaims that level.", res, sup)
    elif 0 <= dist_res <= 2:
        b = Breakout("Testing resistance", "wait",
                     f"Only {dist_res:.1f}% below resistance {px(res)}. Set an alert: a close above it "
                     "on 1.5× volume would confirm a breakout.", res, sup)
    else:
        b = Breakout("Inside range", "wait",
                     f"Trading between support {px(sup)} and resistance {px(res)}. "
                     "No breakout setup right now.", res, sup)
    b.notes = notes
    return b


# ----------------------------------------------------------------------------
# Entry / exit plan
# ----------------------------------------------------------------------------
@dataclass
class Plan:
    setup: str
    entry: float
    entry_zone: tuple[float, float]
    stop: float
    stop_basis: str
    target1: float
    target2: float
    trailing: float
    risk_per_unit: float
    units: float
    capital_needed: float
    risk_amount: float
    capped: bool
    exit_checks: list[tuple[str, bool]]
    buy_above: float = float("nan")        # confirmation trigger: trade above today's high
    max_chase: float = float("nan")        # don't buy above this: the stop gets too far away
    first_resistance: float = float("nan")
    resistance_name: str = ""
    rr_to_resistance: float = float("nan")
    grade: str = "C"
    grade_why: list[str] = field(default_factory=list)
    time_stop_bars: int = 15
    management: list[str] = field(default_factory=list)
    trigger_conflict: bool = False   # today's high already ran past the don't-chase line
    # v4.18 signal lock: the levels belong to the candle the BUY started on and do not move afterwards
    status: str = "NO SIGNAL"        # NEW / OPEN / PAUSED / T1 HIT / STOPPED / EXPIRED / NO SIGNAL
    locked: bool = False             # True = levels are fixed to the signal candle
    signal_date: str = ""            # the candle the BUY started on
    signal_age: int = 0              # completed candles since then
    status_note: str = ""            # one plain sentence: what the signal is doing now
    last_signal: str = ""            # with no signal now: what became of the previous one


def initial_stop(entry: float, atr: float, swing_low: float) -> tuple[float, str]:
    """2 ATR below entry, or just under the 10-bar swing low when that sits 1.5-3 ATR away."""
    if _nan(atr) or atr <= 0:
        return entry * 0.92, "8% (no ATR yet)"
    if not _nan(swing_low):
        s = swing_low - 0.25 * atr
        if entry - 3 * atr <= s <= entry - 1.5 * atr:
            return s, "just under the 10-bar swing low"
    return entry - 2 * atr, "2 × ATR"


LOCK_GAP = 2             # a BUY that dips under the line for up to this many candles and returns is the SAME signal


def _buy_runs(d: pd.DataFrame, gap: int = LOCK_GAP) -> list[tuple[int, int]]:
    """(first, last) candle of every signal: a stretch where the score stayed at BUY or better, oldest first.
    The score often dips just under BUY for a candle and comes back; that used to restart the plan at a new price.
    Stretches no more than `gap` candles apart are one signal, unless the score fell to SELL in between."""
    sc = np.nan_to_num(d["score"].to_numpy(float), nan=-99.0)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], (sc >= BUY).astype(int), [0]))))
    out: list[tuple[int, int]] = []
    for a, b in zip(edges[::2], edges[1::2]):
        a, b = int(a), int(b) - 1
        if out and a - out[-1][1] - 1 <= gap and sc[out[-1][1] + 1:a].min() > SELL:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _outcome(d: pd.DataFrame, i0: int, stop: float, t1: float, bars: int, upto: int | None = None) -> tuple[str, int]:
    """What the candles after signal candle i0 did to a plan: ("STOPPED" | "T1 HIT" | "EXPIRED" | "OPEN", candle).
    A candle that touches both the stop and target 1 counts as the stop (a daily candle can't show which came first)."""
    lo, hi = d["low"].to_numpy(float), d["high"].to_numpy(float)
    end = len(d) - 1 if upto is None else min(upto, len(d) - 1)
    for m in range(i0 + 1, end + 1):
        if lo[m] <= stop:
            return "STOPPED", m
        if hi[m] >= t1:
            return "T1 HIT", m
        if m - i0 >= bars:
            return "EXPIRED", m
    return "OPEN", end


def trade_plan(d: pd.DataFrame, account: float, risk_pct: float, market: Market = PSX,
               max_pos_pct: float = 25.0, lock: bool = True) -> Plan:
    """The entry / stop / target plan.

    v4.18: the plan is LOCKED to the candle the BUY started on. Before, entry was simply the latest price, so the
    whole plan slid with the market: a buy "at 0.23" became a buy "at 0.12" once the coin had fallen, and the first
    plan was never marked as a loss. Now, while the score stays at BUY, entry, stop and targets are the ones worked
    out on the first BUY candle, and the later candles are replayed against them: OPEN, T1 HIT, STOPPED or EXPIRED.
    A stopped signal stays stopped; a new entry needs a new BUY. A dip of the score under BUY for up to LOCK_GAP
    candles does not restart the plan (status PAUSED); a longer one, or a fall to SELL, cancels the signal.
    With no BUY the levels are a reference from the last candle (status NO SIGNAL), never an entry.
    lock=False gives the old sliding plan (used internally to work the levels out on one candle)."""
    if not lock or len(d) < 2 or "score" not in d:
        return _plan_at(d, account, risk_pct, market, max_pos_pct)
    n, runs = len(d), _buy_runs(d)
    when = lambda i: str(pd.Timestamp(d["date"].iloc[i]).date())               # noqa: E731
    sc_ = np.nan_to_num(d["score"].to_numpy(float), nan=-99.0)
    paused = bool(runs and 0 < n - 1 - runs[-1][1] <= LOCK_GAP and sc_[runs[-1][1] + 1:].min() > SELL)
    if runs and (runs[-1][1] == n - 1 or paused):                               # a signal is on (or on hold)
        i0 = runs[-1][0]
        if i0 == n - 1:
            pl = _plan_at(d, account, risk_pct, market, max_pos_pct)
            return replace(pl, status="NEW", locked=True, signal_date=when(i0), signal_age=0,
                           status_note=f"New signal on {when(i0)}. These levels are now fixed: they will not follow "
                                       "the price up or down.")
        base = _plan_at(d.iloc[:i0 + 1], account, risk_pct, market, max_pos_pct)
        now = _plan_at(d, account, risk_pct, market, max_pos_pct)            # for what must stay current
        state, m = _outcome(d, i0, base.stop, base.target1, base.time_stop_bars)
        c = float(d["close"].iloc[-1])
        grade, why = base.grade, list(base.grade_why)
        if now.grade == "No trade" and grade != "No trade":
            grade, why = "No trade", list(now.grade_why)
        head = f"Signal of {when(i0)} (entry {px(base.entry)}, stop {px(base.stop)}, T1 {px(base.target1)})"
        if state == "STOPPED":
            grade = "No trade"
            note = (f"{head} was STOPPED OUT on {when(m)}. That trade is a loss and it is closed. Do not buy lower "
                    "on this signal: a new entry needs a new BUY signal.")
            why.insert(0, f"this signal's stop {px(base.stop)} was hit on {when(m)}")
        elif state == "T1 HIT":
            grade = "No trade"
            trail = (f", trail the rest under {px(now.trailing)}" if not _nan(now.trailing) and base.entry < now.trailing < c
                     else "")
            note = (f"{head} reached target 1 on {when(m)}. If you hold: half is booked, stop at your entry{trail}. "
                    "Too late for a new entry.")
            why.insert(0, f"target 1 was already reached on {when(m)}: too late to enter")
        elif state == "EXPIRED":
            grade = "No trade"
            note = (f"{head} did not reach target 1 within {base.time_stop_bars} candles: time stop. If you hold, "
                    "exit at the close. No new entry on this signal.")
            why.insert(0, f"time stop: {base.time_stop_bars} candles without target 1")
        elif paused:
            state, grade = "PAUSED", "No trade"
            left = LOCK_GAP - (n - 1 - runs[-1][1])
            note = (f"{head} is ON HOLD: the score dipped under Buy, so no new entry today. The levels stay as they "
                    f"are. " + (f"If the score is back at Buy within {left} candle{'s' if left != 1 else ''}, the same "
                                "signal continues; otherwise it is cancelled." if left > 0 else
                                "If the score is not back at Buy on the next candle, the signal is cancelled.")
                    + f" If you hold: your stop stays at {px(base.stop)}.")
            why.insert(0, "score dipped under Buy: signal on hold")
        else:
            late = c > base.max_chase
            note = (f"{head} is OPEN, {n - 1 - i0} candle{'s' if n - 1 - i0 != 1 else ''} old. Price {px(c)} is "
                    f"{(c / base.entry - 1) * 100:+.1f}% from the entry. "
                    + (f"That is above the don't-chase line {px(base.max_chase)}: do not buy here, only on a "
                       f"pull-back into {px(base.entry_zone[0])}–{px(base.entry_zone[1])}." if late else
                       "The levels are fixed and do not follow the price."))
        return replace(base, grade=grade, grade_why=why, exit_checks=now.exit_checks, trailing=now.trailing,
                       first_resistance=now.first_resistance, resistance_name=now.resistance_name,
                       rr_to_resistance=((now.first_resistance - base.entry) / base.risk_per_unit
                                         if base.risk_per_unit > 0 and not _nan(now.first_resistance) else float("nan")),
                       status=state, locked=True, signal_date=when(i0), signal_age=n - 1 - i0, status_note=note)
    pl = _plan_at(d, account, risk_pct, market, max_pos_pct)                   # no BUY now: reference levels only
    last = ""
    if runs:
        a, b = runs[-1]
        try:
            old = _plan_at(d.iloc[:a + 1], account, risk_pct, market, max_pos_pct)
            state, m = _outcome(d, a, old.stop, old.target1, old.time_stop_bars, upto=b + 1)
            c = float(d["close"].iloc[-1])
            if state == "STOPPED":
                did = f"was stopped out at {px(old.stop)} on {when(m)} (a loss)"
            elif state == "T1 HIT":
                did = f"reached target 1 {px(old.target1)} on {when(m)}"
            elif state == "EXPIRED":
                did = f"ran {old.time_stop_bars} candles without reaching target 1 (time stop on {when(m)})"
            else:
                cb = float(d["close"].iloc[min(b + 1, n - 1)])
                did = (f"was cancelled on {when(min(b + 1, n - 1))} when the score fell under Buy "
                       f"(close {px(cb)}, {(cb / old.entry - 1) * 100:+.1f}% from the entry)")
            last = (f"Last signal: {when(a)}, entry {px(old.entry)}, stop {px(old.stop)}. It {did}. "
                    f"Price now {px(c)} ({(c / old.entry - 1) * 100:+.1f}%).")
        except Exception:
            last = ""
    return replace(pl, status="NO SIGNAL", locked=False, last_signal=last,
                   status_note="No buy signal now. The levels shown are only a reference worked out from the last "
                               "completed candle; they change every candle and are not an entry.")


def _plan_at(d: pd.DataFrame, account: float, risk_pct: float, market: Market = PSX,
             max_pos_pct: float = 25.0) -> Plan:
    """The plan worked out on the LAST candle of `d` (entry = that candle's close)."""
    r = d.iloc[-1]
    atr, c = r.atr, r.close
    res = r.res20 if not _nan(r.res20) else r.prev_listing_high
    if not _nan(res) and c > res:
        setup, zone = "Breakout entry", (res, c)
    elif c > r.trend_ref and (_nan(r.sma50) or c > r.sma50):
        setup = "Pullback entry in an uptrend"
        ema = r.ema20 if not _nan(r.ema20) else c
        zone = (min(ema, c), max(ema, c) + 0.25 * atr)
    else:
        setup, zone = "No clean setup (levels shown for reference only)", (c - 0.5 * atr, c)
    entry = c
    atr_stop = atr
    if GUARDS:                                   # v4.7: one spike candle must not set a -65% stop
        ra = guards.robust_atr(d).iloc[-1]
        if not _nan(ra) and ra > 0:
            atr_stop = min(atr, ra) if not _nan(atr) else ra
    stop, basis = initial_stop(entry, atr_stop, r.swing_low10)
    risk = entry - stop
    if risk > 0 and zone[0] < stop + 0.5 * risk:
        # v4.19: after a spike the 20-bar EMA sits far under the price, and the "buy zone" used to reach below the
        # stop itself (PORTAL 31 May 2026: zone 0.0138 - 0.0324 with the stop at 0.0306). The zone now ends half a
        # risk above the stop.
        zone = (min(stop + 0.5 * risk, entry), zone[1])
    wide, stop_pct = guards.stop_too_wide(entry, stop, market.key)
    t1, t2 = entry + SWING_T1_R * risk, entry + SWING_T2_R * risk
    risk_amt = account * risk_pct / 100
    units = risk_amt / risk if risk > 0 else 0.0
    cap_units = account * max_pos_pct / 100 / entry if entry > 0 else 0.0
    capped = units > cap_units
    units = min(units, cap_units)
    units = math.floor(units * 1e6) / 1e6 if market.fractional else float(int(units))

    rsi_hot = d["rsi"].tail(5).max() > 70
    checks: list[tuple[str, bool]] = []
    for v, txt in [(r.chandelier, "Close below chandelier trailing stop ({})"),
                   (r.sma50, "Close below 50-bar average ({})"),
                   (r.ema20 if _nan(r.sma50) else np.nan, "Close below 20-bar EMA ({})"),
                   (r.sup20, "Close below 20-bar support ({})")]:
        if not _nan(v):
            checks.append((txt.format(px(v)), bool(c < v)))
    if not _nan(r.supertrend):
        checks.insert(1, (f"Supertrend has flipped down (line at {px(r.supertrend)})", bool(r.st_dir < 0)))
    if not _nan(r.macd_signal):
        checks.append((f"MACD bearish crossover in the last {TRIGGER_BARS} bars", bool(r.macd_cross_dn)))
    if not _nan(r.rsi) and len(d) > 1:
        checks.append(("RSI was above 70 and is now falling",
                       bool(rsi_hot and r.rsi < d["rsi"].iloc[-2])))
    checks.append(("Bearish RSI divergence at the highs", bool(r.bear_div)))
    checks.append(("Bearish candle pattern on the latest bar"
                   + (f" ({r.cdl_name})" if r.cdl_bias < 0 else ""), bool(r.cdl_bias < 0)))
    trailing = r.chandelier if not _nan(r.chandelier) else stop

    # Confirmation trigger and the "don't chase" line
    a = atr if not _nan(atr) and atr > 0 else entry * 0.02
    buy_above = float(r.high + 0.1 * a)
    max_chase = float(max(zone[1], entry) + 1.0 * a)

    # Nearest overhead resistance between entry and target 2
    hi55 = d["high"].rolling(55, min_periods=20).max().shift(1).iloc[-1]
    cands = [("20-bar high", r.res20), ("55-bar high", hi55), ("1-year high", r.high_1y),
             ("high since listing", r.prev_listing_high)]
    above = [(n, float(v)) for n, v in cands if not _nan(v) and v > entry * 1.003]
    res_name, res_lvl = min(above, key=lambda x: x[1]) if above else ("", float("nan"))
    rr_res = (res_lvl - entry) / risk if risk > 0 and not _nan(res_lvl) else float("nan")

    # Setup quality grade
    pts, why = 0, []
    sc = r.score
    if not _nan(sc) and sc >= BUY_STRONG:
        pts += 2; why.append("Strong buy score")
    elif not _nan(sc) and sc >= BUY:
        pts += 1; why.append("Buy score")
    else:
        why.append("score below Buy")
    if bool(r.trigger):
        pts += 1; why.append("fresh trigger")
    if not bool(r.g_extended):
        pts += 1; why.append("not stretched")
    else:
        why.append("stretched above the 20-bar EMA")
    if _nan(rr_res) or rr_res >= 1.5:
        pts += 1; why.append("room to run before resistance")
    else:
        why.append(f"resistance only {rr_res:.1f}R away")
    hard_wide = GUARDS and wide and (GUARD_MODE == "block" or _nan(stop_pct) or stop <= 0)
    if GUARDS and wide:
        why.append(f"stop {stop_pct:.0f}% away (over {guards.MAX_STOP_PCT.get(market.key, 15):.0f}%): use a small size"
                   if not _nan(stop_pct) else "no valid stop")
    if bool(r.g_downtrend) or _nan(sc) or sc < BUY or hard_wide:
        grade = "No trade"
    else:
        grade = "A" if pts >= 5 else "B" if pts >= 4 else "C"

    tstop = 10 if market.key == "crypto" else 15
    conflict = buy_above > max_chase
    entry_step = (
        f"Entry: today's high ({px(buy_above)}) is already above the don't-chase line ({px(max_chase)}), "
        f"so don't buy a move above it. Only buy a pullback inside {px(zone[0])}–{px(zone[1])}."
        if conflict else
        f"Entry: buy inside {px(zone[0])}–{px(zone[1])}, or on a trade above {px(buy_above)} "
        "(today's high) for confirmation. Skip it if it opens above "
        f"{px(max_chase)}: the stop would be too far away.")
    mgmt = [
        entry_step,
        f"Place the stop at {px(stop)} as soon as you're filled. Never move it down.",
        f"At Target 1 ({px(t1)}) sell half to book profit, then move the stop up to your entry "
        "price, so the rest of the trade can't turn into a loss.",
        f"Let the other half run toward Target 2 ({px(t2)}), trailing the stop with the "
        f"chandelier line (now {px(trailing)}) at each close.",
        f"Time stop: if Target 1 hasn't come within {tstop} bars, exit at the close. "
        "Capital stuck in a dead trade is a cost.",
    ]
    if not _nan(res_lvl) and res_lvl < t1:
        mgmt.insert(3, f"The {res_name} at {px(res_lvl)} sits below Target 1. Expect selling there; "
                       "booking a third at that level is reasonable.")
    return Plan(setup, entry, zone, stop, basis, t1, t2, trailing, risk, units,
                units * entry, units * risk, capped, checks, buy_above, max_chase,
                res_lvl, res_name, rr_res, grade, why, tstop, mgmt, trigger_conflict=conflict)


# ----------------------------------------------------------------------------
# Backtest (long only, acts on the NEXT bar's open, no look-ahead)
# ----------------------------------------------------------------------------
def backtest(d: pd.DataFrame, market: Market = PSX,
             buy_th: float = BUY_STRONG) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    cost = market.cost_per_side
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sc, atr = d["score"].to_numpy(float), d["atr"].to_numpy(float)
    ch, sw = d["chandelier"].to_numpy(float), d["swing_low10"].to_numpy(float)
    dates = d["date"].to_numpy()
    n = len(d)
    trades, equity = [], np.full(n, np.nan)
    cash = 1.0
    in_pos = want_in = want_out = False
    entry_px = stop = 0.0
    entry_i = bars_in = 0
    prev = np.nan

    def close_trade(i, price, reason):
        nonlocal cash, in_pos
        ret = (price / entry_px) * (1 - cost) ** 2 - 1
        cash *= 1 + ret
        trades.append(dict(entry_date=dates[entry_i], entry=entry_px, exit_date=dates[i],
                           exit=price, ret_pct=ret * 100, bars=i - entry_i, reason=reason))
        in_pos = False

    for i in range(n):
        if in_pos:
            if want_out:
                close_trade(i, o[i], "Exit signal")
            else:
                if not np.isnan(ch[i - 1]):
                    stop = max(stop, ch[i - 1])          # trail with yesterday's level
                if o[i] <= stop:
                    close_trade(i, o[i], "Stop (gap)")
                elif l[i] <= stop:
                    close_trade(i, stop, "Stop")
        elif want_in and i > 0:
            entry_px, entry_i, in_pos = o[i], i, True
            stop, _ = initial_stop(entry_px, atr[i - 1], sw[i - 1])
            if l[i] <= stop:
                close_trade(i, stop, "Stop")
        want_in = want_out = False
        if in_pos:
            bars_in += 1
        s = sc[i]
        if not np.isnan(s):
            if in_pos and s <= SELL:
                want_out = True
            elif not in_pos and s >= buy_th and (np.isnan(prev) or prev < buy_th):
                want_in = True
            equity[i] = cash * (c[i] / entry_px) * (1 - cost) if in_pos else cash
        prev = s
    if in_pos:
        ret = (c[-1] / entry_px) * (1 - cost) - 1
        trades.append(dict(entry_date=dates[entry_i], entry=entry_px, exit_date=dates[-1],
                           exit=c[-1], ret_pct=ret * 100, bars=n - 1 - entry_i, reason="Open"))

    t = pd.DataFrame(trades)
    valid = ~np.isnan(equity)
    eq = pd.DataFrame({"date": d["date"][valid], "strategy": equity[valid]})
    if len(eq):
        eq["buy_hold"] = c[valid] / c[valid][0]
        bh = (eq.buy_hold.iloc[-1] - 1) * 100
        total = (eq.strategy.iloc[-1] - 1) * 100
        max_dd = ((eq.strategy / eq.strategy.cummax()) - 1).min() * 100
        bh_dd = ((eq.buy_hold / eq.buy_hold.cummax()) - 1).min() * 100
        exposure = bars_in / len(eq) * 100
    else:
        bh = total = max_dd = bh_dd = exposure = 0.0
    stats = dict(trades=len(t), win_rate=0.0, avg=0.0, avg_win=0.0, avg_loss=0.0,
                 profit_factor=None, total=total, buy_hold=bh, max_dd=max_dd,
                 buy_hold_dd=bh_dd, exposure=exposure, avg_bars=0.0)
    if not t.empty:
        wins, losses = t[t.ret_pct > 0].ret_pct, t[t.ret_pct <= 0].ret_pct
        stats.update(
            win_rate=len(wins) / len(t) * 100, avg=t.ret_pct.mean(),
            avg_win=wins.mean() if len(wins) else 0.0,
            avg_loss=losses.mean() if len(losses) else 0.0,
            profit_factor=(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else None,
            avg_bars=t.bars.mean())
    return t, stats, eq


# ----------------------------------------------------------------------------
# Accuracy: how often were the signals right?
# ----------------------------------------------------------------------------
HORIZONS = (5, 10, 20)
LABELS = ["Strong buy", "Buy", "Wait", "Exit / avoid", "Strong exit"]


def signal_events(d: pd.DataFrame) -> pd.DataFrame:
    """One row per FRESH signal (the first bar a label appears), with what price did next.

    Returns are measured from the next bar's open, which is the first price you
    could really have traded at, to the close N bars after the signal.
    """
    lab = d["score"].map(lambda s: label_for(s)[0])
    fresh = (lab != lab.shift(1)) & d["score"].notna()
    entry = d["open"].shift(-1)
    out = pd.DataFrame({"date": d["date"], "label": lab})
    for n in HORIZONS:
        out[f"f{n}"] = (d["close"].shift(-n) / entry - 1) * 100
    return out[fresh].reset_index(drop=True)


def baseline_events(d: pd.DataFrame) -> pd.DataFrame:
    """The same forward returns for every bar: what a signal has to beat."""
    entry = d["open"].shift(-1)
    out = pd.DataFrame({"label": "Any day (baseline)"}, index=d.index)
    for n in HORIZONS:
        out[f"f{n}"] = (d["close"].shift(-n) / entry - 1) * 100
    return out[d["score"].notna()]


def accuracy_table(events: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Per label: how often it was right. Buy labels are right when price rose,
    exit labels when price fell. 'Wait' has no right answer, so it shows % up."""
    rows = []
    b10 = baseline["f10"].dropna()
    rows.append(dict(signal="Any day (baseline)", meaning="price higher", count=len(b10),
                     **{f"right_{n}": (baseline[f"f{n}"].dropna() > 0).mean() * 100 for n in HORIZONS},
                     avg_10=b10.mean() if len(b10) else np.nan))
    for lab in LABELS:
        ev = events[events.label == lab]
        down = lab in ("Exit / avoid", "Strong exit")
        row = dict(signal=lab, meaning="price lower" if down else "price higher", count=len(ev))
        for n in HORIZONS:
            f = ev[f"f{n}"].dropna()
            row[f"right_{n}"] = ((f < 0) if down else (f > 0)).mean() * 100 if len(f) else np.nan
        f10 = ev["f10"].dropna()
        row["avg_10"] = f10.mean() if len(f10) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a true win rate given `wins` out of `n` (in %)."""
    if n == 0:
        return 0.0, 100.0
    p = wins / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, (mid - half) * 100), min(100.0, (mid + half) * 100)


def trade_summary(rets: list[float]) -> dict:
    """Win rate and the numbers that matter more than win rate, from trade returns (%)."""
    n = len(rets)
    wins = [x for x in rets if x > 0]
    losses = [x for x in rets if x <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    lo, hi = wilson(len(wins), n)
    need = abs(avg_loss) / (avg_win + abs(avg_loss)) * 100 if (avg_win + abs(avg_loss)) > 0 else None
    pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) < 0 else None
    avg = sum(rets) / n if n else 0.0
    if n < 30:
        verdict, tone = "Too few trades to judge", "wait"
        why = (f"Only {n} trades. With so few, luck decides the result. At least 30, ideally 100+, "
               "are needed before a win rate means anything.")
    elif avg > 0 and (pf or 0) >= 1.3:
        verdict, tone = "The rules showed an edge here", "buy"
        why = ("Gains clearly outweighed losses after costs in this period. That is evidence, "
               "not a promise: markets change.")
    elif avg > 0:
        verdict, tone = "Slightly profitable, weak edge", "wait"
        why = "Barely ahead after costs. A small change in the market could erase it."
    else:
        verdict, tone = "No edge shown in this period", "sell"
        why = ("The rules lost money after costs here. Don't trade them with real money in this "
               "market until that changes.")
    return dict(trades=n, wins=len(wins), win_rate=len(wins) / n * 100 if n else 0.0, lo=lo, hi=hi,
                avg=avg, avg_win=avg_win, avg_loss=avg_loss, profit_factor=pf, breakeven=need,
                payoff=avg_win / abs(avg_loss) if avg_loss < 0 else None,
                verdict=verdict, tone=tone, why=why)


def analyse(df: pd.DataFrame, market: Market = PSX,
            bench: pd.DataFrame | None = None) -> pd.DataFrame:
    return score_frame(add_indicators(df, market, bench), market)


def _quick_fields(d: pd.DataFrame, r) -> dict:
    """v4.7.1: for a coin the pump guard flags, the quick-profit plan (quickprofit.py) replaces the swing plan."""
    if not bool(r.get("g_pump", False)):
        return {}
    try:
        import quickprofit as qp
        size, g1, g2, ml = qp.DEFAULT
        bench = (d[["date", "bench_close"]].rename(columns={"bench_close": "close"}).dropna()
                 if "bench_close" in d else None)
        p = qp.plan(d, "", size, g1, g2, ml, None if _nan(r.bench_up) else bool(r.bench_up),
                    bench=bench if bench is not None and len(bench) > qp.BTC_MA else None)
    except Exception:
        return {}
    if not p.get("ok"):
        return {}
    b = p["best"]
    return dict(q_grade=p.get("grade", "?"), q_buy=p["buy"], q_t1=p["t1"], q_t2=p["t2"], q_stop=p["stop"], q_market_buy=p["market_buy"],
                q_n=int(b["n"]), q_tp1=b["tp1"], q_avg=b["avg"], q_size=size, q_g1=g1, q_g2=g2, q_loss=ml,
                q_warn=" ".join(p["warnings"]))


def buy_run(d: pd.DataFrame) -> dict:
    """v4.9.2: how old today's BUY is and how far price moved since it started (so late entries can be flagged).
    buy_age = completed candles since the score first reached BUY in the current run (0 = new today)."""
    sc = d["score"].to_numpy(float)
    if len(sc) == 0 or not np.isfinite(sc[-1]) or sc[-1] < BUY:
        return dict(buy_age=None, buy_start_close=None, run_pct=None, run_atr=None)
    i = len(sc) - 1
    while i > 0 and np.isfinite(sc[i - 1]) and sc[i - 1] >= BUY:
        i -= 1
    c0, c = float(d.close.iloc[i]), float(d.close.iloc[-1])
    atr = float(d.atr.iloc[-1]) if not _nan(d.atr.iloc[-1]) else float("nan")
    return dict(buy_age=int(len(sc) - 1 - i), buy_start_close=c0, run_pct=(c / c0 - 1) * 100,
                run_atr=(c - c0) / atr if atr and atr > 0 else None)


def snapshot(d: pd.DataFrame) -> dict:
    """Compact numeric summary used by the scanner and the AI analyst."""
    r = d.iloc[-1]
    label, tone = label_for(r.score)
    b = breakout_view(d)

    def f(x, n=2):
        if _nan(x):
            return None
        x = float(x)
        if abs(x) >= 0.01 or x == 0:
            return round(x, n if abs(x) >= 1 else max(n, 4))
        return float(f"{x:.6g}")

    return dict(
        date=str(r.date.date()), close=f(r.close), change_pct=f(r.chg_pct, 2),
        score=f(r.score, 1), raw_score=f(r.raw_score, 1), signal=label, tone=tone,
        fresh_trigger=bool(r.trigger), held_back_by=gate_notes(d), breakout=b.status,
        rsi=f(r.rsi, 1), adx=f(r.adx, 1), plus_di=f(r.pdi, 1), minus_di=f(r.mdi, 1),
        macd=f(r.macd, 4), macd_signal=f(r.macd_signal, 4), cmf=f(r.cmf, 3),
        weekly_trend={1: "up", -1: "down"}.get(None if _nan(r.wk_trend) else int(r.wk_trend), "flat"),
        supertrend="up" if r.st_dir > 0 else "down" if r.st_dir < 0 else None,
        ema20=f(r.ema20), sma50=f(r.sma50), sma200=f(r.sma200), atr=f(r.atr),
        atr_pct=f(r.atr / r.close * 100, 2) if not _nan(r.atr) else None,
        rel_volume=f(r.rel_vol), traded_value=f(r.traded_value, 0),
        resistance=f(b.resistance), support=f(b.support),
        from_1y_high_pct=f(r.from_high_pct, 1), rel_strength=f(r.rs, 1),
        market_up=None if _nan(r.bench_up) else bool(r.bench_up),
        pump_block=bool(r.get("g_pump", False)), market_block=bool(r.get("g_market_block", False)),
        guard_why="; ".join(guards.why(r)) if bool(r.get("g_pump", False)) else "",
        psx_trap=bool(r.get("g_psx_trap", False)) and PSX_TRAPS != "off",
        psx_trap_block=bool(r.get("g_psx_trap", False)) and PSX_TRAPS == "block",
        psx_trap_why="; ".join(psxguard.why(r)) if bool(r.get("g_psx_trap", False)) else "",
        typical_value=f(r.get("typical_value", np.nan), 0),
        **_quick_fields(d, r),
        **buy_run(d),
        btc_grade=("A" if r.get("bench_up20") == 1 else "B" if r.get("bench_up20") == 0 else ""),
        bull_divergence=bool(r.bull_div), bear_divergence=bool(r.bear_div),
        bollinger_squeeze=bool(not _nan(r.bb_bw_pct) and r.bb_bw_pct <= 0.10),
        candle=r.cdl_name or None, candle_bias=candles.BIAS_WORD[int(r.cdl_bias)] if r.cdl_name else None,
        dist_to_resistance_pct=f((b.resistance - r.close) / r.close * 100, 2),
        trading_days=len(d), data_mode=r["mode"], trend_reference=r.trend_kind,
        listing_open=None if r["mode"] == "full" else f(d.iloc[0].open),
        since_listing_pct=None if r["mode"] == "full" else f((r.close / d.iloc[0].open - 1) * 100),
    )
