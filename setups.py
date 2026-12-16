"""Top setups engine: one ranked, LIVE list of the best long trades across every plan Mizan makes.

Where the old "Top setups now" panel only sorted engine BUY rows by score, this module:

1. Collects candidates from all three planners on every scanned symbol:
     * Swing    - Mizan engine plan (buy zone, trigger, don't-chase line, stop, T1, T2)
     * Pro      - the Pro desk's best setup (pullback, breakout, squeeze, ...), with its replay on the
                  symbol's own history (T1-first %, cases, average R)
     * Day      - the day-trade planner's next-session plan (odds measured on the symbol's own history)
2. Scores each one 0-100 (setup QUALITY, a ranking, not a win chance) from seven parts:
     edge      tested T1-first % minus the win % this plan needs to break even after costs,
               shrunk toward neutral when there are few past cases
     trend     engine score, Pro technical rating, weekly trend
     reward    reward:risk to T1 after costs
     volume    relative volume, or today's live volume pace (PSX board) when it is available
     timing    where the LIVE price is against the plan (triggered / in zone / near / waiting / extended)
     room      distance to the next resistance compared with the distance to T1
     agree     how many planners say BUY on the same symbol (confluence)
   minus penalties: thin trading, near PSX's +10% upper lock, overbought, market downtrend,
   Pro verdict AVOID/SELL.
3. Adds the live layer: distance to entry, open R since the trigger, position in today's range,
   volume pace for the session so far.
4. Picks the top list with a sector cap (PSX) so the list isn't three cement stocks moving together.

Pure functions only (no Streamlit), so it is unit-tested in tests/test_setups.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import psxguard

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
WEIGHTS = dict(edge=25, trend=20, reward=12, volume=10, timing=18, room=8, agree=7)   # sums to 100
NEAR_PCT = 1.5                # live price within this % below the trigger = NEAR ENTRY
MIN_LIQUID = {"psx": 5_000_000.0, "crypto": 2_000_000.0}     # 20-day average traded value per day
UPPER_LOCK = {"psx": 10.0, "crypto": np.inf}                 # PSX daily price limit, %
LOCK_WARN = 8.5               # live change at/above this on PSX = near the upper lock: don't chase
FEW_CASES = 15                # under this many past cases the edge counts for little
GRADES = ((80, "A+"), (70, "A"), (60, "B"), (50, "C"))
PSX_OPEN_MIN, PSX_CLOSE_MIN = 9 * 60 + 30, 15 * 60 + 30

STATUS_ORDER = {"ENTRY TRIGGERED": 0, "IN BUY ZONE": 1, "NEAR ENTRY": 2, "WAITING": 3, "NO LIVE PRICE": 4,
                "EXTENDED": 5, "ALREADY MOVED": 7, "AT TARGET 1": 8, "STOP HIT": 9}
LATE_ATR = 2.0                # v4.9.2: up this many daily ATRs since the signal started = ALREADY MOVED (don't chase)
FRESH_DAYS = 1                # signal started on the last completed candle or the one before = NEW
STATUS_TONE = {"ENTRY TRIGGERED": "buy", "IN BUY ZONE": "buy", "NEAR ENTRY": "wait", "WAITING": "", "ALREADY MOVED": "wait",
               "NO LIVE PRICE": "", "EXTENDED": "wait", "AT TARGET 1": "", "STOP HIT": "sell"}
TIMING_SCORE = {"ENTRY TRIGGERED": 1.0, "IN BUY ZONE": 0.9, "NEAR ENTRY": 0.65, "WAITING": 0.3,
                "NO LIVE PRICE": 0.45, "EXTENDED": 0.05, "ALREADY MOVED": 0.0}
SOURCES = ("Swing", "Pro", "Day", "Quick")
MAIN_SOURCES = ("Swing", "Pro", "Day")     # v4.9.1: "All" / "Ready now" lists; Quick only shows in its own tab
GUARDS = True                 # v4.7 risk guards (see blocked())
GUARD_MODE = "warn"           # v4.9.1: "warn" = keep every coin, add warnings; "block" = v4.7 behaviour


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _ok(*xs) -> bool:
    return all(np.isfinite(_f(x)) for x in xs)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else np.nan


def breakeven(entry: float, tp: float, sl: float, cost: float = 0.0) -> float:
    """Win % needed to break even when every trade ends at TP or SL, after costs on both sides."""
    if not _ok(entry, tp, sl):
        return np.nan
    gain = tp * (1 - cost) - entry * (1 + cost)
    lose = entry * (1 + cost) - sl * (1 - cost)
    if lose <= 0:
        return np.nan
    return 100.0 if gain <= 0 else lose / (gain + lose) * 100


def rr_after_costs(entry: float, tp: float, sl: float, cost: float = 0.0) -> float:
    if not _ok(entry, tp, sl):
        return np.nan
    gain = tp * (1 - cost) - entry * (1 + cost)
    lose = entry * (1 + cost) - sl * (1 - cost)
    return gain / lose if lose > 0 else np.nan


def grade_for(q: float) -> str:
    if not np.isfinite(_f(q)):
        return "—"
    for lo, g in GRADES:
        if q >= lo:
            return g
    return "D"


# ---------------------------------------------------------------------------
# Session clock (PSX volume pace)
# ---------------------------------------------------------------------------
def session_fraction(market: str, now: pd.Timestamp | None = None) -> float:
    """Share of today's session already traded (0-1). PSX 09:30-15:30 PKT Mon-Fri; crypto = rolling 24 h = 1."""
    if market == "crypto":
        return 1.0
    now = (now if now is not None else pd.Timestamp.now(tz="Asia/Karachi")).tz_convert("Asia/Karachi")
    if now.weekday() >= 5:
        return 1.0
    m = now.hour * 60 + now.minute + now.second / 60
    if m <= PSX_OPEN_MIN:
        return 0.0
    return min(1.0, (m - PSX_OPEN_MIN) / (PSX_CLOSE_MIN - PSX_OPEN_MIN))


# ---------------------------------------------------------------------------
# 1) Candidates
# ---------------------------------------------------------------------------
def _col(df: pd.DataFrame, c: str, default=np.nan) -> pd.Series:
    if c in df:
        return df[c]
    return pd.Series([default] * len(df), index=df.index)


def _yes(x) -> bool:
    """True only for a real True (NaN / None / missing = False)."""
    try:
        return bool(x) and not (isinstance(x, float) and np.isnan(x))
    except (TypeError, ValueError):
        return False


TREND_GATE = True      # v4.19: a symbol whose daily trend is DOWN gives no buy plan from any planner


def blocked(r, market: str | None = None) -> str:
    """v4.7: why a radar row may not produce ANY buy plan ('' = allowed). Pump guard (guards.py) for every market;
    crypto also stops when BTC is below its trend (the Pro desk already required RISK-ON)."""
    if _yes(r.get("psx_trap_block")):
        return "PSX trap: " + str(r.get("psx_trap_why") or "lock day / spike / failed breakout")
    if _yes(r.get("pump_block")):
        return "pump guard: " + str(r.get("guard_why") or "recent spike")
    mu = r.get("market_up")
    down = mu is not None and not (isinstance(mu, float) and np.isnan(mu)) and not bool(mu)
    if _yes(r.get("market_block")) or (market == "crypto" and down):
        return "crypto market risk-off (BTC below its trend)"
    return ""


def candidates(df: pd.DataFrame, cost: float = 0.002, market: str | None = None) -> pd.DataFrame:
    """One row per (symbol, planner) that says BUY. Columns: symbol, source, setup, lo, hi, trigger, chase,
    entry, stop, t1, t2, win, n, avg_r + every column of the radar row (prefixed by nothing)."""
    if df is None or df.empty:
        return pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        if TREND_GATE and _f(r.get("trend_state"), 0.0) < 0:
            continue          # v4.19: daily trend down (verdict.trend): no Swing, Pro, Day or Quick plan; the row says why
        why_blocked = blocked(r, market) if GUARDS else ""
        if GUARDS and _yes(r.get("psx_trap_block")):
            continue          # v4.14 (the ANL case): no Swing, Pro or Day plan on a PSX trap; the radar row says why
        if why_blocked or _yes(r.get("pump_block")):
            # v4.7.1: a pump coin gets the QUICK-PROFIT plan (quickprofit.py), shown in the Quick tab
            if _yes(r.get("pump_block")) and _ok(r.get("q_buy"), r.get("q_stop"), r.get("q_t1")):
                qb = _f(r.get("q_buy"))
                mb = _yes(r.get("q_market_buy"))
                loss = _f(r.get("q_loss"), 5.0)
                rows.append({**r.to_dict(), "source": "Quick",
                             "setup": f"Quick profit [grade {r.get('q_grade', '?')}]: +${_f(r.get('q_g1'), 5):.0f} / "
                                      f"+${_f(r.get('q_g2'), 10):.0f} on ${_f(r.get('q_size'), 40):.0f}"
                                      + (" (half size: BTC falling)" if r.get("q_grade") == "B" else ""),
                             "p_entry": qb, "p_lo": qb * 0.97, "p_hi": qb * (1.01 if mb else 1.0),
                             "p_trigger": np.nan, "p_chase": np.nan, "p_stop": _f(r.get("q_stop")),
                             "p_t1": _f(r.get("q_t1")), "p_t2": _f(r.get("q_t2")), "p_win": _f(r.get("q_tp1")),
                             "p_n": int(_f(r.get("q_n"), 0)),
                             "p_avg_r": _f(r.get("q_avg")) / loss if loss > 0 else np.nan})
            if why_blocked and GUARD_MODE == "block":
                continue
        base = r.to_dict()
        if why_blocked:
            base["guard_note"] = why_blocked
        close = _f(r.get("close"))
        # Swing (engine plan)
        if str(r.get("action", "")) == "BUY" and _ok(r.get("entry"), r.get("stop"), r.get("t1")) \
                and not str(r.get("setup", "")).lower().startswith("no clean setup"):
            lo, hi = _f(r.get("zone_lo")), _f(r.get("zone_hi"))
            rows.append({**base, "source": "Swing", "setup": str(r.get("setup") or r.get("signal") or "Swing plan"),
                         "p_entry": _f(r.get("entry")), "p_lo": lo, "p_hi": hi,
                         "p_trigger": _f(r.get("buy_above")), "p_chase": _f(r.get("max_chase")),
                         "p_stop": _f(r.get("stop")), "p_t1": _f(r.get("t1")), "p_t2": _f(r.get("t2")),
                         "p_win": np.nan, "p_n": 0, "p_avg_r": np.nan})
        # Pro best setup
        pv = str(r.get("pro_verdict", "") or "")
        if str(r.get("pro_best", "") or "") and (pv in ("BUY", "STRONG BUY") or r.get("pro_best_status") == "ACTIVE") \
                and _ok(r.get("pro_best_entry"), r.get("pro_best_stop"), r.get("pro_best_t1")):
            e, s = _f(r.get("pro_best_entry")), _f(r.get("pro_best_stop"))
            atr = _f(r.get("atr"), (e - s) / 2)
            rows.append({**base, "source": "Pro", "setup": str(r.get("pro_best")),
                         "p_entry": e, "p_lo": np.nan, "p_hi": np.nan, "p_trigger": e,
                         "p_chase": e + 0.5 * atr if np.isfinite(atr) else e * 1.02,
                         "p_stop": s, "p_t1": _f(r.get("pro_best_t1")), "p_t2": _f(r.get("pro_best_t2")),
                         "p_win": _f(r.get("pro_best_win")), "p_n": int(_f(r.get("pro_best_n"), 0)),
                         "p_avg_r": _f(r.get("pro_best_avg_r"))})
        # Day-trade plan
        if str(r.get("day_tone", "")) == "buy" and _ok(r.get("day_entry"), r.get("day_stop")):
            e, s = _f(r.get("day_entry")), _f(r.get("day_stop"))
            tp_pct = _f(r.get("day_tp_pct"))
            t1 = e * (1 + tp_pct / 100) if np.isfinite(tp_pct) else e + 1.5 * (e - s)
            odds = _f(r.get("day_odds"))
            rows.append({**base, "source": "Day", "setup": str(r.get("day_setup") or "Day trade"),
                         "p_entry": e, "p_lo": np.nan, "p_hi": np.nan, "p_trigger": e,
                         "p_chase": e * 1.01 if np.isfinite(close) else np.nan,
                         "p_stop": s, "p_t1": t1, "p_t2": np.nan,
                         "p_win": odds if not np.isfinite(odds) or odds > 1 else odds * 100,
                         "p_n": int(_f(r.get("day_n"), 0)) if np.isfinite(odds) else 0,
                         "p_avg_r": np.nan})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out[(out.p_stop < out.p_entry) & (out.p_t1 > out.p_entry)].copy()
    out["p_rr"] = [rr_after_costs(e, t, s, cost) for e, t, s in zip(out.p_entry, out.p_t1, out.p_stop)]
    out["p_needs"] = [breakeven(e, t, s, cost) for e, t, s in zip(out.p_entry, out.p_t1, out.p_stop)]
    agree = out.groupby("symbol").source.nunique()
    out["agree"] = out.symbol.map(agree).astype(int)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2) Live layer
# ---------------------------------------------------------------------------
def live_status(price, lo, hi, trigger, chase, stop, t1, near_pct: float = NEAR_PCT) -> str:
    p = _f(price)
    if not np.isfinite(p):
        return "NO LIVE PRICE"
    if _ok(stop) and p <= stop:
        return "STOP HIT"
    if _ok(t1) and p >= t1:
        return "AT TARGET 1"
    if _ok(chase) and p > chase:
        return "EXTENDED"
    if _ok(trigger) and p >= trigger:
        return "ENTRY TRIGGERED"
    if _ok(lo, hi) and lo <= p <= hi:
        return "IN BUY ZONE"
    ref = _f(trigger) if _ok(trigger) else _f(hi)
    if np.isfinite(ref) and ref > 0 and (ref - p) / ref * 100 <= near_pct:
        return "NEAR ENTRY"
    return "WAITING"


def add_live(c: pd.DataFrame, market: str, frac: float | None = None) -> pd.DataFrame:
    """Status, distance to entry, open R, today's range position and volume pace from live columns
    (live_price, live_high, live_low, live_volume, live_chg) already on the rows."""
    if c.empty:
        return c
    d = c.copy()
    frac = session_fraction(market) if frac is None else frac
    lp = pd.to_numeric(_col(d, "live_price"), errors="coerce")
    d["status"] = [live_status(p, lo, hi, tg, ch, s, t) for p, lo, hi, tg, ch, s, t in
                   zip(lp, d.p_lo, d.p_hi, d.p_trigger, d.p_chase, d.p_stop, d.p_t1)]
    # v4.9.2: signal age and how far price already moved since the signal started (late entries)
    src = d.source.astype(str)
    sw_age = pd.to_numeric(_col(d, "buy_age"), errors="coerce")
    pro_age = _col(d, "pro_best_status", "").map({"ACTIVE": 0.0, "RECENT": 2.0}).astype(float)
    d["age"] = np.where(src == "Swing", sw_age, np.where(src == "Pro", pro_age, 0.0))
    ref = pd.to_numeric(_col(d, "buy_start_close"), errors="coerce").where(src == "Swing", d.p_entry)
    px_now = lp.fillna(pd.to_numeric(_col(d, "close"), errors="coerce"))
    atr = pd.to_numeric(_col(d, "atr"), errors="coerce")
    d["moved_pct"] = (px_now / ref - 1) * 100
    d["moved_atr"] = ((px_now - ref) / atr).where(atr > 0)
    late = (d.moved_atr >= LATE_ATR) & (src != "Quick") & ~d.status.isin(["STOP HIT", "AT TARGET 1"])
    d.loc[late, "status"] = "ALREADY MOVED"
    d["fresh"] = (d.age <= FRESH_DAYS) & ~late & (src != "Quick")
    # quick-profit plans buy a DIP: above the buy zone means waiting for the dip, not "near entry"
    q = (d.source == "Quick") & (lp > d.p_hi) & d.status.isin(["NEAR ENTRY", "WAITING", "EXTENDED", "AT TARGET 1"])
    d.loc[q, "status"] = "WAITING"
    ref = d.p_trigger.where(d.p_trigger.notna(), d.p_entry)
    d["to_entry_pct"] = ((ref / lp - 1) * 100).where(d.status.isin(["WAITING", "NEAR ENTRY"]))   # % still to go
    risk = (d.p_entry - d.p_stop).where(lambda x: x > 0)
    d["open_r"] = np.where(d.status.isin(["ENTRY TRIGGERED", "EXTENDED", "AT TARGET 1"]), (lp - d.p_entry) / risk, np.nan)
    d["track"] = ((lp - d.p_stop) / (d.p_t1 - d.p_stop)).clip(-0.05, 1.05)      # 0 = stop, 1 = T1
    hi_, lo_ = pd.to_numeric(_col(d, "live_high"), errors="coerce"), pd.to_numeric(_col(d, "live_low"), errors="coerce")
    rng = (hi_ - lo_).where(lambda x: x > 0)
    d["range_pos"] = ((lp - lo_) / rng).clip(0, 1)
    vol = pd.to_numeric(_col(d, "live_volume"), errors="coerce")
    avg_sh = pd.to_numeric(_col(d, "traded_value"), errors="coerce") / pd.to_numeric(_col(d, "close"), errors="coerce")
    d["vol_pace"] = (vol / (avg_sh * max(frac, 0.08))).where(avg_sh > 0) if frac > 0 else np.nan
    return d


# ---------------------------------------------------------------------------
# 3) Quality score
# ---------------------------------------------------------------------------
@dataclass
class Parts:
    edge: float
    trend: float
    reward: float
    volume: float
    timing: float
    room: float
    agree: float


def parts(r: dict) -> Parts:
    # Edge: tested T1-first % minus the % this plan needs, shrunk toward neutral with few cases
    win, need, n = _f(r.get("p_win")), _f(r.get("p_needs")), _f(r.get("p_n"), 0)
    if np.isfinite(win) and np.isfinite(need) and n > 0:
        raw = _clip01((win - need + 5) / 25)          # -5 pp → 0, +20 pp → 1
        w = n / (n + FEW_CASES)
        edge = w * raw + (1 - w) * 0.4
    else:
        edge = 0.4                                     # not replayed: neutral, never a bonus
    # Trend: engine score (-10..10), Pro rating (-1..1), weekly trend
    sc, rt = _f(r.get("score"), 0), _f(r.get("pro_rating"), 0)
    wk = str(r.get("weekly_trend") or r.get("pro_trend_w") or "").lower()
    trend = 0.45 * _clip01(sc / 8) + 0.35 * _clip01((rt + 0.2) / 0.8) + 0.2 * (1.0 if wk == "up" else 0.5 if wk in ("flat", "") else 0.0)
    reward = _clip01((_f(r.get("p_rr"), 0) - 0.8) / 1.7)
    rv, pace = _f(r.get("rel_volume")), _f(r.get("vol_pace"))
    vol_x = np.nanmax([rv, pace]) if np.isfinite(rv) or np.isfinite(pace) else np.nan
    volume = _clip01((vol_x - 0.8) / 1.7) if np.isfinite(vol_x) else 0.4
    timing = TIMING_SCORE.get(str(r.get("status", "NO LIVE PRICE")), 0.3)
    dres = _f(r.get("dist_to_resistance_pct"))
    t1_pct = (_f(r.get("p_t1")) / _f(r.get("p_entry")) - 1) * 100
    if not np.isfinite(dres):
        room = 0.6
    elif dres <= 0:
        room = 1.0                                     # already above the old resistance (breakout)
    else:
        room = _clip01(dres / t1_pct) if t1_pct > 0 else 0.6
    agree = {1: 0.0, 2: 0.6, 3: 1.0}.get(int(_f(r.get("agree"), 1)), 0.0)
    return Parts(edge, trend, reward, volume, timing, room, agree)


def penalties(r: dict, market: str) -> list[tuple[str, float]]:
    out = []
    tv = _f(r.get("traded_value"))
    if np.isfinite(tv) and tv < MIN_LIQUID.get(market, 0):
        out.append(("Thin trading (hard to exit)", 12.0))
    chg = _f(r.get("live_chg"), _f(r.get("change_pct")))
    if market == "psx" and np.isfinite(chg):
        # v4.14: the real PSX limit is max(10%, Rs 1), so a Rs 9 share locks at +11% and a Rs 2 share at +50%
        px_now = _f(r.get("live_price"), _f(r.get("close")))
        prev = px_now / (1 + chg / 100) if np.isfinite(px_now) and chg > -99 else np.nan
        lim = psxguard.limit_pct(prev) if np.isfinite(prev) and prev > 0 else UPPER_LOCK["psx"]
        if chg >= lim - (UPPER_LOCK["psx"] - LOCK_WARN):
            out.append((f"Up {chg:.1f}% today: near the +{lim:.1f}% upper lock, don't chase", 15.0))
    if _yes(r.get("psx_trap")) and str(r.get("psx_trap_why") or ""):
        out.append(("PSX trap warning: " + str(r.get("psx_trap_why")), 0.0 if _yes(r.get("psx_trap_block")) else 10.0))
    rsi = _f(r.get("rsi"))
    if np.isfinite(rsi) and rsi >= 75:
        out.append((f"Overbought (RSI {rsi:.0f})", 5.0))
    if r.get("market_up") is False:
        out.append(("Market (index) in a downtrend", 8.0))
    if str(r.get("pro_verdict", "")) in ("AVOID", "SELL"):
        out.append((f"Pro desk says {r.get('pro_verdict')}", 10.0))
    n, win, need = _f(r.get("p_n"), 0), _f(r.get("p_win")), _f(r.get("p_needs"))
    if n >= FEW_CASES and np.isfinite(win) and np.isfinite(need) and win < need:
        out.append((f"Tested {win:.0f}% < needs {need:.0f}% to break even", 10.0))
    if market == "crypto" and r.get("source") != "Quick" and r.get("btc_grade") == "B":
        out.append(("Grade B: BTC is under its 20-day average (these BUYs won 26% vs 49% in the back-test): half size",
                    0.0))
    if r.get("status") == "ALREADY MOVED":
        out.append((f"Already up {_f(r.get('moved_pct')):+.0f}% since this BUY started"
                    + (f" {int(_f(r.get('age')))} days ago" if np.isfinite(_f(r.get('age'))) else "")
                    + ": late entry, use a smaller size or wait for a pullback", 0.0))
    if str(r.get("guard_note") or "") and r.get("source") != "Quick":
        note = str(r.get("guard_note"))
        out.append(("BTC is falling: use half size" if note.startswith("crypto market") else
                    "Pump coin: spikes fade, sell into strength (see the Quick tab)", 0.0))
    if r.get("source") == "Quick":
        out.append(("Pump coin: quick-profit mode (small $ targets, sell into strength, exit fast)", 0.0))
        if str(r.get("q_warn") or ""):
            out.append((str(r.get("q_warn")), 0.0))
    if str(r.get("shariah", "")) == "Non-Shariah":
        out.append(("Not Shariah compliant", 0.0))
    return out


def reasons(r: dict, p: Parts) -> list[str]:
    why = []
    if r.get("btc_grade") == "A" and r.get("source") != "Quick" and np.isfinite(_f(r.get("p_entry"))):
        why.append("Grade A: BTC above its 20-day average")
    if bool(r.get("fresh", False)):
        a = _f(r.get("age"), 0)
        why.append("NEW signal today" if a == 0 else "NEW signal (yesterday)")
    n, win, need = _f(r.get("p_n"), 0), _f(r.get("p_win")), _f(r.get("p_needs"))
    if n > 0 and np.isfinite(win):
        why.append(f"T1 first {win:.0f}% of {int(n)} cases (needs {need:.0f}%)" if np.isfinite(need)
                   else f"T1 first {win:.0f}% of {int(n)} cases")
    if int(_f(r.get("agree"), 1)) >= 2:
        why.append(f"{int(_f(r.get('agree')))}/3 planners say BUY")
    wk = str(r.get("weekly_trend") or r.get("pro_trend_w") or "").lower()
    if wk == "up":
        why.append("weekly trend up")
    rv, pace = _f(r.get("rel_volume")), _f(r.get("vol_pace"))
    if np.isfinite(pace) and pace >= 1.3:
        why.append(f"live volume pace {pace:.1f}×")
    elif np.isfinite(rv) and rv >= 1.3:
        why.append(f"volume {rv:.1f}× normal")
    dres = _f(r.get("dist_to_resistance_pct"))
    if np.isfinite(dres) and dres <= 0:
        why.append("above resistance")
    elif p.room >= 0.99 and np.isfinite(dres):
        why.append(f"{dres:.1f}% room to resistance")
    if str(r.get("pro_verdict", "")) == "STRONG BUY":
        why.append("Pro: STRONG BUY")
    return why


def score(c: pd.DataFrame, market: str) -> pd.DataFrame:
    if c.empty:
        return c
    d = c.copy()
    q, ps, pens, whys = [], [], [], []
    for r in d.to_dict("records"):
        p = parts(r)
        base = sum(WEIGHTS[k] * getattr(p, k) for k in WEIGHTS)
        pen = penalties(r, market)
        q.append(max(0.0, base - sum(x for _, x in pen)))
        ps.append(p)
        pens.append([t for t, _ in pen])
        whys.append(reasons(r, p))
    d["quality"] = q
    d["grade_q"] = [grade_for(x) for x in q]
    for k in WEIGHTS:
        d[f"q_{k}"] = [getattr(p, k) for p in ps]
    d["warnings"] = pens
    d["why"] = whys
    return d


# ---------------------------------------------------------------------------
# 4) Pick the top list
# ---------------------------------------------------------------------------
def top(scored: pd.DataFrame, k: int = 6, per_sector: int = 2, sources=MAIN_SOURCES, min_quality: float = 0.0,
        ready_only: bool = False, shariah_only: bool = False, sectors: dict | None = None,
        new_only: bool = False, include_late: bool = True, fresh_first: bool = True) -> pd.DataFrame:
    """Best candidate per symbol, capped per sector. Order (v4.10): NEW signals, then older valid ones, then ALREADY
    MOVED (up 2+ ATR since the signal started); inside each tier by live status, then quality (as in v4.6)."""
    if scored is None or scored.empty:
        return pd.DataFrame()
    hide = ["STOP HIT", "AT TARGET 1"] + ([] if include_late else ["ALREADY MOVED"])
    d = scored[scored.source.isin(list(sources)) & ~scored.status.isin(hide)
               & (scored.quality >= min_quality)].copy()
    if new_only and "fresh" in d:
        d = d[d.fresh.fillna(False).astype(bool)]
    if ready_only:
        d = d[d.status.isin(["ENTRY TRIGGERED", "IN BUY ZONE", "NEAR ENTRY"])]
    if shariah_only and "shariah" in d:
        d = d[d.shariah != "Non-Shariah"]
    if d.empty:
        return d
    d = d.sort_values("quality", ascending=False).drop_duplicates("symbol")
    d["_bucket"] = d.status.map(lambda s: 0 if s in ("ENTRY TRIGGERED", "IN BUY ZONE") else
                                1 if s == "NEAR ENTRY" else 2)
    # A live-ready setup outranks a waiting one only when it is not much weaker (within 10 points)
    d["_rank"] = d.quality - d._bucket * 10
    if "btc_grade" in d:                       # v4.11: crypto grade-A BUYs (BTC rising) before grade B inside a group
        d["_rank"] = d._rank + np.where(d.btc_grade.astype(str) == "A", 10, 0)
    # v4.10: nothing removed, three tiers: NEW signals first, then older valid ones, ALREADY MOVED at the bottom
    fresh = d.fresh.fillna(False).astype(bool) if "fresh" in d else pd.Series(False, index=d.index)
    d["tier"] = np.where(d.status == "ALREADY MOVED", 2, np.where(fresh, 0, 1)) if fresh_first else 0
    d = d.sort_values(["tier", "_rank"], ascending=[True, False])
    sectors = sectors or {}
    d["sector"] = [sectors.get(s, "") or "" for s in d.symbol]
    if per_sector and sectors:
        seen: dict = {}
        keep = []
        for s, sec in zip(d.symbol, d.sector):
            if sec:
                seen[sec] = seen.get(sec, 0) + 1
                if seen[sec] > per_sector:
                    continue
            keep.append(s)
        d = d[d.symbol.isin(keep)]
    return d.head(k).drop(columns=["_bucket", "_rank"]).reset_index(drop=True)


TIER_TITLE = {0: "🆕 New signals (started on the last 1-2 daily candles)",
              1: "Older signals, still valid",
              2: "Already moved (late entry: smaller size, or wait for a pullback)"}


def build(radar: pd.DataFrame, market: str, cost: float, frac: float | None = None) -> pd.DataFrame:
    """Radar rows (already enriched with live columns) → scored candidates."""
    return score(add_live(candidates(radar, cost, market), market, frac), market)


# ---------------------------------------------------------------------------
# 5) Market breadth from the radar rows
# ---------------------------------------------------------------------------
def breadth(radar: pd.DataFrame) -> dict:
    """How the scanned list is doing: share above the 50/200-day averages, advancers vs decliners (live),
    BUY count, and a one-word mood."""
    if radar is None or radar.empty:
        return {}
    c = pd.to_numeric(_col(radar, "close"), errors="coerce")
    s50, s200 = pd.to_numeric(_col(radar, "sma50"), errors="coerce"), pd.to_numeric(_col(radar, "sma200"), errors="coerce")
    chg = pd.to_numeric(_col(radar, "live_chg"), errors="coerce")
    chg = chg.fillna(pd.to_numeric(_col(radar, "change_pct"), errors="coerce"))
    n = len(radar)
    a50 = float((c > s50)[s50.notna()].mean() * 100) if s50.notna().any() else np.nan
    a200 = float((c > s200)[s200.notna()].mean() * 100) if s200.notna().any() else np.nan
    adv, dec = int((chg > 0).sum()), int((chg < 0).sum())
    buys = int((_col(radar, "action", "") == "BUY").sum())
    parts_ = [x for x in (a50, a200, adv / max(1, adv + dec) * 100 if adv + dec else np.nan) if np.isfinite(x)]
    health = float(np.mean(parts_)) if parts_ else np.nan
    mood = "—" if not np.isfinite(health) else "Strong" if health >= 65 else "Healthy" if health >= 50 else \
        "Weak" if health >= 35 else "Risk-off"
    return dict(n=n, above50=a50, above200=a200, adv=adv, dec=dec, buys=buys, health=health, mood=mood)


def already_moved(scored: pd.DataFrame, sources=MAIN_SOURCES) -> pd.DataFrame:
    """v4.9.2: BUY plans whose price already ran 2+ ATR since the signal started (best first), for a 'don't chase' list."""
    if scored is None or scored.empty or "status" not in scored:
        return pd.DataFrame()
    d = scored[(scored.status == "ALREADY MOVED") & scored.source.isin(list(sources))]
    return d.sort_values("moved_pct", ascending=False).drop_duplicates("symbol")
