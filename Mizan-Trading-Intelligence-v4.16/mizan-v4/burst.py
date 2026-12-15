"""Momentum Burst score (Stockbee / Pradeep Bonde style), adapted for PSX.

Method adapted from tradermonty/claude-trading-skills, skill `stockbee-momentum-burst-screener`
(MIT License, Copyright (c) 2026 TraderMonty). See THIRD_PARTY_NOTICES.md.

Changes for PSX: no US "$0.90 dollar breakout" or "9M volume" triggers; the liquidity floor is a
traded value in PKR; the stop reference is the trigger-day low as in the original; PSX's 10% daily
price limit is noted (a burst that closed locked at the limit can open locked next day).

Score 0-100 from seven parts: trigger 20, volume 15, setup 25, close quality 10, risk distance 15,
failure filters 10, market gate 5. Rating: A (90+), A- (80+), B (70+), Watch (55+), else Reject.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FOUR_PCT = 4.0
MAX_PREV_GAIN_FOR_RANGE = 2.0
MIN_BASE_DAYS, MAX_BASE_DAYS = 3, 20
MAX_BASE_WIDTH = 15.0
MAX_PRIOR_AVG_RANGE = 5.0
NARROW_PRIOR_DAY = 3.0
BREAKDOWN_LOOKBACK, BREAKDOWN_PCT = 5, 4.0
MAX_RISK_PCT = 10.0
MIN_VALUE = 1_000_000.0          # PKR traded on the trigger day
RATINGS = ((90, "A"), (80, "A-"), (70, "B"), (55, "Watch"))


def _pct(new: float, old: float) -> float:
    return (new / old - 1) * 100 if old > 0 else 0.0


def _base_profile(b: pd.DataFrame) -> tuple[int, float, bool]:
    """(base days, base width %, volume dried up) of the quiet range before the trigger day.
    b is newest-first; b.iloc[0] is the trigger day."""
    best = None
    longest = min(MAX_BASE_DAYS, len(b) - 1)
    for w in range(MIN_BASE_DAYS, longest + 1):
        prior = b.iloc[1:1 + w]
        ref = prior.close.iloc[0]
        if ref <= 0:
            continue
        width = (prior.high.max() - prior.low.min()) / ref * 100
        avg_rng = ((prior.high - prior.low) / prior.close).mean() * 100
        if width <= MAX_BASE_WIDTH and avg_rng <= MAX_PRIOR_AVG_RANGE:
            older = b.iloc[1 + w:1 + 2 * w]
            dry = bool(len(older) and prior.volume.mean() <= older.volume.mean() * 0.85)
            cand = (w, width, dry)
            if best is None or w > best[0] or (w == best[0] and width < best[1]):
                best = cand
    if best:
        return best
    prior = b.iloc[1:1 + max(MIN_BASE_DAYS, 1)]
    width = (prior.high.max() - prior.low.min()) / prior.close.iloc[0] * 100 if len(prior) else 0.0
    return 0, float(width), False


def score(d: pd.DataFrame, market_up: bool | None = None) -> dict:
    """Momentum Burst fields for the last bar of an OHLCV frame (oldest first)."""
    out = dict(mb_score=0, mb_rating="Reject", mb_trigger="none", mb_flags="", mb_stop=np.nan, mb_risk_pct=np.nan)
    if d is None or len(d) < 25:
        return out
    b = d[["open", "high", "low", "close", "volume"]].astype(float).iloc[::-1].reset_index(drop=True)
    t, p, p2 = b.iloc[0], b.iloc[1], b.iloc[2]
    gain = _pct(t.close, p.close)
    rng = t.high - t.low
    prior_rng = (b.high - b.low).iloc[1:4].max()
    prev_gain = _pct(p.close, p2.close)
    v1 = t.volume / p.volume if p.volume > 0 else 0.0
    avg20 = b.volume.iloc[1:21].mean()
    v20 = t.volume / avg20 if avg20 > 0 else 0.0
    value_ok = t.volume * t.close >= MIN_VALUE
    tags = []
    if gain >= FOUR_PCT and t.volume > p.volume and value_ok:
        tags.append("4% breakout")
    if rng > prior_rng and prev_gain <= MAX_PREV_GAIN_FOR_RANGE and t.volume > p.volume and value_ok:
        tags.append("range expansion")
    if not tags:
        return out
    out["mb_trigger"] = tags[0]
    # 1. trigger (20)
    s_trig = min(20, (14 + (3 if gain >= 7 else 0) if "4% breakout" in tags else 0)
                 + (10 if "range expansion" in tags else 0))
    # 2. volume (15)
    vr = max(v1, v20)
    s_vol = 15 if vr >= 3 else 12 if vr >= 2 else 9 if vr >= 1.5 else 6 if vr >= 1 else 0
    # 3. setup (25)
    days, width, dry = _base_profile(b)
    s_set = (10 if days >= 10 else 8 if days >= 5 else 6 if days >= 3 else 3 if days > 0 else 0)
    s_set += 7 if 0 < width <= 8 else 5 if width <= 12 else 3 if width <= MAX_BASE_WIDTH else 0
    prev_rng_pct = (p.high - p.low) / p.close * 100 if p.close > 0 else 0
    s_set += 5 if prev_rng_pct <= NARROW_PRIOR_DAY else 4 if p.close < p.open else 0
    s_set = min(25, s_set + (3 if dry else 0))
    # 4. close quality (10)
    loc = (t.close - t.low) / rng * 100 if rng > 0 else 50.0
    s_close = 10 if loc >= 90 else 9 if loc >= 80 else 7 if loc >= 70 else 5 if loc >= 60 else 3 if loc >= 50 else 0
    # 5. risk distance to the trigger-day low (15)
    risk = (t.close - t.low) / t.close * 100 if t.close > 0 else 0
    if risk > MAX_RISK_PCT:
        out.update(mb_flags="stop too far (trigger-day low)", mb_stop=float(t.low), mb_risk_pct=float(risk))
        return out
    s_risk = 0 if risk <= 0 else 15 if risk <= 2.5 else 12 if risk <= 4 else 8 if risk <= 6 else 5 if risk <= 8 else 2
    # 6. failure filters (10)
    flags = []
    s_fail = 10
    ups = 0
    for i in range(1, 6):
        if i + 1 < len(b) and b.close.iloc[i] > b.close.iloc[i + 1]:
            ups += 1
        else:
            break
    if ups >= 3:
        s_fail -= 4
        flags.append("up 3 days before")
    if any(_pct(b.close.iloc[i], b.close.iloc[i + 1]) <= -BREAKDOWN_PCT for i in range(1, BREAKDOWN_LOOKBACK + 1)
           if i + 1 < len(b)):
        s_fail -= 4
        flags.append("recent 4% drop")
    if width > MAX_BASE_WIDTH:
        s_fail -= 3
        flags.append("loose base")
    if loc < 50:
        s_fail -= 2
        flags.append("weak close")
    if gain >= 9.5:
        flags.append("closed near the +10% limit: may open locked")
    # 7. market gate (5)
    s_mkt = 5 if market_up else 3 if market_up is None else 0
    total = int(s_trig + s_vol + s_set + s_close + s_risk + max(0, s_fail) + s_mkt)
    rating = next((r for cut, r in RATINGS if total >= cut), "Reject")
    out.update(mb_score=total, mb_rating=rating, mb_flags=", ".join(flags), mb_stop=float(t.low),
               mb_risk_pct=float(risk))
    return out
