"""Protect the money: market health, drawdown circuit breaker, pre-trade checklist.

Methods adapted from tradermonty/claude-trading-skills (MIT License, Copyright (c) 2026
TraderMonty), skills `market-breadth-analyzer` / `exposure-coach`, `drawdown-circuit-breaker`
and `pre-trade-discipline-gate`. See THIRD_PARTY_NOTICES.md.

Changes for PSX: breadth is measured on the stocks Mizan just scanned (the original uses a US
breadth CSV); day/week/month boundaries use Pakistan time; the trade ledger is Mizan's signal
journal (trades you mark as taken, or all signals of the chosen type if none are marked).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PKT = "Asia/Karachi"

# ---------------------------------------------------------------------------
# Market health (breadth) -> how much of the amount to use today
# ---------------------------------------------------------------------------
BREADTH_WEIGHTS = dict(above50=0.35, above200=0.25, advancing=0.20, index=0.20)
ZONES = ((60, "Healthy", 1.0), (40, "Neutral", 0.5), (25, "Weak", 0.25), (0, "Critical", 0.0))


def _share(s: pd.Series) -> float:
    s = s.dropna()
    if not len(s):
        return np.nan
    return float(s.astype(float).mean() * 100)


def breadth(rows: pd.DataFrame, market_up: bool | None) -> dict:
    """0-100 health score of the scanned market and the share of the normal amount to use.

    Parts: % of stocks above their 50-day average (35%), above the 200-day (25%), % that rose on the
    last day (20%), and the index trend (20%). Missing parts are left out and their weight shared."""
    if rows is None or rows.empty:
        return dict(score=np.nan, zone="Unknown", exposure=0.5, parts={}, n=0)
    a50 = _share(rows["ctx_above50"].map(lambda x: x if isinstance(x, (bool, np.bool_)) else np.nan)) \
        if "ctx_above50" in rows else np.nan
    a200 = _share(rows["ctx_above200"].map(lambda x: x if isinstance(x, (bool, np.bool_)) else np.nan)) \
        if "ctx_above200" in rows else np.nan
    adv = _share(pd.to_numeric(rows.get("chg_pct"), errors="coerce").dropna() > 0) if "chg_pct" in rows else np.nan
    idx = np.nan if market_up is None else (100.0 if market_up else 0.0)
    parts = dict(above50=a50, above200=a200, advancing=adv, index=idx)
    have = {k: v for k, v in parts.items() if v == v}
    if not have:
        return dict(score=np.nan, zone="Unknown", exposure=0.5, parts=parts, n=len(rows))
    w = sum(BREADTH_WEIGHTS[k] for k in have)
    sc = sum(BREADTH_WEIGHTS[k] * v for k, v in have.items()) / w
    zone, expo = next((z, e) for cut, z, e in ZONES if sc >= cut)
    return dict(score=float(sc), zone=zone, exposure=float(expo), parts=parts, n=len(rows))


# ---------------------------------------------------------------------------
# Drawdown circuit breaker
# ---------------------------------------------------------------------------
@dataclass
class BreakerRules:
    max_daily_loss_pct: float = 2.0      # of the account
    losing_streak_n: int = 2             # losses in a row -> cooldown
    cooldown_sessions: int = 1           # sit out this many trading days
    weekly_drawdown_pct: float = 5.0
    monthly_drawdown_pct: float = 8.0


@dataclass
class BreakerState:
    state: str = "TRADING ALLOWED"       # TRADING ALLOWED / COOLDOWN / HALTED
    reasons: list = field(default_factory=list)
    until: str = ""
    day_pnl: float = 0.0
    week_pnl: float = 0.0
    month_pnl: float = 0.0
    streak: int = 0
    trades: int = 0
    source: str = ""

    @property
    def allowed(self) -> bool:
        return self.state == "TRADING ALLOWED"


def _next_weekday(d: pd.Timestamp, n: int = 1) -> pd.Timestamp:
    d = d.normalize()
    while n:
        d += pd.Timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def circuit_breaker(trades: list[dict], account: float, amount: float, now: pd.Timestamp | None = None,
                    rules: BreakerRules | None = None) -> BreakerState:
    """Decide whether new trades are allowed today from finished trades.

    trades: journal entries with `day` (the session traded, YYYY-MM-DD) and `ret` (% after costs).
    Money per trade = amount × ret%. A trade's loss counts on the day it was traded."""
    rules = rules or BreakerRules()
    now = (now if now is not None else pd.Timestamp.now(tz=PKT)).tz_convert(PKT).tz_localize(None)
    done = sorted([t for t in trades if t.get("ret") is not None and t.get("day")], key=lambda t: t["day"])
    st = BreakerState(trades=len(done))
    if not done or not (account > 0):
        st.reasons.append("No finished trades yet." if not done else "Set your account size.")
        return st
    money = [(pd.Timestamp(t["day"]), t["ret"] / 100 * amount) for t in done]
    last_day = max(d for d, _ in money)
    today = now.normalize()
    st.day_pnl = sum(m for d, m in money if d == last_day)
    wk0 = today - pd.Timedelta(days=today.weekday())
    st.week_pnl = sum(m for d, m in money if d >= wk0)
    st.month_pnl = sum(m for d, m in money if d >= today.replace(day=1))
    streak = 0
    for _, m in reversed(money):
        if m < 0:
            streak += 1
        else:
            break
    st.streak = streak
    halted, cool = [], []
    if st.day_pnl <= -rules.max_daily_loss_pct / 100 * account:
        release = _next_weekday(last_day)
        if today < release:
            halted.append((f"Lost {abs(st.day_pnl):,.0f} on {last_day:%d %b} (over {rules.max_daily_loss_pct:g}% of "
                           "the account)", release))
    if st.week_pnl <= -rules.weekly_drawdown_pct / 100 * account:
        halted.append((f"Down {abs(st.week_pnl):,.0f} this week (over {rules.weekly_drawdown_pct:g}%)",
                       wk0 + pd.Timedelta(days=7)))
    if st.month_pnl <= -rules.monthly_drawdown_pct / 100 * account:
        nm = (today.replace(day=1) + pd.Timedelta(days=32)).replace(day=1)
        halted.append((f"Down {abs(st.month_pnl):,.0f} this month (over {rules.monthly_drawdown_pct:g}%)", nm))
    if streak >= rules.losing_streak_n:
        release = _next_weekday(last_day, rules.cooldown_sessions + 1)
        if today < release:
            cool.append((f"{streak} losing trades in a row: sit out to avoid revenge trading", release))
    if halted:
        st.state = "HALTED"
        st.reasons = [r for r, _ in halted] + [r for r, _ in cool]
        st.until = max(u for _, u in halted).strftime("%a %d %b")
    elif cool:
        st.state = "COOLDOWN"
        st.reasons = [r for r, _ in cool]
        st.until = max(u for _, u in cool).strftime("%a %d %b")
    else:
        st.reasons = [f"Today's limits fine: last day {st.day_pnl:+,.0f}, week {st.week_pnl:+,.0f}, "
                      f"month {st.month_pnl:+,.0f}, losing streak {streak}."]
    return st


# ---------------------------------------------------------------------------
# Pre-trade checklist
# ---------------------------------------------------------------------------
CHECKLIST = (
    "I wrote down the buy price, take-profit and stop before placing the order",
    "I will buy the shares shown or fewer, never more",
    "This trade is not to win back an earlier loss",
    "I will place the take-profit and the stop (or alert) right after the buy fills",
)


def gate(answers: list[bool], breaker: BreakerState, health: dict, opened_locked: bool = False) -> tuple[str, list[str]]:
    """GO / NO-GO for one order, with the reasons."""
    why = []
    if not breaker.allowed:
        why.append(f"Circuit breaker: {breaker.state.lower()} until {breaker.until}")
    if health.get("zone") == "Critical":
        why.append("Market health is critical: no new trades today")
    if opened_locked:
        why.append("It opened at the upper limit: no room left today")
    missing = [CHECKLIST[i] for i, a in enumerate(answers) if not a]
    if missing:
        why.append("Checklist not complete")
    return ("GO" if not why else "NO-GO"), why
