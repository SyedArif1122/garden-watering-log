"""
tickets.py: v4.13 Trade Tickets. The exact orders for every signal, and for every open trade.

A ticket is what you type into Binance (or give your PSX broker): the order, the stop, the targets, the size, the
expiry, and tomorrow's exit level. It comes from the Strategy Lab (strategylab.py), with the SAME rules the lab
back-tests, so the ticket you trade is the rule that was tested.

How a ticket is chosen (every symbol, on its last COMPLETED daily candle):
  1. Candidates: every lab strategy that fires today AND is the right tool for today's regime (the router).
  2. Each candidate gets a ticket score 0-100 (shown part by part):
       regime fit 20 · BTC grade 20 (A 20 / B 0 / no benchmark 10) · weekly trend 15 · this strategy's PAST edge on
       this symbol 25 (only trades already closed before today, shrunk toward neutral with few) · confluence 10
       (other strategies firing in the last 3 candles) · volume 10 (signal candle vs its 20-day average)
  3. The best candidate becomes the ticket: score >= 65 = BUY, 50-64 = BUY SMALL (half size), below = WAIT.
     A strategy whose own past record on this symbol is negative (5+ trades) is never a BUY.
  The score uses only information known at the signal close, so the back-test below is honest (no hindsight).

Ticket = (for the next daily open)
  ORDER     BUY at the open, or a LIMIT BUY at the chase cap (close + 1 ATR). Opens above it: skip.
  STOP      the strategy's stop (clamped like the lab). Place it as a real stop order right after the fill.
  T1        +1R: limit-sell 50%, then move the stop to break-even (entry + fees).
  T2/TRAIL  the rest: limit at T2, or the trail rule, or the strategy exit (with tomorrow's exact close level).
  TIME      the date of the last allowed candle: sell at the next open if nothing else happened.
  SIZE      units and money from your account and max risk (lab quarter-Kelly, half for BUY SMALL and grade B,
            never more than MAX_POS_PCT of the account in one trade, no leverage).

follow(): for a trade you're IN, replays it candle by candle with the same rules (strategylab.walk) and gives the
exact orders that should be live NOW: current stop, whether T1 was hit, the exit level for the next close, days
left, or "EXIT NOW" when a rule already fired.

Every BUY / BUY SMALL ticket can be recorded (mizan_data/tickets.json) and graded later by the same replay.

CLI:
  python tickets.py PORTAL ETH SOL                 # today's ticket for each (Binance)
  python tickets.py --list MAJOR --send            # scan a list, send the BUY tickets to your phone
  python tickets.py --market psx LUCK MEBL
  python tickets.py --manage PORTAL --entry 0.0142 --stop 0.0114 --date 2026-12-14 --strategy rsi2
  python tickets.py --history                      # the ticket back-test on the bundled real data
  python tickets.py --csv tests/data/XAI_1d.csv --bench tests/data/BTC_close_1d.csv
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

import engine
import psxguard
import strategylab as L

SCORE_BUY, SCORE_SMALL = 65.0, 50.0       # chosen before the back-test, not tuned on it
MAX_POS_PCT = 25.0                        # most of the account in one trade (no leverage)
PROBE = 0.25                              # fraction of your max risk when the strategy has < 3 past trades here
WEEK_RULE = {"crypto": "W-SUN", "psx": "W-FRI"}
PRIOR_N = 5                               # past-edge shrink: mean R x n / (n + PRIOR_N)
OPEN_TIME = {"crypto": "00:00 UTC (05:00 PKT), when the new daily candle opens",
             "psx": "the 09:30 PKT open"}
FILE = os.environ.get("MIZAN_TICKETS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "mizan_data",
                                                         "tickets.json")


def _f(v, d=np.nan) -> float:
    try:
        v = float(v)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def px(v) -> str:
    return engine.px(v) if np.isfinite(_f(v)) else "—"


# ------------------------------------------------------------------------------------------------------
# Context: everything a ticket needs, computed once per symbol
# ------------------------------------------------------------------------------------------------------
@dataclass
class Ctx:
    symbol: str
    market: str
    x: pd.DataFrame
    masks: dict          # plain strategy masks
    routed: dict         # masks allowed by the regime router
    hist: dict           # every strategy's own simulated trades (causal), for the past-edge part
    weekly: np.ndarray
    volx: np.ndarray     # volume / 20-day average volume


DIP_KEYS = ("rsi2", "zscore", "divergence")     # buy a dip toward the base; they don't chase a spike


def trap_frame(x: pd.DataFrame, market: str, min_value: float) -> pd.DataFrame:
    """v4.14: per candle `trap` (blocks trend / breakout tools), `hard` (blocks every tool), `thin`,
    `typical_value` and `why`. PSX: psxguard (lock close, spike hangover, spike-and-fade, failed breakout, thin).
    Crypto: guards.py pump block or a failed breakout, and thin when min_value > 0."""
    if market == "psx":
        f = psxguard.frame(x, min_value)
        out = pd.DataFrame(dict(trap=f.spike_hangover | f.spike_prone | f.bo_failed, hard=f.lock_up | f.thin,
                                thin=f.thin, typical_value=f.typical_value), index=x.index)
        out["why"] = [psxguard.why(r, min_value) for _, r in f.iterrows()]
        return out
    import guards
    g = guards.frame(x)
    failed, lvl = psxguard.failed_breakout(x)
    tv = psxguard.typical_value(x)
    thin = (tv < min_value).fillna(False).to_numpy(bool) if min_value and min_value > 0 else np.zeros(len(x), bool)
    out = pd.DataFrame(dict(trap=g.pump_block.to_numpy(bool) | failed, hard=thin, thin=thin,
                            typical_value=tv.to_numpy(float)), index=x.index)
    why = []
    for k in range(len(x)):
        w = guards.why(g.iloc[k])
        if failed[k]:
            w.append(f"failed breakout: it closed back under {px(lvl[k])} within {psxguard.FAIL_DAYS} days and is "
                     "still under it")
        if thin[k]:
            w.append(f"a normal day trades only ${tv.iat[k] / 1e6:.1f} million (needs {min_value / 1e6:g})")
        why.append(w)
    out["why"] = why
    return out


def context(df: pd.DataFrame, symbol: str = "", market: str = "crypto", bench: pd.DataFrame | None = None,
            min_value: float | None = None, trap_filter: bool | None = None) -> Ctx:
    """min_value: traded value a NORMAL day needs (PSX default psxguard.MIN_TYPICAL_VALUE; crypto 0 = not checked).
    trap_filter: on a trap candle only the dip tools (DIP_KEYS) may fire, and nothing on a lock close / thin
    share. Default: on for PSX (engine.PSX_TRAPS == "block"), off for crypto (the v4.13 tickets, unchanged);
    the low-price desk (penny.py) turns it on for both."""
    x = L.indicators(df, bench)
    masks = L._masks(x, list(L.STRATEGIES))
    if trap_filter is None:
        trap_filter = market == "psx" and engine.PSX_TRAPS == "block"
    mv = (psxguard.MIN_TYPICAL_VALUE if market == "psx" else 0.0) if min_value is None else float(min_value)
    traps = trap_frame(x, market, mv) if trap_filter else None
    if traps is not None:
        hard, soft = traps.hard.to_numpy(bool), traps.trap.to_numpy(bool)
        masks = {k: v & ~hard & (True if k in DIP_KEYS else ~soft) for k, v in masks.items()}
    routed = {k: v & np.isin(x.regime.to_numpy(), [r for r, ks in L.ROUTE.items() if k in ks])
              for k, v in masks.items()}
    hist = {k: L.simulate(x, [k], market, masks) for k in L.STRATEGIES} if len(x) > L.WARMUP + 5 else {}
    wk = engine._weekly_trend(x[["date", "close"]], WEEK_RULE[market]).to_numpy(float)
    vol = x.volume.astype(float)
    volx = (vol / vol.rolling(20, min_periods=10).mean().shift(1)).to_numpy(float)
    ctx = Ctx(symbol, market, x, masks, routed, hist, wk, volx)
    ctx.traps, ctx.min_value = traps, mv
    return ctx


def past(ctx: Ctx, key: str, i: int) -> pd.DataFrame:
    """Trades of this strategy on this symbol that were CLOSED by the close of candle i."""
    tr = ctx.hist.get(key)
    if tr is None or tr.empty:
        return pd.DataFrame(columns=["r"])
    return tr[((tr.sig_i + tr.bars) <= i) & ~tr.open.astype(bool)]


def score(ctx: Ctx, key: str, i: int) -> dict:
    x = ctx.x
    reg = str(x.regime.iat[i])
    parts, notes = {}, []
    parts["regime fit"] = 20.0 if key in L.ROUTE.get(reg, []) else 0.0
    g = x.bench_up.iat[i]
    grade = "A" if g == 1 else "B" if g == 0 else "-"
    parts["BTC grade"] = 20.0 if grade == "A" else 0.0 if grade == "B" else 10.0
    w = ctx.weekly[i] if i < len(ctx.weekly) else np.nan
    parts["weekly trend"] = 15.0 if w == 1 else 7.0 if w == 0 else 0.0 if w == -1 else 7.0
    p = past(ctx, key, i)
    n = len(p)
    if n == 0:
        parts["past edge"] = 10.0
        m = np.nan
    else:
        m = float(p.r.sum()) / (n + PRIOR_N)
        parts["past edge"] = float(np.clip(12.5 + 12.5 * np.clip(m / 0.3, -1, 1), 0, 25))
    lo = max(0, i - 2)
    others = sum(bool(ctx.masks[k][lo:i + 1].any()) for k in L.STRATEGIES if k != key)
    parts["confluence"] = 5.0 * min(others, 2)
    v = ctx.volx[i] if i < len(ctx.volx) else np.nan
    parts["volume"] = 5.0 if not np.isfinite(v) else 10.0 if v >= 1.2 else 5.0 if v >= 0.8 else 0.0
    total = float(sum(parts.values()))
    wins = int((p.r > 0).sum()) if n else 0
    lo95 = engine.wilson(wins, n)[0] if n else np.nan
    if grade == "B":
        notes.append("Grade B: BTC is under its 20-day average (grade B trades lost money in Mizan's earlier tests).")
    if w == -1:
        notes.append("Weekly trend is down: you're trading against the bigger picture.")
    bad_record = n >= 5 and float(p.r.mean()) < 0
    if bad_record:
        notes.append(f"This strategy LOST here before ({n} trades, {p.r.mean():+.2f}R avg): no BUY from it.")
    action = ("WAIT" if bad_record or total < SCORE_SMALL else "BUY" if total >= SCORE_BUY else "BUY SMALL")
    return dict(key=key, score=total, parts=parts, grade=grade, regime=reg, n=n, win=wins / n * 100 if n else np.nan,
                win_lo=lo95, avg_r=float(p.r.mean()) if n else np.nan, shrunk_r=m, action=action, notes=notes,
                past=p)


def best(ctx: Ctx, i: int, routed_only: bool = True) -> dict | None:
    masks = ctx.routed if routed_only else ctx.masks
    c = [score(ctx, k, i) for k in L.STRATEGIES if masks[k][i]]
    if not c:
        return None
    order = {"BUY": 0, "BUY SMALL": 1, "WAIT": 2}
    return sorted(c, key=lambda d: (order[d["action"]], -d["score"]))[0]


# ------------------------------------------------------------------------------------------------------
# Exit levels for the NEXT close (exact numbers you can set an alert on)
# ------------------------------------------------------------------------------------------------------
def exit_level(x: pd.DataFrame, key: str, m: int) -> tuple[str, float]:
    c, lo = x.close.to_numpy(float), x.low.to_numpy(float)
    if key == "rsi2" and m >= 3:
        return "above", float(c[m - 3:m + 1].sum() / 4)              # close > its own 5-day average
    if key == "zscore" and m >= 18:
        return "above", float(c[m - 18:m + 1].sum() / 19)            # close > its own 20-day average
    if key == "donchian" and m >= 9:
        return "below", float(lo[m - 9:m + 1].min())                  # close under the 10-day low
    if key == "supertrend":
        return "below", _f(x.st_line.iat[m])
    return "", np.nan


def _exit_words(key: str, side: str, lvl: float) -> str:
    if not side or not np.isfinite(lvl):
        return ""
    what = {"rsi2": "the bounce; only while you're in profit", "zscore": "back at the 20-day mean",
            "donchian": "under the 10-day low", "supertrend": "under the Supertrend"}.get(key, "")
    return f"if the next daily close is {side} {px(lvl)} ({what}), sell what you still hold at the following open"


# ------------------------------------------------------------------------------------------------------
# The ticket
# ------------------------------------------------------------------------------------------------------
@dataclass
class Ticket:
    symbol: str
    market: str
    action: str = "WAIT"                 # BUY / BUY SMALL / WAIT / NO DATA
    strategy: str = ""
    key: str = ""
    score: float = 0.0
    parts: dict = field(default_factory=dict)
    signal_date: str = ""
    regime: str = ""
    grade: str = "-"
    close: float = np.nan
    chase_max: float = np.nan
    stop: float = np.nan
    stop_pct: float = np.nan
    t1: float = np.nan
    t2: float = np.nan
    trail: str = ""
    exit_rule: str = ""
    exit_side: str = ""                  # "above" / "below": the next CLOSE that triggers the strategy exit
    exit_level: float = np.nan
    time_exit: str = ""
    risk_pct: float = 0.0
    units: float = 0.0
    money: float = 0.0
    risk_money: float = 0.0
    n: int = 0
    win: float = np.nan
    win_lo: float = np.nan
    avg_r: float = np.nan
    orders: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    others: list = field(default_factory=list)

    def headline(self) -> str:
        if self.action in ("WAIT", "NO DATA"):
            return f"{self.symbol}: {self.action}" + (f" ({self.notes[0]})" if self.notes else "")
        return (f"{self.symbol}: {self.action} · {self.strategy} · score {self.score:.0f}/100 · entry ≤ "
                f"{px(self.chase_max)} · stop {px(self.stop)} ({self.stop_pct:.1f}%) · T1 {px(self.t1)}"
                + (f" · T2 {px(self.t2)}" if np.isfinite(self.t2) else ""))


def _round_units(u: float, price: float) -> float:
    if u <= 0:
        return 0.0
    step = 10 ** math.floor(math.log10(max(u, 1e-12))) / 1000 if price < 1 else (1.0 if price > 50 else 0.001)
    return math.floor(u / step) * step


def _add_days(d: pd.Timestamp, k: int, market: str) -> str:
    return str((d + (pd.offsets.BDay(k) if market == "psx" else pd.Timedelta(days=k))).date())


def make(ctx: Ctx, account: float = 1000.0, max_risk: float = 1.0, i: int | None = None) -> Ticket:
    x, mk = ctx.x, ctx.market
    t = Ticket(ctx.symbol, mk)
    n = len(x)
    if n < L.WARMUP + 20:
        t.action, t.notes = "NO DATA", [f"needs {L.WARMUP + 20} daily candles, has {n}"]
        return t
    i = n - 1 if i is None else i
    r = x.iloc[i]
    t.signal_date, t.regime, t.close = str(r.date.date()), str(r.regime), float(r.close)
    t.grade = "A" if r.bench_up == 1 else "B" if r.bench_up == 0 else "-"
    firing = [L.STRATEGIES[k].name for k in L.STRATEGIES if ctx.masks[k][i]]
    b = best(ctx, i)
    traps = getattr(ctx, "traps", None)
    if b is None and traps is not None and bool(traps.hard.iat[i] or traps.trap.iat[i]):
        t.notes = ["Trap, no buy: " + "; ".join(traps.why.iat[i])]
        if not bool(traps.hard.iat[i]):
            t.notes.append("Only dip-buy tools are allowed after a spike (" + ", ".join(L.NAMES[k] for k in DIP_KEYS)
                           + "); none fires today.")
        return t
    if b is None:
        t.notes = (["no strategy fires today"] if not firing else
                   [f"{', '.join(firing)} fire(s), but not the right tool for a {t.regime} market"])
        t.notes.append("Right tools now: " + ", ".join(L.NAMES[k] for k in L.ROUTE.get(t.regime, [])))
        return t
    s = L.STRATEGIES[b["key"]]
    t.action, t.key, t.strategy, t.score, t.parts = b["action"], s.key, s.name, b["score"], b["parts"]
    t.n, t.win, t.win_lo, t.avg_r = b["n"], b["win"], b["win_lo"], b["avg_r"]
    t.notes, t.others = list(b["notes"]), [f for f in firing if f != s.name]
    atr = float(r.atr)
    ref = t.close * (1 + L.SLIP[mk])
    t.chase_max = t.close + L.CHASE_ATR * atr
    stop = s.stop(x, i, ref)
    stop = max(stop, ref * (1 - L.MAX_STOP_PCT[mk] / 100))
    risk = ref - stop
    if not np.isfinite(stop) or risk <= 0:
        t.action, t.notes = "WAIT", ["no valid stop below the price today"]
        return t
    t.stop, t.stop_pct = stop, risk / ref * 100
    t.t1 = ref + (s.t1_r or 1.0) * risk if s.t1_r else np.nan
    t.t2 = ref + s.t2_r * risk if s.t2_r else np.nan
    t.trail = (f"once +1R or after T1: stop = highest daily close − {s.trail_atr:g} × ATR (ATR now {px(atr)})"
               if s.trail_atr else "")
    side, lvl = exit_level(x, s.key, i)
    t.exit_rule = _exit_words(s.key, side, lvl)
    t.exit_side, t.exit_level = side, lvl
    t.time_exit = _add_days(r.date, s.hold, mk)
    # size
    kr, why = L.kelly_risk(b["past"], max_risk)
    if b["n"] < 3:
        kr, why = PROBE * max_risk, "probe size: fewer than 3 past trades of this strategy here"
    if t.action == "BUY SMALL":
        kr *= 0.5
    if t.grade == "B":
        kr *= L.B_SIZE
    if t.action == "WAIT":
        kr = 0.0
    units = account * kr / 100 / risk if kr > 0 else 0.0
    units = min(units, account * MAX_POS_PCT / 100 / ref)
    t.units = _round_units(units, ref)
    t.money, t.risk_money = t.units * ref, t.units * risk
    t.risk_pct = t.risk_money / account * 100 if account else 0.0
    if t.action != "WAIT":
        t.notes.append(f"Size: {why}.")
    # the orders, in the order you place them
    when = OPEN_TIME[mk]
    o = [f"1. BUY {t.units:,.8g} {ctx.symbol} at {when} (market order), or a LIMIT BUY at {px(t.chase_max)}. "
         f"If it opens above {px(t.chase_max)}, skip it: don't chase. Valid for that open only.",
         f"2. Right after the fill: STOP-LOSS for all units at {px(t.stop)} "
         f"(a stop-limit a little under it on Binance). Loss if hit ≈ {t.risk_money:,.2f}."]
    if np.isfinite(t.t1):
        o.append(f"3. LIMIT SELL 50% at T1 {px(t.t1)} (+{(t.t1 / ref - 1) * 100:.1f}%). "
                 f"When it fills, move the stop to break-even {px(ref * (1 + 2 * L.FEE[mk]))}.")
    k = len(o) + 1
    if np.isfinite(t.t2):
        o.append(f"{k}. LIMIT SELL the rest at T2 {px(t.t2)} (+{(t.t2 / ref - 1) * 100:.1f}%)."); k += 1
    if t.trail:
        o.append(f"{k}. Trail: {t.trail}."); k += 1
    if t.exit_rule:
        o.append(f"{k}. Exit rule: {t.exit_rule}."); k += 1
    o.append(f"{k}. Time exit: still holding after the {t.time_exit} candle → sell at the next open.")
    t.orders = o if t.action != "WAIT" else []
    if t.action == "WAIT":
        t.notes.insert(0, f"best candidate {s.name} scored {t.score:.0f}/100 (BUY SMALL needs {SCORE_SMALL:.0f})")
    return t


def ticket(df: pd.DataFrame, symbol: str = "", market: str = "crypto", bench: pd.DataFrame | None = None,
           account: float = 1000.0, max_risk: float = 1.0) -> Ticket:
    return make(context(df, symbol, market, bench), account, max_risk)


def text(t: Ticket, live: float | None = None) -> str:
    """Phone / terminal text of a ticket."""
    head = f"🎫 {t.symbol} · {t.action}"
    if t.action in ("WAIT", "NO DATA"):
        return head + "\n" + "\n".join("• " + n for n in t.notes)
    lines = [head + f" · {t.strategy} · score {t.score:.0f}/100 · grade {t.grade} · {t.regime}",
             f"Signal: daily close {t.signal_date} at {px(t.close)}"]
    if live is not None and np.isfinite(_f(live)):
        if live > t.chase_max:
            lines.append(f"⚠ Live price {px(live)} is above the chase cap {px(t.chase_max)}: MISSED, don't chase.")
        elif live <= t.stop:
            lines.append(f"⚠ Live price {px(live)} is at/below the stop: the setup failed, skip it.")
        else:
            lines.append(f"Live price {px(live)}: still inside the entry zone.")
    lines += t.orders
    if t.n:
        lines.append(f"Tested here: {t.n} past trades, won {t.win:.0f}% (95% range from {t.win_lo:.0f}%), "
                     f"avg {t.avg_r:+.2f}R.")
    else:
        lines.append("No past trades of this strategy on this symbol: probe size only.")
    if t.others:
        lines.append("Also firing: " + ", ".join(t.others))
    lines += ["• " + n for n in t.notes]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------
# Open trades: exact orders NOW
# ------------------------------------------------------------------------------------------------------
def follow(df: pd.DataFrame, key: str, entry_date, entry: float, stop: float, market: str = "crypto",
           bench: pd.DataFrame | None = None, half_sold: bool = False, live: float | None = None,
           symbol: str = "") -> dict:
    """Replay an open trade with the lab rules and say exactly what to do now."""
    if key not in L.STRATEGIES:
        return dict(action="ERROR", lines=[f"unknown strategy '{key}': use one of {', '.join(L.STRATEGIES)}"])
    x = L.indicators(df, bench)
    s = L.STRATEGIES[key]
    d0 = pd.Timestamp(entry_date).normalize()
    idx = np.flatnonzero(x.date.dt.normalize().to_numpy() >= d0.to_datetime64())
    if not len(idx):
        return dict(action="WAIT", lines=["The entry date is after the last completed candle: check again "
                                          "after the next daily close."])
    j = int(idx[0])
    if not (entry > stop > 0):
        return dict(action="ERROR", lines=["The stop must be below the entry price."])
    # Bought away from the candle's open (mid-candle): its earlier high / low may have printed before you were in,
    # so that candle only counts by its close; the replay starts on the next candle.
    at_open = abs(entry / float(x.open.iat[j]) - 1) <= 0.005
    if not at_open and float(x.close.iat[j]) <= stop:
        return dict(action="EXIT NOW", lines=[f"The {x.date.iat[j].date()} candle closed at {px(x.close.iat[j])}, under "
                                              f"your stop {px(stop)}. If you still hold it: SELL NOW."])
    w = L.walk(x, s, j, float(entry), float(stop), market, half=bool(half_sold), start=None if at_open else j + 1)
    fee = L.FEE[market]
    risk = entry - stop
    last = x.iloc[-1]
    lines = []
    if not w["open"]:
        out_i = min(w["out"], len(x) - 1)
        when = x.date.iat[out_i].date()
        r = w["ret"] / (risk / entry)
        lines.append(f"The rules already closed this trade on {when}: {w['why']} ({w['ret'] * 100:+.1f}%, {r:+.2f}R).")
        lines.append("If you still hold it: SELL NOW (market, or a limit near the bid)"
                     + (" and bank the profit." if w["ret"] > 0 else ": the rule says the trade is over."))
        return dict(action="EXIT NOW", lines=lines, state=w)
    cur_stop = w["stop"]
    action = "HOLD"
    if live is not None and np.isfinite(_f(live)) and live <= cur_stop:
        action = "EXIT NOW"
        lines.append(f"Live price {px(live)} is at/under your stop {px(cur_stop)}: SELL NOW if the stop "
                     "order didn't fill.")
    if action == "HOLD" and float(last.close) <= cur_stop:
        action = "EXIT NOW"
        lines.append(f"The last close {px(last.close)} is already under the stop {px(cur_stop)}: a stop order there "
                     f"would fill at once. Sell {'the remaining half' if w['half'] else 'it'} now.")
    if w["exit_now"]:
        action = "SELL AT NEXT OPEN"
        lines.append(f"The {s.name} exit fired on the {last.date.date()} close: sell what's left at the next open.")
    if w["half"] and not half_sold:
        lines.append(f"T1 {px(w['t1'])} was reached: you should have sold 50% there. If not, sell half now.")
        action = "SELL HALF" if action == "HOLD" else action
        if action == "EXIT NOW":
            lines[-2:] = [f"T1 {px(w['t1'])} was reached (you should have sold 50% there), and price has since "
                          f"fallen under the break-even stop {px(cur_stop)}: sell everything that's left now."]
    raised = cur_stop > stop + 1e-12
    if raised and action == "HOLD":
        action = "RAISE STOP"
    units_left = "the remaining half" if w["half"] else "all units"
    lines.append(f"Stop order now: {px(cur_stop)} for {units_left}"
                 + (" (moved up from your first stop)." if raised else "."))
    if not w["half"] and np.isfinite(w["t1"]):
        lines.append(f"Limit sell 50% at T1 {px(w['t1'])}; when it fills, stop to break-even "
                     f"{px(entry * (1 + 2 * fee))}.")
    if np.isfinite(w["t2"]):
        lines.append(f"Limit sell the rest at T2 {px(w['t2'])}.")
    if s.trail_atr:
        tr_lvl = w["best"] - s.trail_atr * float(last.atr)
        on = w["half"] or w["best"] >= entry + risk
        lines.append(f"Trail ({'ON' if on else 'starts at +1R = ' + px(entry + risk) + ' close'}): stop = best close "
                     f"({px(w['best'])}) − {s.trail_atr:g} × ATR ({px(last.atr)}) = {px(tr_lvl)}"
                     + ("; still under your stop, so the stop stays." if tr_lvl <= cur_stop else "; it only moves up."))
    side, lvl = exit_level(x, key, len(x) - 1)
    ex = _exit_words(key, side, lvl)
    if ex and not w["exit_now"]:
        lines.append("Next close: " + ex + ".")
    days_left = w["last_day"] - (len(x) - 1)
    if days_left <= 0:
        lines.append("Time limit reached: sell at the next open.")
        action = "SELL AT NEXT OPEN"
    else:
        lines.append(f"Time limit: {days_left} more daily candle(s), then sell at the next open.")
    if action == "EXIT NOW":                       # no orders to keep: the trade is over
        lines = [ln for ln in lines if not ln.startswith(("Stop order now", "Limit sell", "Trail", "Next close",
                                                          "Time limit"))]
    r_now = (float(last.close) - entry) / risk
    lines.insert(0, f"{symbol or ''} {s.name}: entered {px(entry)} on {x.date.iat[j].date()}, last close "
                    f"{px(last.close)} ({r_now:+.2f}R).".strip())
    return dict(action=action, lines=lines, state=w)


# ------------------------------------------------------------------------------------------------------
# Back-test of the ticket rule itself (walk-forward safe: the score only uses the past)
# ------------------------------------------------------------------------------------------------------
def backtest(ctx: Ctx) -> pd.DataFrame:
    x, mk = ctx.x, ctx.market
    o, c, atr = (x[k].to_numpy(float) for k in ("open", "close", "atr"))
    n = len(x)
    rows = []
    i = L.WARMUP
    while i < n - 1:
        b = best(ctx, i)
        if b is None or b["action"] == "WAIT" or not np.isfinite(atr[i]):
            i += 1
            continue
        s = L.STRATEGIES[b["key"]]
        j = i + 1
        if o[j] > c[i] + L.CHASE_ATR * atr[i]:
            i += 1
            continue
        fill = o[j] * (1 + L.SLIP[mk])
        stop = max(s.stop(x, i, fill), fill * (1 - L.MAX_STOP_PCT[mk] / 100))
        if not np.isfinite(stop) or stop >= fill:
            i += 1
            continue
        w = L.walk(x, s, j, fill, stop, mk)
        ret, out = w["ret"], w["out"]
        if w["open"]:
            ret += w["left"] * L._ret(fill, c[-1] * (1 - L.SLIP[mk]), L.FEE[mk])
            out = n - 1
        size = (1.0 if b["action"] == "BUY" else 0.5) * (L.B_SIZE if b["grade"] == "B" else 1.0)
        r = ret / ((fill - stop) / fill)
        rows.append(dict(symbol=ctx.symbol, date=x.date.iat[j], strategy=s.key, action=b["action"],
                         score=b["score"], grade=b["grade"], r=r, ret=ret * 100, size=size, exit=w["why"],
                         oos=i >= L.WARMUP + int((n - L.WARMUP) * L.IS_FRAC)))
        i = max(out, i + 1)
    return pd.DataFrame(rows, columns=["symbol", "date", "strategy", "action", "score", "grade", "r", "ret", "size",
                                       "exit", "oos"])


def history(root: str = ".") -> pd.DataFrame:
    bench = pd.read_csv(os.path.join(root, "tests/data/BTC_close_1d.csv"))
    out = [backtest(context(pd.read_csv(os.path.join(root, p)), sym, mk, bench)) for sym, p, mk in L.STUDY]
    return pd.concat(out, ignore_index=True)


def history_table(tr: pd.DataFrame) -> pd.DataFrame:
    def row(name, t):
        if t.empty:
            return dict(tickets=name, trades=0)
        per = t.groupby("symbol").r.mean()
        return dict(tickets=name, trades=len(t), won=(t.r > 0).mean() * 100, avg_r=t.r.mean(),
                    sized_r=(t.r * t["size"]).sum() / max(len(t), 1), pf=t.r[t.r > 0].sum() / max(-t.r[t.r < 0].sum(), 1e-9),
                    after_split=f"{int(t.oos.sum())} / {t[t.oos].r.mean():+.2f}R" if t.oos.any() else "0",
                    coins_positive=f"{int((per > 0).sum())}/{per.size}")
    return pd.DataFrame([row("All tickets (BUY + BUY SMALL)", tr), row("BUY only (score ≥ 65)", tr[tr.action == "BUY"]),
                         row("BUY SMALL only (50-64)", tr[tr.action == "BUY SMALL"]),
                         row("Grade A tickets", tr[tr.grade == "A"]), row("Grade B tickets", tr[tr.grade == "B"])])


# ------------------------------------------------------------------------------------------------------
# Scan many symbols, record, grade
# ------------------------------------------------------------------------------------------------------
def scan(symbols: list[str], fetch, market: str = "crypto", bench: pd.DataFrame | None = None,
         account: float = 1000.0, max_risk: float = 1.0, workers: int = 6) -> list[Ticket]:
    def one(sym):
        try:
            return ticket(fetch(sym), sym, market, bench, account, max_risk)
        except Exception as e:
            t = Ticket(sym, market, action="NO DATA")
            t.notes = [f"no data ({type(e).__name__})"]
            return t
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        out = list(ex.map(one, symbols))
    order = {"BUY": 0, "BUY SMALL": 1, "WAIT": 2, "NO DATA": 3}
    return sorted(out, key=lambda t: (order.get(t.action, 9), -t.score))


def table(ts: list[Ticket]) -> pd.DataFrame:
    return pd.DataFrame([dict(symbol=t.symbol, action=t.action, strategy=t.strategy, score=round(t.score),
                              grade=t.grade, regime=t.regime, signal=t.signal_date, close=t.close,
                              entry_max=t.chase_max, stop=t.stop, stop_pct=t.stop_pct, t1=t.t1, t2=t.t2,
                              time_exit=t.time_exit, units=t.units, money=t.money, risk_money=t.risk_money,
                              tested=t.n, won=t.win, avg_r=t.avg_r) for t in ts])


def load(path: str | None = None) -> list[dict]:
    try:
        with open(path or FILE) as f:
            return json.load(f)
    except Exception:
        return []


def save(rows: list[dict], path: str | None = None) -> None:
    p = path or FILE
    os.makedirs(os.path.dirname(p), exist_ok=True)
    clean = [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()} for r in rows]
    with open(p, "w") as f:
        json.dump(clean, f, indent=1)


def record(ts: list[Ticket], path: str | None = None) -> int:
    """Store new BUY / BUY SMALL tickets (one per symbol + signal date + strategy)."""
    rows = load(path)
    have = {(r["symbol"], r["signal_date"], r["key"]) for r in rows}
    added = 0
    for t in ts:
        if t.action in ("BUY", "BUY SMALL") and (t.symbol, t.signal_date, t.key) not in have:
            d = asdict(t)
            d.pop("orders"), d.pop("parts")
            d.update(status="PENDING", r=None, closed=None)
            rows.append(d)
            added += 1
    if added:
        save(rows, path)
    return added


def grade(fetch, market: str = "crypto", bench: pd.DataFrame | None = None, path: str | None = None) -> pd.DataFrame:
    """Replay every recorded ticket with the real candles since its signal: MISSED / OPEN / closed with R."""
    rows = load(path)
    for r in rows:
        if r.get("status") in ("CLOSED", "MISSED") or r.get("market", market) != market:
            continue
        try:
            x = L.indicators(fetch(r["symbol"]), bench)
        except Exception:
            continue
        after = np.flatnonzero(x.date.dt.normalize().to_numpy() > pd.Timestamp(r["signal_date"]).to_datetime64())
        if not len(after):
            continue
        j = int(after[0])
        op = float(x.open.iat[j])
        if op > r["chase_max"]:
            r.update(status="MISSED", closed=str(x.date.iat[j].date()))
            continue
        fill = op * (1 + L.SLIP[market])
        stop = max(L.STRATEGIES[r["key"]].stop(x, j - 1, fill), fill * (1 - L.MAX_STOP_PCT[market] / 100))
        if not (np.isfinite(stop) and stop < fill):
            r.update(status="MISSED", closed=str(x.date.iat[j].date()))
            continue
        w = L.walk(x, L.STRATEGIES[r["key"]], j, fill, stop, market)
        rr = (float(x.close.iat[-1]) - fill) / (fill - stop) if w["open"] else w["ret"] / ((fill - stop) / fill)
        r.update(status="OPEN" if w["open"] else "CLOSED", r=round(float(rr), 3), exit=w["why"],
                 closed=None if w["open"] else str(x.date.iat[min(w["out"], len(x) - 1)].date()))
    save(rows, path)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Mizan trade tickets: exact orders for every signal and open trade.")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--market", default="crypto", choices=["crypto", "psx"])
    ap.add_argument("--list", help="crypto list (MAJOR, BINANCE_ALL, ...) or PSX index (KMI30, ...)")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--csv")
    ap.add_argument("--bench")
    ap.add_argument("--account", type=float, default=1000.0)
    ap.add_argument("--risk", type=float, default=1.0, help="max risk per trade, %% of the account")
    ap.add_argument("--all", action="store_true", help="print WAIT tickets too")
    ap.add_argument("--send", action="store_true", help="send BUY tickets to your phone (alerts.py channels)")
    ap.add_argument("--record", action="store_true", help="store BUY tickets in mizan_data/tickets.json")
    ap.add_argument("--grade", action="store_true", help="grade the stored tickets")
    ap.add_argument("--manage", metavar="SYMBOL")
    ap.add_argument("--entry", type=float)
    ap.add_argument("--stop", type=float)
    ap.add_argument("--date")
    ap.add_argument("--strategy", default="")
    ap.add_argument("--half", action="store_true", help="you already sold half at T1")
    ap.add_argument("--history", action="store_true", help="ticket back-test on the bundled real data")
    a = ap.parse_args(argv)
    if a.history:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(history_table(history(os.path.dirname(os.path.abspath(__file__)))).round(2).to_string(index=False))
        return
    if a.csv:
        df = pd.read_csv(a.csv)
        bench = pd.read_csv(a.bench) if a.bench else None
        if a.manage:
            res = follow(df, a.strategy, a.date, a.entry, a.stop, a.market, bench, a.half, symbol=a.manage)
            print(res["action"] + "\n" + "\n".join(res["lines"]))
        else:
            print(text(ticket(df, a.symbols[0] if a.symbols else os.path.basename(a.csv), a.market, bench,
                              a.account, a.risk)))
        return
    import data
    if a.market == "crypto":
        def fetch(s):
            return data.crypto_history(data.crypto_base(s), 2)
        try:
            bench = data.crypto_benchmark(2)
        except Exception:
            bench = None
    else:
        def fetch(s):
            return data.psx_history(s, 2)
        bench = None
    if a.manage:
        res = follow(fetch(a.manage), a.strategy, a.date, a.entry, a.stop, a.market, bench, a.half, symbol=a.manage)
        print(res["action"] + "\n" + "\n".join(res["lines"]))
        return
    if a.grade:
        g = grade(fetch, a.market, bench)
        print(g[["symbol", "signal_date", "strategy", "action", "status", "r"]].to_string(index=False)
              if len(g) else "No recorded tickets.")
        return
    syms = [s.upper() for s in a.symbols]
    if a.list:
        syms = (data.crypto_universe(a.list) if a.market == "crypto" else data.psx_universe(a.list))[:a.max]
    if not syms:
        ap.error("give symbols, --list, --manage, --csv or --history")
    ts = scan(syms, fetch, a.market, bench, a.account, a.risk)
    shown = [t for t in ts if a.all or t.action in ("BUY", "BUY SMALL")]
    print("\n\n".join(text(t) for t in shown) if shown else f"No BUY tickets among {len(ts)} symbols today.")
    if a.record:
        print(f"\nRecorded {record(ts)} new ticket(s).")
    if a.send:
        import alerts
        buys = [t for t in ts if t.action in ("BUY", "BUY SMALL")]
        if buys:
            body = "\n\n".join(text(t) for t in buys)
            print("\n".join(alerts.send(alerts.channels_from_env(), body, call=False,
                                        title=f"Mizan tickets: {len(buys)} BUY", priority=4, tags=["ticket"])))


if __name__ == "__main__":
    sys.exit(main())
