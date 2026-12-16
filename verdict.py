"""
verdict.py: v4.19 ONE ANSWER per coin. The dashboard and the Smart money desk can no longer contradict each other.

Why this exists
---------------
The dashboard (engine.py) buys STRENGTH: its score rises when price is above its averages with momentum. The Smart
money desk (smc.py) buys PULL-BACKS: its entry is a limit under the price, reached when price is falling, which is
exactly when the dashboard's momentum score is weak. On the bundled daily candles the SMC desk had a live buy plan on
10 days and the dashboard said Buy on none of them (Wait on 8, Exit / avoid on 2). Two screens, two methods, two
answers for the same coin.

The rule now
------------
1. DIRECTION comes first and is read once, from the completed daily candles (trend()):
       swing structure   higher highs + higher lows (smc.major_trend); turns only on a close beyond the protected level
       50-day trend      close above a rising 50-day average (smc.daily_bias)
       trend line        close above the dashboard's own trend reference (engine g_downtrend)
       dashboard score   Buy / Wait / Exit-avoid (engine.label_for)
   DOWN  = any one of the four is down          -> AVOID. No desk may show a buy, on any timeframe.
   UP    = structure up, 50-day trend up, above the trend line, score not Exit / avoid
   MIXED = everything else                      -> a plan may be shown, at half size.
2. The ENTRY then comes from whichever desk has one, with its exact figures:
       dashboard plan NEW / OPEN (locked, v4.18)  -> BUY            (buy strength, at market inside the zone)
       SMC setup pending / in the zone            -> BUY PULL-BACK  (limit order under the price)
       neither                                    -> WAIT, with the two levels to watch
   A filled SMC trade is reported as MANAGE with its stop and targets.
3. The last completed candle is read too (candles.py) and reported; a bearish candle on the signal day is a warning.

Honest limits: this makes the screens CONSISTENT; it is not evidence of profit. On the three bundled coins (all fell
60-90% in the year) every planner's buy days lost on average, in and out of a downtrend (BACKTEST.md, v4.19).

Pure functions, no Streamlit, no network: tests/test_verdict.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import engine
import smc

ENABLED = True
px = smc.px                    # four significant digits for small coin prices
WORD = {1: "UP", 0: "MIXED", -1: "DOWN"}


@dataclass
class Trend:
    state: int = 0                       # +1 up, 0 mixed, -1 down
    checks: list = field(default_factory=list)      # (name, +1 / 0 / -1, text)
    turn: str = ""                       # what would have to happen for a DOWN read to end
    why: str = ""                        # the down reasons in one line ("" unless DOWN)
    candle: str = ""                     # the last completed candle, in words
    candle_bias: int = 0
    as_of: str = ""
    protected: float = np.nan            # close beyond it turns the swing structure
    major: int = 0

    @property
    def word(self) -> str:
        return WORD[self.state]


@dataclass
class Verdict:
    action: str = "WAIT"                 # BUY / BUY PULL-BACK / MANAGE / WAIT / AVOID
    tone: str = "wait"                   # buy / wait / sell (for colours)
    source: str = ""                     # which desk the figures come from
    headline: str = ""
    entry: float = np.nan
    entry_lo: float = np.nan             # buy zone (dashboard plan) or the gap (SMC)
    entry_hi: float = np.nan
    stop: float = np.nan
    t1: float = np.nan
    t2: float = np.nan
    limit: bool = False                  # True = a resting limit order under the price
    half: bool = False                   # True = half size (direction is MIXED)
    trend: Trend = field(default_factory=Trend)
    notes: list = field(default_factory=list)
    watch_up: float = np.nan             # WAIT / AVOID: a close above it is the next bullish step
    watch_dn: float = np.nan             # a close under it breaks the structure

    @property
    def has_levels(self) -> bool:
        return bool(np.isfinite(self.entry) and np.isfinite(self.stop) and self.entry > self.stop > 0)

    @property
    def risk_pct(self) -> float:
        return (self.entry - self.stop) / self.entry * 100 if self.has_levels else np.nan

    def rr(self, target: float) -> float:
        return (target - self.entry) / (self.entry - self.stop) if self.has_levels and np.isfinite(target) else np.nan


def _ok(x) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def trend(d: pd.DataFrame) -> Trend:
    """Direction of one symbol from its COMPLETED daily candles. `d` is the scored engine frame (engine.analyse)."""
    t = Trend()
    if d is None or len(d) < smc.MIN_BARS or "score" not in d:
        t.checks.append(("History", 0, f"under {smc.MIN_BARS} daily candles: the trend cannot be read yet"))
        return t
    r = d.iloc[-1]
    t.as_of = str(pd.Timestamp(r.date).date())
    last = float(r.close)
    fr = smc._frame(d[["date", "open", "high", "low", "close", "volume"]])
    sw = smc.find_swings(fr.high.to_numpy(float), fr.low.to_numpy(float), smc.PRESETS["1d"].swing)
    major, prot = smc.major_trend(fr, sw)
    mj, pl = int(major[-1]), float(prot[-1])
    t.major, t.protected = mj, pl
    lab = [s for s in sw if s.known <= len(fr) - 1]
    hs, ls = [s.price for s in lab if s.kind == "H"][-2:], [s.price for s in lab if s.kind == "L"][-2:]
    seq = ""
    if len(hs) == 2 and len(ls) == 2:
        seq = (f" Last two swing highs {px(hs[0])} → {px(hs[1])} ({'higher' if hs[1] > hs[0] else 'lower'}), "
               f"lows {px(ls[0])} → {px(ls[1])} ({'higher' if ls[1] > ls[0] else 'lower'}).")
    if mj > 0:
        t.checks.append(("Swing structure", 1, f"up: it only turns down on a daily close under {px(pl)} "
                                               f"({(pl / last - 1) * 100:+.1f}%)." + seq))
    elif mj < 0:
        t.checks.append(("Swing structure", -1, f"down: it only turns up on a daily close above {px(pl)} "
                                                f"({(pl / last - 1) * 100:+.1f}%)." + seq))
    else:
        t.checks.append(("Swing structure", 0, "not set yet (no swing has been broken)." + seq))
    b = int(smc.daily_bias(fr)[-1])
    ema = float(fr.ema50.iloc[-1]) if np.isfinite(fr.ema50.iloc[-1]) else np.nan
    t.checks.append(("50-day trend", b, {1: "up: close above a rising 50-day average",
                                         -1: "down: close under a falling 50-day average",
                                         0: "flat: price and the 50-day average disagree"}[b]
                     + (f" ({px(ema)})." if _ok(ema) else ".")))
    below = bool(r.get("g_downtrend", False))
    ref = r.get("trend_ref", np.nan)
    t.checks.append(("Trend line", -1 if below else 1,
                     f"close {'under' if below else 'above'} its {r.get('trend_kind', 'trend average')}"
                     + (f" ({px(float(ref))})." if _ok(ref) else ".")))
    label, tone = engine.label_for(r.score)
    sc = {"buy": 1, "wait": 0, "sell": -1}[tone]
    t.checks.append(("Dashboard score", sc, f"{label} ({float(r.score):+.1f})." if _ok(r.score) else f"{label}."))
    wk = r.get("wk_trend", np.nan)
    if _ok(wk):
        t.checks.append(("Weekly trend (information)", 0, {1: "up", -1: "down"}.get(int(wk), "flat") + "."))
    t.candle_bias = int(r.get("cdl_bias", 0) or 0)
    name = str(r.get("cdl_name", "") or "")
    rng = float(r.high - r.low)
    pos = (last - float(r.low)) / rng * 100 if rng > 0 else 50.0
    t.candle = ((f"{name} ({ {1: 'bullish', -1: 'bearish', 0: 'neutral'}[t.candle_bias] })" if name else
                 f"{'up' if r.close >= r.open else 'down'} candle, no pattern")
                + f", closed at {pos:.0f}% of its range")
    core = [c for c in t.checks if not c[0].startswith("Weekly")]
    downs = [c for c in core if c[1] < 0]
    if downs:
        t.state = -1
        t.why = "; ".join(f"{n.lower()} {txt.split(':')[0].split('(')[0].strip().rstrip('.')}" for n, _, txt in downs)
        need = []
        if mj < 0 and _ok(pl):
            need.append(f"a daily close above {px(pl)}")
        if b < 0 and _ok(ema):
            need.append(f"closes back above the 50-day average ({px(ema)}) until it turns up")
        if below and _ok(ref):
            need.append(f"a close above the trend line {px(float(ref))}")
        if sc < 0:
            need.append("the dashboard score back above Exit / avoid")
        t.turn = ", and ".join(need)
    elif mj > 0 and b > 0 and not below and sc >= 0:
        t.state = 1
    return t


def final(d: pd.DataFrame, plan: engine.Plan | None, an: smc.Analysis | None, tr: Trend | None = None) -> Verdict:
    """The one answer: direction from trend(d), exact figures from the dashboard plan or the SMC setup.
    `plan` = engine.trade_plan (locked); `an` = smc.analyse of the same symbol (any timeframe)."""
    tr = tr or trend(d)
    v = Verdict(trend=tr)
    st = getattr(an, "setup", None) or getattr(an, "overruled", None) if an is not None else None
    tf = smc.TF_LABEL.get(an.tf, an.tf).lower() if an is not None else ""
    if an is not None:
        v.watch_up, v.watch_dn = an.watch_level, an.invalid_level
    plan_live = plan is not None and plan.locked and plan.status in ("NEW", "OPEN") and plan.grade != "No trade"
    smc_live = st is not None and st.status == "PENDING" and not st.blocked
    smc_in = st is not None and st.status == "ACTIVE"
    if tr.candle:
        v.notes.append(f"Last completed candle ({tr.as_of}): {tr.candle}.")
    if tr.state < 0:                                                    # ---- direction is down: nobody buys
        v.action, v.tone = "AVOID", "sell"
        v.headline = (f"AVOID: the daily trend is down ({tr.why}). No buy on any desk or timeframe. "
                      + (f"This ends with {tr.turn}." if tr.turn else ""))
        if smc_live or smc_in:
            v.notes.append(f"The Smart money desk has a {tf} plan (entry {px(st.entry)}, stop {px(st.stop)}). It is "
                           "OVERRULED: a pull-back plan inside a daily downtrend is a bounce, the kind that failed "
                           "most often in the test." + (" If you are already in it: keep the stop, take target 1, "
                                                        "add nothing." if smc_in else ""))
        if plan is not None and plan.locked and plan.status in ("NEW", "OPEN"):
            v.notes.append(f"The dashboard signal of {plan.signal_date} (entry {px(plan.entry)}) is overruled too. "
                           f"If you hold it: the stop stays at {px(plan.stop)}.")
        return v
    v.half = tr.state == 0
    size = " Half size: the direction is mixed, not a clean uptrend." if v.half else ""
    if smc_in:                                                          # ---- already in a filled SMC trade
        v.action, v.tone, v.source = "MANAGE", "wait", f"Smart money desk, {tf}"
        v.entry, v.entry_lo, v.entry_hi = st.fill if _ok(st.fill) else st.entry, st.zone_lo, st.zone_hi
        v.stop, v.t1, v.t2 = (st.live_stop if _ok(st.live_stop) else st.stop), st.t1, st.t2
        v.headline = (f"MANAGE: the {tf} pull-back order at {px(st.entry)} is filled. Stop {px(v.stop)}, "
                      + ("target 1 done, rest at " if st.half else f"target 1 {px(st.t1)}, target 2 ") + f"{px(st.t2)}. "
                      "No new entry.")
    elif plan_live:                                                     # ---- the dashboard's locked signal
        v.action, v.tone, v.source = "BUY", "buy", f"Dashboard signal of {plan.signal_date}"
        v.entry, (v.entry_lo, v.entry_hi) = plan.entry, plan.entry_zone
        v.stop, v.t1, v.t2 = plan.stop, plan.target1, plan.target2
        v.headline = (f"BUY (grade {plan.grade}): inside {px(plan.entry_zone[0])} – {px(plan.entry_zone[1])}, never "
                      f"above {px(plan.max_chase)}. Stop {px(plan.stop)}, target 1 {px(plan.target1)}, target 2 "
                      f"{px(plan.target2)}. These levels are fixed on {plan.signal_date}." + size)
        if smc_live and st.entry < plan.entry:
            v.notes.append(f"Cheaper entry if it pulls back: the Smart money desk's {tf} limit at {px(st.entry)} "
                           f"(stop {px(st.stop)}). Same direction, a second way in; do not take both at full size.")
    elif smc_live:                                                      # ---- a pull-back limit order
        v.action, v.tone, v.source, v.limit = "BUY PULL-BACK", "buy", f"Smart money desk, {tf}", True
        v.entry, v.entry_lo, v.entry_hi = st.entry, st.zone_lo, st.zone_hi
        v.stop, v.t1, v.t2 = st.stop, st.t1, st.t2
        v.headline = (f"BUY PULL-BACK: LIMIT order at {px(st.entry)} (gap {px(st.zone_lo)} – {px(st.zone_hi)}), not "
                      f"at market. Stop {px(st.stop)}, target 1 {px(st.t1)}, target 2 {px(st.t2)}. Cancel it if "
                      f"price reaches target 1 first." + size)
        v.notes.append("The dashboard shows Wait while this order rests. That is expected, not a conflict: the "
                       "dashboard scores momentum, and a pull-back is a pause in momentum. Direction (above) is up "
                       "or mixed on both screens.")
    else:
        v.action, v.tone = "WAIT", "wait"
        bits = []
        if plan is not None and plan.locked and plan.status_note:
            bits.append(plan.status_note)
        if _ok(v.watch_up):
            bits.append(f"Next bullish step: a close above {px(v.watch_up)}.")
        if _ok(v.watch_dn):
            bits.append(f"A close under {px(v.watch_dn)} breaks the short-term structure.")
        v.headline = (f"WAIT: the daily trend is {tr.word.lower()} but no desk has an entry now. " + " ".join(bits)).strip()
    return v


def figures(v: Verdict, account: float = 0.0, risk_pct: float = 1.0, max_pos_pct: float = 25.0,
            cost_per_side: float = 0.001) -> list:
    """The exact numbers as (label, value) rows: prices, distances in %, reward : risk, and the size for an account."""
    if not v.has_levels:
        rows = []
        if _ok(v.watch_up):
            rows.append(("Close above (next bullish step)", px(v.watch_up)))
        if _ok(v.watch_dn):
            rows.append(("Close under (structure breaks)", px(v.watch_dn)))
        if _ok(v.trend.protected) and v.trend.major:
            rows.append((f"Swing trend turns {'down under' if v.trend.major > 0 else 'up above'}", px(v.trend.protected)))
        return rows
    e, s = v.entry, v.stop
    pct = lambda x: f"{(x / e - 1) * 100:+.2f}%"                        # noqa: E731
    rows = [("Order", "LIMIT buy (resting under the price)" if v.limit else "Buy inside the zone"),
            ("Entry", px(e)),
            ("Entry zone", f"{px(v.entry_lo)} – {px(v.entry_hi)}" if _ok(v.entry_lo) and _ok(v.entry_hi) else px(e)),
            ("Stop-loss", f"{px(s)}  ({pct(s)})"),
            ("Target 1 (sell half, stop to entry)", f"{px(v.t1)}  ({pct(v.t1)}, {v.rr(v.t1):.2f}R)"),
            ("Target 2", f"{px(v.t2)}  ({pct(v.t2)}, {v.rr(v.t2):.2f}R)"),
            ("Win rate needed to break even (T1 only, after costs)",
             f"{_breakeven(e, s, v.t1, cost_per_side):.0f}%")]
    if account and account > 0:
        risk_money = account * risk_pct / 100 * (0.5 if v.half else 1.0)
        units = min(risk_money / (e - s), account * max_pos_pct / 100 / e)
        rows += [("Size", f"{units:,.6g} units = {units * e:,.2f} ({units * e / account * 100:.0f}% of the account)"
                          + (" · half size" if v.half else "")),
                 ("Loss if stopped", f"{units * (e - s) + 2 * cost_per_side * units * e:,.2f} "
                                     f"({(units * (e - s) + 2 * cost_per_side * units * e) / account * 100:.2f}% of the account, with fees)")]
    return rows


def _breakeven(e: float, s: float, t1: float, cost: float) -> float:
    gain, loss = t1 / e * (1 - cost) ** 2 - 1, 1 - s / e * (1 - cost) ** 2
    return loss / (gain + loss) * 100 if gain + loss > 0 and gain > 0 else 100.0


def markdown(v: Verdict, account: float = 0.0, risk_pct: float = 1.0, max_pos_pct: float = 25.0,
             cost_per_side: float = 0.001) -> str:
    """The whole answer as text: the same block on the dashboard, in the plan tab and on the Smart money desk."""
    mark = {1: "✓", 0: "·", -1: "✕"}
    out = [f"**One answer: {v.action}**" + (f" · {v.source}" if v.source else "") + f" · daily trend {v.trend.word}",
           "", v.headline, ""]
    rows = figures(v, account, risk_pct, max_pos_pct, cost_per_side)
    if rows:
        out += ["| | |", "|---|---|"] + [f"| {a} | **{b}** |" for a, b in rows] + [""]
    out += [f"- {mark[s]} **{n}**: {txt}" for n, s, txt in v.trend.checks]
    out += [f"- {x}" for x in v.notes]
    return "\n".join(out)


def one_line(v: Verdict) -> str:
    if v.has_levels:
        return (f"{v.action}: entry {px(v.entry)}, stop {px(v.stop)}, T1 {px(v.t1)}, T2 {px(v.t2)} "
                f"({v.source}; daily trend {v.trend.word})")
    return f"{v.action}: daily trend {v.trend.word}" + (f" ({v.trend.why})" if v.trend.why else "")
