"""Trade manager: what to do AFTER the entry.

v4.5 (back-tested on real Binance data 2018-2026, see backtest.py and BACKTEST.md): for crypto the default exit is
now TREND RIDE: no fixed target; the stop moves to break-even after +1.5R and then trails 3 ATR under the highest
close, for at most 60 days. On real data it beat the v4.4 "protect profit" exit below in the training years AND in
the unseen 2024-2026 test years, because crypto's profits come from a few big trends that a target cuts short.
The v4.4 exit ("protect", described next) is kept for PSX and as an option.

v4.4 "protect profit" exit:

Why v4.3 could lose on a +24% pump (the PORTAL case): target 1 was always entry + 1.5 x risk, and the stop could
be up to 3 daily ATRs away. On a volatile coin that put T1 30-45% above the entry, so a 24% spike missed it, and
nothing protected the open profit, so the price fell all the way back to the stop.

The managed exit, used for every Pro signal, in back-tests AND in live advice:

1. **Realistic T1.** Look at how far this setup's past trades REALLY went before failing (their "max gain"). T1 =
   the gain at least 60% of past trades reached, never above 1.5R and never below 0.8R. Under 10 past trades: 1.0R.
2. **Half off at T1.** Sell half there: that half is banked, whatever happens next.
3. **Break-even.** After T1 (or once up 1R), the stop of the rest moves to the entry plus fees: it can't lose.
4. **Profit lock.** Once up 1R, never give back more than half the best gain: stop >= entry + 50% of (high - entry).
5. **Trail.** The stop of the rest also follows the highest price: high - 2.5 ATR.
6. **Pump rule (live).** A single-day jump of 2 ATR or 15%+ on a low-priced/volatile coin: take half now, even
   below T1. Pumps on thin coins usually retrace (that is what happened to PORTAL).

Stops only ever move UP. Back-tests apply them from the NEXT candle (no peeking inside a candle), and a candle
that touches both the stop and T1 counts as the stop (worst case).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PART = 0.5            # share sold at T1
BE_AT_R = 1.0         # break-even once up this many R (or once T1 is hit)
LOCK_AT_R = 1.0       # start locking profit at this gain (R)
LOCK_KEEP = 0.5       # keep at least this share of the best gain
TRAIL_ATR = 2.5       # trail the rest at highest high - this many ATR
T1_HIT_SHARE = 0.60   # realistic T1 = the gain this share of past trades reached
T1_MIN_R, T1_MAX_R, T1_DEFAULT_R = 0.8, 1.5, 1.0
MIN_MFE_CASES = 10
PUMP_ATR, PUMP_PCT = 2.0, 15.0
# v4.5 TREND RIDE exit (default for crypto)
TRAIL_BE_R = 1.5      # stop to break-even after this gain (R)
TRAIL_K = 3.0         # stop = highest close - this many daily ATR
TRAIL_HOLD = 60       # longest a trade may run (days)
EXIT_MODES = ("trend", "protect", "fixed")
# v4.6 switches (the back-tested choice is in BACKTEST.md)
FAIL_EXIT_BARS = 0    # failed-breakout exit: a CLOSE back below the breakout level within this many days of the
                      # entry -> sell at the next open (0 = off)
PARTIAL_R = 0.0       # sell PARTIAL_SHARE at +PARTIAL_R (0 = off); the rest rides the trend
PARTIAL_SHARE = 1 / 3
ENTRY_VALID_BARS = 2  # a buy-stop entry stays valid this many candles, then it's cancelled (back-test + journal)
THROUGH = 0.0005      # a sell limit at T1 fills only if price trades this far THROUGH it (a touch isn't a fill)


def slip_pct(atr: float, price: float) -> float:
    """Slippage per stop-type fill (breakout buy, stop-loss), as a fraction: 3% of the daily ATR in %, between
    0.03% (very liquid) and 0.5% (wild coins). Limit orders (T1) don't slip but need price to trade through."""
    if not (np.isfinite(atr) and price > 0):
        return 0.001
    return float(np.clip(0.03 * atr / price, 0.0003, 0.005))


def realistic_t1_r(mfe_r) -> float:
    """T1 in R from past trades' max gains (R): reached by T1_HIT_SHARE of them, clipped to [0.8R, 1.5R]."""
    m = pd.Series(mfe_r, dtype=float).dropna()
    if len(m) < MIN_MFE_CASES:
        return T1_DEFAULT_R
    return float(np.clip(m.quantile(1 - T1_HIT_SHARE), T1_MIN_R, T1_MAX_R))


def max_gain(h, l, o, j, n, px_in, sl, hold) -> float:
    """Highest price reached (as R) from entry bar j until the stop is hit or `hold` bars pass (target ignored).
    The candle that hits the stop doesn't count (we can't know if its high came first)."""
    risk = px_in - sl
    best = px_in
    for k in range(j, min(n, j + hold)):
        if (k > j and o[k] <= sl) or l[k] <= sl:
            break
        best = max(best, h[k])
    return (best - px_in) / risk if risk > 0 else 0.0


def simulate_trend(o, h, l, c, j, n, px_in, sl, atr, cost, detail: bool = False, slip: float = 0.0,
                   hold: int = TRAIL_HOLD, level: float = np.nan):
    """TREND RIDE exit on daily candles: no target; break-even after +TRAIL_BE_R; trail TRAIL_K ATR under the
    highest close (stop moves at the close, used from the next candle); time exit after `hold` candles.
    v4.6 options: failed-breakout exit (FAIL_EXIT_BARS, needs `level`) and partial profit (PARTIAL_R).
    Returns (R after costs, outcome, exit bar, best gain R[, finished])."""
    risk0 = px_in - sl
    if risk0 <= 0:
        return (0.0, "skip", j, 0.0, True) if detail else (0.0, "skip", j, 0.0)
    stop, hi_c, hi = sl, px_in, px_in
    out_px, out, k = None, None, j
    left, booked, part_px = 1.0, 0.0, (px_in + PARTIAL_R * risk0 if PARTIAL_R > 0 else np.inf)
    fail_next = False
    for k in range(j, min(n, j + hold)):
        if fail_next:                                   # yesterday closed back inside the old range
            out_px, out = o[k] * (1 - slip), "failed"
            break
        if k > j and o[k] <= stop:
            out_px, out = o[k] * (1 - slip), "gap"
            break
        if l[k] <= stop:
            out_px, out = stop * (1 - slip), "stopped"
            break
        if left == 1.0 and h[k] >= part_px * (1 + THROUGH):
            booked += PARTIAL_SHARE * (part_px - px_in - cost * (px_in + part_px))
            left -= PARTIAL_SHARE
        hi, hi_c = max(hi, h[k]), max(hi_c, c[k])
        if FAIL_EXIT_BARS and np.isfinite(level) and k < j + FAIL_EXIT_BARS and c[k] < level:
            fail_next = True
        new = stop
        if (hi_c - px_in) / risk0 >= TRAIL_BE_R:
            new = max(new, px_in * (1 + 2 * cost))
        if np.isfinite(atr) and atr > 0:
            new = max(new, hi_c - TRAIL_K * atr)
        stop = min(new, c[k]) if new > c[k] else new
    if out_px is None:
        out_px = c[k]
    r = (booked + left * (out_px - px_in - cost * (px_in + out_px))) / risk0
    outcome = ("failed" if out == "failed" else "target" if r > 0.05 else
               "stop" if out in ("stopped", "gap") and r < -0.05 else "time")
    mfe = (hi - px_in) / risk0
    if detail:
        return float(r), outcome, k, float(mfe), out is not None or k >= j + hold - 1
    return float(r), outcome, k, float(mfe)


def simulate(o, h, l, c, j, n, px_in, sl, tp1, hold, atr, cost, detail: bool = False, slip: float = 0.0):
    """Managed exit from entry bar j. Returns (R after costs, outcome, exit bar, max gain in R).

    outcome: "stop" (full loss), "target" (half at T1, rest trailed/locked/time), "breakeven-ish" exits are
    reported as "target" when T1 was banked; "lock" (profit lock hit before T1), "time".
    detail=True adds a 5th value: True if the trade is finished (stopped, or the hold period ran out), False if
    the candles simply ended while it was still open."""
    risk0 = px_in - sl
    if risk0 <= 0:
        return (0.0, "skip", j, 0.0, True) if detail else (0.0, "skip", j, 0.0)
    stop = sl
    left, booked = 1.0, 0.0          # share still open; R banked so far (before costs)
    took = False
    hi = px_in
    k = j
    out = None
    for k in range(j, min(n, j + hold)):
        # 1) stop first (gap below the stop exits at the open; worst case if stop and T1 share a candle)
        if k > j and o[k] <= stop:
            booked += left * (o[k] * (1 - slip) - px_in) / risk0
            left, out = 0.0, "gap"
            break
        if l[k] <= stop:
            booked += left * (stop * (1 - slip) - px_in) / risk0
            left, out = 0.0, "stopped"
            break
        # 2) half off at T1 (a limit order: price must trade THROUGH it)
        if not took and h[k] >= tp1 * (1 + THROUGH):
            booked += PART * (tp1 - px_in) / risk0
            left -= PART
            took = True
        # 3) raise the stop for the NEXT candle
        hi = max(hi, h[k])
        gain_r = (hi - px_in) / risk0
        new = stop
        if took or gain_r >= BE_AT_R:
            new = max(new, px_in * (1 + 2 * cost))
        if gain_r >= LOCK_AT_R:
            new = max(new, px_in + LOCK_KEEP * (hi - px_in))
        if took and np.isfinite(atr) and atr > 0:
            new = max(new, hi - TRAIL_ATR * atr)
        stop = min(new, c[k]) if new > c[k] else new     # never put the stop above the close it follows
    if left > 0:
        booked += left * (c[k] - px_in) / risk0
        out = out or "time"
    cost_r = cost * (2 * px_in) / risk0
    r = booked - cost_r
    mfe = (hi - px_in) / risk0
    if took:
        outcome = "target"
    elif out in ("stopped", "gap"):
        outcome = "lock" if stop > px_in * (1 + cost) and r > 0 else "stop"
    else:
        outcome = "time"
    if detail:
        finished = out in ("stopped", "gap") or k >= j + hold - 1
        return float(r), outcome, k, float(mfe), finished
    return float(r), outcome, k, float(mfe)


# ---------------------------------------------------------------------------------------------------------
# Live advice for an open trade
# ---------------------------------------------------------------------------------------------------------
def advise(entry: float, stop: float, t1: float, bars: pd.DataFrame, atr: float = np.nan,
           half_taken: bool = False, cost: float = 0.0015, pump_window: int = 1, mode: str = "protect") -> dict:
    """What to do NOW with an open long trade, from the candles since the entry (any timeframe, oldest first).

    pump_window: candles that make up "one day" (1 for daily candles, 24 for 1-hour candles): a run-up of
    PUMP_PCT % or PUMP_ATR daily ATRs within that window triggers the pump rule.
    Returns state, price, gain_pct, gain_r, best_pct, best_r, new_stop, actions (list of plain sentences),
    urgency ("act", "update", "hold")."""
    out = dict(state="HOLD", price=np.nan, gain_pct=np.nan, gain_r=np.nan, best_pct=np.nan, best_r=np.nan,
               new_stop=stop, actions=[], urgency="hold")
    if bars is None or len(bars) == 0 or not (entry > stop > 0):
        out["actions"] = ["No price data since the entry yet."]
        return out
    risk = entry - stop
    price = float(bars.close.iloc[-1])
    hi = max(float(bars.high.max()), entry)
    lo = float(bars.low.min())
    gain_r, best_r = (price - entry) / risk, (hi - entry) / risk
    out.update(price=price, gain_pct=(price / entry - 1) * 100, gain_r=gain_r, best_pct=(hi / entry - 1) * 100,
               best_r=best_r)
    acts = []
    if lo <= stop and price <= stop:
        out.update(state="STOPPED", urgency="act")
        out["actions"] = [f"Price is at/below the stop {stop:.6g}: the plan says exit."]
        return out
    if mode == "trend":
        return _advise_trend(out, entry, stop, bars, atr, cost, price, gain_r)
    new = stop
    if not half_taken and hi >= t1:
        acts.append(f"T1 {t1:.6g} was reached: sell HALF now if you haven't (book the profit).")
        half_taken = True
        out["urgency"] = "act"
    # pump rule: last candle (or the run since entry) jumped hard
    if not half_taken:
        w = max(1, int(pump_window))
        recent = bars.tail(w)
        before = bars.iloc[-w - 1] if len(bars) > w else None
        base = min(float(before.close) if before is not None else entry, float(recent.low.min()), entry)
        jump_pct = (float(recent.high.max()) / base - 1) * 100 if base > 0 else 0.0
        atr_pct = atr / base * 100 if np.isfinite(atr) and base > 0 else np.nan
        if hi > entry and (jump_pct >= PUMP_PCT or (np.isfinite(atr_pct) and jump_pct >= PUMP_ATR * atr_pct)):
            acts.append(f"PUMP: +{jump_pct:.0f}% in a day. Sell half now, even below T1. Spikes on volatile "
                        "coins usually fall back.")
            out["urgency"] = "act"
            half_taken = True
    if half_taken or best_r >= BE_AT_R:
        be = entry * (1 + 2 * cost)
        if be > new:
            new = be
            acts.append(f"Move the stop to break-even {be:.6g} (entry + fees): this trade can no longer lose.")
    if best_r >= LOCK_AT_R:
        lock = entry + LOCK_KEEP * (hi - entry)
        if lock > new:
            new = lock
            acts.append(f"Profit lock: raise the stop to {lock:.6g} (keeps half of the best gain "
                        f"+{out['best_pct']:.1f}%).")
    if half_taken and np.isfinite(atr) and atr > 0 and hi - TRAIL_ATR * atr > new:
        new = hi - TRAIL_ATR * atr
        acts.append(f"Trail the rest: stop {new:.6g} (highest {hi:.6g} − {TRAIL_ATR} ATR).")
    if new >= price:
        acts.append(f"Price {price:.6g} is already below the protect level {new:.6g}: sell the rest now.")
        out["urgency"] = "act"
        new = price
    out["new_stop"] = max(stop, new)
    if out["new_stop"] > stop and out["urgency"] == "hold":
        out["urgency"] = "update"
    if best_r >= 1 and gain_r < best_r * 0.5 and out["urgency"] != "act":
        acts.append(f"It already gave back over half the gain (best +{out['best_pct']:.1f}%, now "
                    f"{out['gain_pct']:+.1f}%): exit if the raised stop isn't in.")
        out["urgency"] = "act"
    out["state"] = {"act": "ACT NOW", "update": "RAISE STOP", "hold": "HOLD"}[out["urgency"]]
    out["actions"] = acts or [f"Hold. Stop {stop:.6g}, T1 {t1:.6g}. Up {out['gain_pct']:+.1f}% "
                              f"(best {out['best_pct']:+.1f}%)."]
    return out


def daily_atr(daily: pd.DataFrame, n: int = 14) -> float:
    """Average true range of the last `n` daily candles."""
    if daily is None or len(daily) < 2:
        return np.nan
    h, l, c = (daily[k].astype(float) for k in ("high", "low", "close"))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def open_positions(book: dict, journal_df: pd.DataFrame, market: str, default_exit: str = "protect") -> list[dict]:
    """Open trades to manage: the portfolio's open trades plus filled journal signals, for one market.
    Each has `exit`: the journal signal's own exit, or `default_exit` for your Portfolio-tab trades."""
    out = []
    for t in (book or {}).get("trades", []):
        if t.get("status") == "open" and t.get("market") == market:
            out.append(dict(id=f"pf:{t['id']}", source="My trade", symbol=t["symbol"], entry=float(t["entry"]),
                            stop=float(t["stop"]), t1=float(t.get("target") or np.nan), opened=t.get("opened"),
                            half=False, exit=default_exit))
    if journal_df is not None and len(journal_df) and "status" in journal_df:
        j = journal_df[(journal_df.status == "FILLED") & (journal_df.market == market)]
        for r in j.to_dict("records"):
            out.append(dict(id=f"sig:{r['id']}", source=f"Signal {r.get('verdict', '')}", symbol=r["symbol"],
                            entry=float(r.get("fill_px") or r["entry"]), stop=float(r["stop"]), t1=float(r["t1"]),
                            opened=r.get("filled_on") or r["date"], half=bool(r.get("half_banked")),
                            exit=r.get("exit") if isinstance(r.get("exit"), str) else "protect"))
    for p in out:
        if not np.isfinite(p["t1"]) or p["t1"] <= p["entry"]:
            p["t1"] = p["entry"] + T1_DEFAULT_R * (p["entry"] - p["stop"])
    return out


def _advise_trend(out: dict, entry, stop, bars, atr, cost, price, gain_r) -> dict:
    """TREND RIDE advice: only the stop moves (break-even after +1.5R, then 3 ATR under the highest close)."""
    risk = entry - stop
    hi_c = max(float(bars.close.max()), entry)
    acts = []
    new = stop
    if (hi_c - entry) / risk >= TRAIL_BE_R:
        be = entry * (1 + 2 * cost)
        if be > new:
            new = be
            acts.append(f"Up {TRAIL_BE_R}R on a close: move the stop to break-even {be:.6g}.")
    if np.isfinite(atr) and atr > 0 and hi_c - TRAIL_K * atr > new:
        new = hi_c - TRAIL_K * atr
        acts.append(f"Trail: stop {new:.6g} ({TRAIL_K} ATR under the highest close {hi_c:.6g}).")
    if new >= price:
        acts.append(f"Price {price:.6g} is under the trailing stop {new:.6g}: the trend rule says sell now.")
        out.update(urgency="act", new_stop=max(stop, price))
    else:
        out.update(new_stop=max(stop, new), urgency="update" if new > stop else "hold")
    if out["best_pct"] >= PUMP_PCT and out["urgency"] != "act":
        acts.append(f"Big run (+{out['best_pct']:.0f}% best). The tested rule is to let it run with the trailing "
                    "stop; on thin low-priced coins you may take some profit, the back-test didn't cover them.")
    out["state"] = {"act": "ACT NOW", "update": "RAISE STOP", "hold": "HOLD"}[out["urgency"]]
    out["actions"] = acts or [f"Hold, no target: let it run. Stop {stop:.6g}. Now {out['gain_pct']:+.1f}% "
                              f"(best {out['best_pct']:+.1f}%)."]
    return out
