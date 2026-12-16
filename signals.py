"""Ready-made signals: one ranked list with entry, take-profit, stop-loss and when to act.

Three things live here, all plain pandas/numpy (no network, tested offline):

1. ta_rating(d): an automatic technical-analysis recommendation for one symbol, in the style of
   the well-known "technical rating" gauges: 12 moving averages and 8 oscillators each vote
   Buy / Neutral / Sell, and the votes are folded into Strong buy / Buy / Neutral / Sell / Strong sell.
   It is a SECOND OPINION next to Mizan's own 12-rule score, used to rank signals. Mizan is
   long-only, so "Sell" here means "don't buy / consider exiting", never "short it".

2. build(rows, ...): turns a briefing scan into signal cards. Nothing new is invented here: a card
   is only made from a plan that already passed Mizan's checks:
       SWING      a stock rated Ready to buy (days to weeks; TP1, TP2, stop)
       DAY TRADE  a validated quick trade for the next session (TP, stop, out the same day)
       MOMENTUM   a momentum-tier quick trade (high risk, half size)
       SCALP      a small-profit same-day trade (small target, tight stop; PSX)
   Each card gets a strength of 0-100 so the best can be listed first. Strength is a RANKING
   built from the checks passed, the edge margin, the technical rating and the market trend.
   It is not the chance of winning; the tested hit rate is shown next to it for that.

   Break-even and edge margin. A close target with a far stop wins often and still loses money:
   risking 6 to make 2 needs 75% wins just to break even. So every card shows the win rate it
   NEEDS (from its own TP and SL, after costs) next to the win rate
   it was TESTED at. The gap is the edge margin; a negative margin is flagged on the card.

   budget(cards, ...) then picks which signals to actually take today: strongest first, until the
   day's risk budget (default 2% of the account) or the trade limit (default 3) is used up.

   Two tiers. "Passed every check" is the strict list described above. "Best available" (near_miss=True)
   adds plans that missed a few SOFT checks but none of the HARD ones (a positive tested result after
   costs, a tested hit rate at or above break-even, liquidity, a reachable target). They are listed
   after the strict ones, at HALF SIZE, each with the checks it missed. Without this tier the answer on
   most days is "wait"; with it there is usually something to act on, at a size that matches the weaker
   evidence. A plan with a negative tested result is never shown in either tier.

   watchlist(rows, ...) lists the stocks closest to a signal with the price that would trigger them, so
   a day without signals still says what to watch.

3. timing(market): the session clock in Pakistan time, what each part of the day is good for,
   and what to do right now.

Edit the session hours in PSX_HOURS if the exchange changes them (Ramadan, half days).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import board

PKT = timezone(timedelta(hours=5))

# ----------------------------------------------------------------------------
# 1. Technical-analysis rating
# ----------------------------------------------------------------------------
MA_LENGTHS = (10, 20, 30, 50, 100, 200)
TA_STRONG, TA_WEAK = 0.5, 0.1
TA_LABELS = ("Strong buy", "Buy", "Neutral", "Sell", "Strong sell")


def _nan(x) -> bool:
    try:
        return x is None or (isinstance(x, (float, np.floating)) and math.isnan(x)) or x is pd.NA
    except Exception:
        return True


def ta_label(score: float) -> str:
    if _nan(score):
        return ""
    if score > TA_STRONG:
        return "Strong buy"
    if score > TA_WEAK:
        return "Buy"
    if score < -TA_STRONG:
        return "Strong sell"
    if score < -TA_WEAK:
        return "Sell"
    return "Neutral"


def ta_tone(label: str) -> str:
    return "buy" if "buy" in label.lower() else "sell" if "sell" in label.lower() else "wait"


def ta_votes(d: pd.DataFrame) -> list[tuple[str, str, float, int]]:
    """(group, indicator, value, vote) for the latest bar. vote: +1 buy, 0 neutral, -1 sell.

    `d` is the frame from engine.analyse() (it already holds rsi, macd, adx, +DI and -DI)."""
    if d is None or len(d) < 30:
        return []
    t = d.tail(320)
    c, h, l = (t[k].astype(float) for k in ("close", "high", "low"))
    last = float(c.iloc[-1])
    out: list[tuple[str, str, float, int]] = []

    # --- moving averages: price above = buy, below = sell
    for n in MA_LENGTHS:
        if len(c) < n:
            continue
        for kind, ma in (("SMA", c.rolling(n).mean().iloc[-1]),
                         ("EMA", c.ewm(span=n, adjust=False, min_periods=n).mean().iloc[-1])):
            if _nan(ma):
                continue
            out.append(("ma", f"{kind} {n}", float(ma), 1 if last > ma else -1 if last < ma else 0))

    def two(s: pd.Series) -> tuple[float, float]:
        return (float(s.iloc[-1]) if len(s) else np.nan, float(s.iloc[-2]) if len(s) > 1 else np.nan)

    def add(name, val, buy, sell):
        if not _nan(val):
            out.append(("osc", name, float(val), 1 if buy else -1 if sell else 0))

    # --- oscillators
    if "rsi" in t:
        r, rp = two(t["rsi"].astype(float))
        add("RSI (14)", r, r < 30 and r > rp, r > 70 and r < rp)
    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    rng = (hh - ll).replace(0, np.nan)
    k = (100 * (c - ll) / rng).rolling(3).mean()
    dd = k.rolling(3).mean()
    kv, dv = float(k.iloc[-1]), float(dd.iloc[-1])
    add("Stochastic %K (14, 3, 3)", kv, kv < 20 and dv < 20 and kv > dv, kv > 80 and dv > 80 and kv < dv)
    tp = (h + l + c) / 3
    sma = tp.rolling(20).mean()
    mad = (tp - sma).abs().rolling(20).mean().replace(0, np.nan)
    cci, ccip = two((tp - sma) / (0.015 * mad))
    add("CCI (20)", cci, cci < -100 and cci > ccip, cci > 100 and cci < ccip)
    if all(x in t for x in ("adx", "pdi", "mdi")):
        a, p, m = (float(t[x].iloc[-1]) for x in ("adx", "pdi", "mdi"))
        add("ADX (14) with +DI / -DI", a, a > 20 and p > m, a > 20 and m > p)
    med = (h + l) / 2
    ao, aop = two(med.rolling(5).mean() - med.rolling(34).mean())
    add("Awesome oscillator", ao, ao > 0 and ao > aop, ao < 0 and ao < aop)
    mo, mop = two(c - c.shift(10))
    add("Momentum (10)", mo, mo > mop, mo < mop)
    if all(x in t for x in ("macd", "macd_signal")):
        mc, ms = float(t["macd"].iloc[-1]), float(t["macd_signal"].iloc[-1])
        add("MACD (12, 26, 9)", mc if not _nan(ms) else np.nan, mc > ms, mc < ms)
    wr, wrp = two(-100 * (hh - c) / rng)
    add("Williams %R (14)", wr, wr < -80 and wr > wrp, wr > -20 and wr < wrp)
    return out


def ta_rating(d: pd.DataFrame) -> dict:
    """Flat fields for a scan row: ta_score (-1..+1), ta_label, and the buy / sell / neutral counts."""
    v = ta_votes(d)
    out = dict(ta_score=np.nan, ta_label="", ta_ma_score=np.nan, ta_osc_score=np.nan,
               ta_buy=0, ta_sell=0, ta_neutral=0, ta_ma="", ta_osc="")
    if not v:
        return out
    part = {}
    for g in ("ma", "osc"):
        votes = [x[3] for x in v if x[0] == g]
        if votes:
            part[g] = (sum(votes) / len(votes), sum(1 for x in votes if x > 0), sum(1 for x in votes if x < 0),
                       len(votes))
    if not part:
        return out
    score = float(np.mean([p[0] for p in part.values()]))
    allv = [x[3] for x in v]
    out.update(ta_score=score, ta_label=ta_label(score),
               ta_buy=sum(1 for x in allv if x > 0), ta_sell=sum(1 for x in allv if x < 0),
               ta_neutral=sum(1 for x in allv if x == 0))
    if "ma" in part:
        out.update(ta_ma_score=float(part["ma"][0]),
                   ta_ma=f"{ta_label(part['ma'][0])} ({part['ma'][1]} buy / {part['ma'][2]} sell of {part['ma'][3]})")
    if "osc" in part:
        out.update(ta_osc_score=float(part["osc"][0]),
                   ta_osc=f"{ta_label(part['osc'][0])} ({part['osc'][1]} buy / {part['osc'][2]} sell of {part['osc'][3]})")
    return out


# ----------------------------------------------------------------------------
# 2. Signal cards
# ----------------------------------------------------------------------------
KINDS = ("Swing", "Day trade", "Momentum (high risk)", "Scalp (same day)")
W_CHECKS, W_HIT, W_TA, W_MARKET = 0.35, 0.30, 0.25, 0.10       # strength weights (sum to 1)
MARGIN_FLOOR, MARGIN_SPAN = -10.0, 30.0                        # edge margin -10 points -> 0, +20 or more -> 1
MAX_RISK_PCT, MAX_TRADES = 2.0, 3                              # the day's risk budget (% of the account) and trade limit
STRONG, GOOD = 75.0, 60.0
TIER_FULL, TIER_NEAR = "Passed every check", "Best available (half size)"
NEAR_SIZE = board.NEAR_SIZE                                     # best-available trades use this share of the size
NEAR_MAX_FAILS = 3                                             # day trades: most validation checks a near miss may fail
# day-trade validation checks that are never relaxed (matched on the start of the check's name)
DAY_HARD = ("Has an edge", "TP inside", "TP size", "Still works on recent cases", "Liquid enough")
OPEN_HOW = ("limit buy at the open, up to {hi} (plan {lo}); if you are filled above the plan price, move TP and SL "
            "up by the same amount")
COLS = ["symbol", "kind", "action", "strength", "rating", "ta_label", "entry_lo", "entry_hi", "entry_how", "tp1",
        "tp2", "sl", "tp1_pct", "sl_pct", "rr", "p", "n", "breakeven", "margin", "qty", "profit", "loss", "when",
        "hold", "note",
        "shariah", "close", "tier", "missed"]


def breakeven(entry: float, tp: float, sl: float, cost: float = 0.0) -> float:
    """The win rate (%) a trade needs to break even when every trade ends at TP or SL, after costs."""
    gain = tp * (1 - cost) - entry * (1 + cost)
    lose = entry * (1 + cost) - sl * (1 - cost)
    if not (lose > 0) or not np.isfinite(gain):
        return np.nan
    return 100.0 if gain <= 0 else lose / (gain + lose) * 100


def strength(checks: float, margin: float, ta: float, market_up) -> float:
    """0-100 ranking score. checks: share of checks passed (0..1); margin: tested target-first %
    minus the break-even win rate (points); ta: technical rating (-1..+1); market_up: True / False / None."""
    ck = 0.5 if _nan(checks) else min(1.0, max(0.0, float(checks)))
    hit = 0.5 if _nan(margin) else min(1.0, max(0.0, (float(margin) - MARGIN_FLOOR) / MARGIN_SPAN))
    t = 0.5 if _nan(ta) else (min(1.0, max(-1.0, float(ta))) + 1) / 2
    m = 0.5 if market_up is None or _nan(market_up) else (1.0 if market_up else 0.0)
    return round(100 * (W_CHECKS * ck + W_HIT * hit + W_TA * t + W_MARKET * m), 1)


def rating_word(s: float) -> str:
    return "Strong" if s >= STRONG else "Good" if s >= GOOD else "Moderate"


def _g(r, name, default=np.nan):
    v = getattr(r, name, default)
    return default if _nan(v) else v


def _f(r, name, default=np.nan) -> float:
    try:
        return float(_g(r, name, default))
    except (TypeError, ValueError):
        return default


def _frac(text) -> float:
    """'9/11' -> 0.818"""
    try:
        a, b = str(text).split("/")
        return float(a) / float(b)
    except Exception:
        return np.nan


def _card(sym, kind, r, e_lo, e_hi, how, tp1, tp2, sl, p, n, qty, cost, checks, market_up, when, hold, note="",
          shift=False, tier=TIER_FULL, missed=""):
    # Fixed levels (a limit in a zone, a buy-stop): work from the worst fill, so the numbers aren't flattering.
    # 'At the open' plans (shift=True) were tested with TP and SL moving with the fill, so they are worked from
    # the plan price, and the instructions say to move both by the same amount.
    e = e_lo if shift else (e_hi if np.isfinite(e_hi) else e_lo)
    risk, reward = e - sl, tp1 - e
    ta = _f(r, "ta_score")
    be = breakeven(e, tp1, sl, cost)
    margin = p - be if np.isfinite(p) and np.isfinite(be) else np.nan
    s = strength(checks, margin, ta, market_up)
    lab = str(_g(r, "ta_label", ""))
    if lab in ("Sell", "Strong sell"):
        note = (note + " " if note else "") + f"Technical rating says {lab.lower()}: smaller size or skip."
    if np.isfinite(margin) and margin < 0:
        note = (note + " " if note else "") + (f"This TP and SL need {be:.0f}% wins to break even; the plan was tested "
                                               f"at {p:.0f}%. Thin or no edge: smallest size, or skip.")
    return dict(symbol=sym, kind=kind, action="BUY", strength=s, rating=rating_word(s), ta_label=lab,
                entry_lo=float(e_lo), entry_hi=float(e_hi), entry_how=how, tp1=float(tp1),
                tp2=float(tp2) if np.isfinite(tp2) else np.nan, sl=float(sl),
                tp1_pct=(tp1 / e - 1) * 100, sl_pct=(sl / e - 1) * 100,
                rr=reward / risk if risk > 0 else np.nan, p=p, n=n, breakeven=be, margin=margin, qty=qty,
                profit=board.pnl(qty, e, tp1, cost) if qty else np.nan,
                loss=board.pnl(qty, e, sl, cost) if qty else np.nan,
                when=when, hold=hold, note=note.strip(), shariah=str(_g(r, "shariah", "")),
                close=_f(r, "close"), tier=tier, missed=missed)


def _half(qty: float, crypto: bool) -> float:
    q = float(qty or 0) * NEAR_SIZE
    return q if crypto else float(math.floor(q))


def _pays(card: dict) -> bool:
    """A best-available card must not have a tested hit rate under its own break-even rate."""
    m = card["margin"]
    return not (np.isfinite(m) and m < 0)


def build(rows: pd.DataFrame, market: str, cost: float, amount: float, market_up=None, model: dict | None = None,
          validated_only: bool = True, include_momentum: bool = True, small_tp_pct: float = 1.5,
          small_amount: float | None = None, allow_small: bool = True, near_miss: bool = True) -> pd.DataFrame:
    """Every signal card from one scan: the ones that passed every check first, then the best
    available ones (near_miss=True), each group strongest first.

    rows: briefing rows (a DataFrame). amount: money per trade. small_amount: money per small-profit
    trade after the market-health cut (None = amount). allow_small=False drops the scalps (circuit
    breaker tripped). near_miss=False gives the strict list only."""
    if rows is None or rows.empty:
        return pd.DataFrame(columns=COLS)
    crypto = market == "crypto"
    T = TIMING_TEXT["crypto" if crypto else "psx"]
    cards: list[dict] = []
    base_cost = cost
    # PSX brokers charge a per-share minimum, which bites on low-priced shares
    cost_at = (lambda price: base_cost) if crypto else (lambda price: board.penny_cost(price, base_cost))

    # --- swing: rated Ready to buy
    if "ready_tone" in rows:
        for r in rows[rows.ready_tone == "buy"].itertuples():
            lo, hi, sl, t1 = _f(r, "zone_lo"), _f(r, "zone_hi"), _f(r, "stop"), _f(r, "target1")
            if not all(np.isfinite(x) for x in (lo, hi, sl, t1)) or not (sl < lo <= hi < t1):
                continue
            passed, total = _f(r, "passed"), _f(r, "total")
            cards.append(_card(r.symbol, KINDS[0], r, lo, hi, f"limit buy between {{lo}} and {{hi}}", t1,
                               _f(r, "target2"), sl, _f(r, "swing_p"), _f(r, "swing_n", 0), _f(r, "units", 0),
                               cost_at(hi),
                               passed / total if total and total > 0 else np.nan, market_up, T["swing"],
                               "days to weeks: sell half at TP1, move the stop to your buy price, trail the rest"))
        # best available: "Tradable, with cautions" (a Buy signal, no failed check, two or more cautions)
        for r in (rows[rows.ready_tone == "wait"].itertuples() if near_miss else []):
            lo, hi, sl, t1 = _f(r, "zone_lo"), _f(r, "zone_hi"), _f(r, "stop"), _f(r, "target1")
            if not all(np.isfinite(x) for x in (lo, hi, sl, t1)) or not (sl < lo <= hi < t1):
                continue
            passed, total = _f(r, "passed"), _f(r, "total")
            cautions = int(total - passed) if np.isfinite(passed) and np.isfinite(total) else 0
            # Stop and targets were worked out (and tested) from the last close. A weaker setup doesn't get the
            # extra room above it: the entry zone is cut off at the last close.
            cl = _f(r, "close")
            if np.isfinite(cl) and lo <= cl < hi:
                hi = cl
            c = _card(r.symbol, KINDS[0], r, lo, hi, f"limit buy between {{lo}} and {{hi}}, not higher", t1,
                      _f(r, "target2"), sl, _f(r, "swing_p"), _f(r, "swing_n", 0), _half(_f(r, "units", 0), crypto),
                      cost_at(hi), passed / total if total and total > 0 else np.nan, market_up, T["swing"],
                      "days to weeks: sell half at TP1, move the stop to your buy price, trail the rest",
                      "A Buy signal with no failed check, but with cautions: half size.", tier=TIER_NEAR,
                      missed=f"{cautions} caution{'s' if cautions != 1 else ''} (see Trade check)")
            if _pays(c):
                cards.append(c)

    # --- day trades and momentum: quick trades for the next session
    if board.has_quick(rows):
        q = board.quick_board(rows, amount, cost, crypto)
        q = board.validate(q[q.edge], market, market_up) if len(q) else q
        for r in (q.itertuples() if len(q) else []):
            valid, mom = bool(r.valid), r.tier == "Momentum (high risk)"
            near, missed = False, ""
            if not valid and not (mom and include_momentum) and validated_only:
                # best available: an edge that failed up to NEAR_MAX_FAILS checks, none of them a hard one
                bad = [n_ for n_, ok in board.validation_checks(r, market, market_up) if ok is False]
                if not near_miss or not bad or len(bad) > NEAR_MAX_FAILS or any(b.startswith(DAY_HARD) for b in bad):
                    continue
                near, missed = True, "; ".join(bad)
            kind = KINDS[1] if valid or near or not mom else KINDS[2]
            e, tp, sl = _f(r, "qt_entry"), _f(r, "qt_target"), _f(r, "qt_stop")
            if not all(np.isfinite(x) for x in (e, tp, sl)) or not (sl < e < tp):
                continue
            stop_mode = r.qt_mode == "stop"
            hi = e if stop_mode else e * (1 + board.BUY_ZONE_PCT / 100)
            how = "buy only if it trades above {lo} (buy-stop)" if stop_mode else OPEN_HOW
            qty = float(r.qty) * (0.5 if kind == KINDS[2] or near else 1.0)
            qty = qty if crypto else math.floor(qty)
            c = _card(r.symbol, kind, r, e, hi, how, tp, np.nan, sl, _f(r, "qt_p"), _f(r, "qt_n", 0), qty,
                      cost_at(hi), _frac(_g(r, "checks_passed", "")), market_up,
                      T["day_stop" if stop_mode else "day_open"], T["day_hold"],
                      "" if valid else ("Has a tested edge but missed: " + missed + ". Half size." if near else
                                        "Momentum: target hit less often, half size."
                                        if mom else "Has an edge but failed: " + str(r.val_why)),
                      shift=not stop_mode, tier=TIER_NEAR if near else TIER_FULL, missed=missed)
            if not near or _pays(c):
                cards.append(c)

    # --- scalps: small-profit same-day trades (PSX, Shariah)
    if allow_small and not crypto and "pn_tp" in rows:
        amt = amount if small_amount is None else small_amount
        sp = board.safe_penny(rows, amt, None, target_pct=small_tp_pct or None, model=model) if amt > 0 \
            else pd.DataFrame()
        pick = sp[sp.safe | (sp.near if near_miss and "near" in sp else False)] if len(sp) else sp
        for r in (pick.itertuples() if len(pick) else []):
            e, tp, sl = _f(r, "pn_entry"), _f(r, "pn_tp"), _f(r, "pn_stop")
            if not (sl < e < tp):
                continue
            near = not bool(r.safe)
            stop_mode = r.pn_mode == "stop"
            how = "buy only if it trades above {lo} (buy-stop)" if stop_mode else OPEN_HOW
            k_ = NEAR_SIZE if near else 1.0
            qty = math.floor(_f(r, "qty", 0) * k_)
            c = _card(r.symbol, KINDS[3], r, e, e if stop_mode else _f(r, "buy_max", e), how, tp, np.nan, sl,
                      _f(r, "pn_p"), _f(r, "pn_n", 0), qty, _f(r, "cost", cost_at(e)), _frac(_g(r, "safe_checks", "")),
                      market_up, T["day_stop" if stop_mode else "day_open"], T["day_hold"],
                      ("Has a tested edge but missed: " + str(r.safe_why) + ". Half size.") if near else
                      (f"Grade {r.grade}." if _g(r, "grade", "") else ""), shift=not stop_mode,
                      tier=TIER_NEAR if near else TIER_FULL, missed=str(r.safe_why) if near else "")
            per = (lambda v: v / _f(r, "qty", 0) * qty) if _f(r, "qty", 0) > 0 else (lambda v: np.nan)
            c["profit"], c["loss"] = per(_f(r, "profit")), per(_f(r, "loss"))   # the plan's own money figures
            if not near or _pays(c):
                cards.append(c)

    df = pd.DataFrame(cards, columns=COLS)
    if df.empty:
        return df
    df["_t"] = (df.tier != TIER_FULL).astype(int)                 # passed-every-check first, then best available
    return df.sort_values(["_t", "strength", "p"], ascending=[True, False, False], na_position="last") \
        .drop(columns="_t").reset_index(drop=True)


def best_per_symbol(cards: pd.DataFrame) -> pd.DataFrame:
    """The strongest card of each symbol; `also` lists its other plan types."""
    if cards.empty:
        return cards.assign(also="")
    also = cards.groupby("symbol").kind.agg(list)
    top = cards.drop_duplicates("symbol").copy()
    top["also"] = [", ".join(k.lower() for k in also[s][1:]) for s in top.symbol]
    return top.reset_index(drop=True)


def budget(cards: pd.DataFrame, account: float, max_risk_pct: float = MAX_RISK_PCT,
           max_trades: int = MAX_TRADES) -> pd.DataFrame:
    """Which signals to take today: one per symbol, strongest first, until the day's risk budget
    (max_risk_pct of the account lost if every stop is hit) or the trade limit is used up.

    Adds `take` (bool), `risk` (money lost at SL), `risk_cum` and `skip_why`."""
    top = best_per_symbol(cards)
    if top.empty:
        return top.assign(take=False, risk=np.nan, risk_cum=np.nan, skip_why="")
    limit = account * max_risk_pct / 100 if account and account > 0 else float("inf")
    used, n, take, why, cum = 0.0, 0, [], [], []
    for r in top.itertuples():
        risk = abs(r.loss) if np.isfinite(r.loss) else np.nan
        if not (r.qty and r.qty > 0) or not np.isfinite(risk):
            ok, w = False, "amount too small for one share"
        elif n >= max_trades:
            ok, w = False, f"already {max_trades} trades today"
        elif used + risk > limit + 1e-9:
            ok, w = False, f"would pass the {max_risk_pct:g}% daily risk limit"
        else:
            ok, w = True, ""
            used, n = used + risk, n + 1
        take.append(ok); why.append(w); cum.append(used)
    top = top.assign(take=take, risk=top.loss.abs(), risk_cum=cum, skip_why=why)
    return top


def budget_line(top: pd.DataFrame, unit: str, account: float, max_risk_pct: float = MAX_RISK_PCT,
                max_trades: int = MAX_TRADES) -> str:
    """One sentence: what to take today and how much is at risk."""
    if top.empty or "take" not in top:
        return ""
    t = top[top["take"]]
    if t.empty:
        return (f"RISK BUDGET: none of today's signals fits (limit {max_risk_pct:g}% of the account, "
                f"{max_trades} trades). Lower the amount per trade or skip the day.")
    risk = float(t.risk.sum())
    share = f" = {risk / account * 100:.1f}% of your {unit} {account:,.0f} account" if account and account > 0 else ""
    rest = len(top) - len(t)
    return (f"RISK BUDGET: take {', '.join(t.symbol)}. If every stop is hit you lose {unit} {risk:,.0f}{share} "
            f"(limit {max_risk_pct:g}%, {max_trades} trades a day)."
            + (f" Skip the other {rest} today." if rest else ""))


def text(cards: pd.DataFrame, unit: str, px, k: int = 5, account: float = 0.0,
         max_risk_pct: float = MAX_RISK_PCT, max_trades: int = MAX_TRADES) -> list[str]:
    """Message lines for the top `k` signals (one per symbol), with the day's risk budget."""
    top = budget(cards, account, max_risk_pct, max_trades)
    if top.empty:
        return ["TODAY'S SIGNALS: none passed the checks, and no plan had a tested edge worth half a position. "
                "No trade is the right trade today."]
    tiers = top.tier if "tier" in top else pd.Series(TIER_FULL, index=top.index)
    n_full = int((tiers == TIER_FULL).sum())
    if n_full:
        out = [f"TODAY'S SIGNALS (top {min(k, len(top))} of {len(top)}, strongest first)"]
    else:
        out = [f"TODAY'S SIGNALS: none passed every check. BEST AVAILABLE TODAY (top {min(k, len(top))} of {len(top)}): "
               "each has a positive tested result after costs but missed a check, so HALF SIZE."]
    for i, r in enumerate(top.head(k).itertuples(), 1):
        tag = " [NON-SHARIAH]" if r.shariah == "Non-Shariah" else ""
        ta = f" | TA: {r.ta_label}" if r.ta_label else ""
        mark = "TAKE" if r.take else f"SKIP TODAY ({r.skip_why})"
        if getattr(r, "tier", TIER_FULL) == TIER_NEAR:
            mark += " | BEST AVAILABLE, HALF SIZE"
        out.append(f"{i}) {r.symbol}{tag}: BUY, {r.kind.lower()} | strength {r.strength:.0f}/100 ({r.rating}){ta} "
                   f"| {mark}")
        out.append("   Entry: " + r.entry_how.format(lo=px(r.entry_lo), hi=px(r.entry_hi)))
        tp2 = f", TP2 {px(r.tp2)}" if np.isfinite(r.tp2) else ""
        rr = f" | reward:risk {r.rr:.1f}" if np.isfinite(r.rr) else ""
        out.append(f"   TP {px(r.tp1)} ({r.tp1_pct:+.1f}%){tp2} | SL {px(r.sl)} ({r.sl_pct:+.1f}%){rr}")
        tested = f"target first {r.p:.0f}% of {int(r.n)} past cases" if np.isfinite(r.p) and r.n else ""
        if tested and np.isfinite(r.breakeven):
            tested += f" (needs {r.breakeven:.0f}% to break even)"
        money = (f"{r.qty:,.6g} {'shares' if unit == 'PKR' else 'coins'}: +{unit} {r.profit:,.0f} at TP / "
                 f"-{unit} {abs(r.loss):,.0f} at SL"
                 if r.qty and np.isfinite(r.profit) and np.isfinite(r.loss) else "")
        if tested or money:
            out.append("   " + " | ".join(x for x in (("Tested: " + tested) if tested else "", money) if x))
        out.append(f"   When: {r.when} Hold: {r.hold}.")
        extra = " ".join(x for x in (r.note, f"Also has a {r.also} plan." if r.also else "") if x)
        if extra:
            out.append("   " + extra)
    out.append(budget_line(top, unit, account, max_risk_pct, max_trades))
    out.append("  Strength ranks the signals (checks passed, edge margin, technical rating, market trend). "
               "It is not the chance of winning. Always place the SL.")
    if n_full < len(top.head(k)):
        out.append("  BEST AVAILABLE = a tested edge that missed one to three quality checks (named on the card). "
                   "They lose more often than the signals that pass everything: half size, and never skip the SL.")
    return out


def watchlist(rows: pd.DataFrame, px, k: int = 5, skip=()) -> list[str]:
    """CLOSEST TO A SIGNAL: stocks in an uptrend that are not a signal yet, with the price to watch.

    Not a buy list. It says what would have to happen for each one to become a candidate, so a day
    without signals still has a to-do: set an alert at the trigger price."""
    if rows is None or rows.empty or "score" not in rows:
        return []
    df = rows[~rows.symbol.isin(set(skip))].copy()
    df["score"] = pd.to_numeric(df.score, errors="coerce")
    if "tone" in df:
        df = df[df.tone != "sell"]
    if "ctx_above200" in df:
        df = df[df.ctx_above200.map(lambda x: x is not False and not (isinstance(x, (bool, np.bool_)) and not x))]
    if "avg_value" in df:
        v = pd.to_numeric(df.avg_value, errors="coerce")
        df = df[v.isna() | (v >= board.SAFE_MIN_VALUE)]
    df = df[df.score.notna() & (df.score > 0)].sort_values("score", ascending=False).head(k)
    out = []
    for r in df.itertuples():
        trig = _f(r, "buy_above")
        pat_up = _f(r, "pat_trigger_up")
        why = str(_g(r, "ready", "")) or str(_g(r, "label", ""))
        line = f"- {r.symbol} {px(_f(r, 'close'))} (score {r.score:+.1f}; {why.lower()})"
        if np.isfinite(trig):
            line += f": watch for a trade above {px(trig)} (today's high)"
        if np.isfinite(pat_up) and str(_g(r, "pat_status", "")) == "forming":
            line += f"; pattern breaks up above {px(pat_up)}"
        out.append(line)
    if not out:
        return []
    return (["CLOSEST TO A SIGNAL (watch list, not buys: set a price alert and re-check when it triggers)"] + out)


# ----------------------------------------------------------------------------
# 3. Market timing (Pakistan time)
# ----------------------------------------------------------------------------
# (start, end) of the regular session in minutes after midnight, Pakistan time, per weekday (Mon=0).
# CHECK THESE with your broker: PSX changes them now and then (Fridays, Ramadan, half days).
PSX_PREOPEN_MIN = 15
PSX_HOURS = {0: (9 * 60 + 30, 15 * 60 + 30), 1: (9 * 60 + 30, 15 * 60 + 30), 2: (9 * 60 + 30, 15 * 60 + 30),
             3: (9 * 60 + 30, 15 * 60 + 30), 4: (9 * 60 + 30, 15 * 60 + 30)}
LAST_ENTRY_BEFORE_CLOSE = 60       # no new day trades in the last hour
EXIT_BEFORE_CLOSE = 10             # day trades and scalps are sold this many minutes before the close

TIMING_TEXT = {
    "psx": dict(
        swing="place the limit order before 09:30 and leave it for the day; cancel it if price closes below the SL.",
        day_open="order in before 09:30, fills 09:30-09:45; if it opens above your limit, skip it.",
        day_stop="any time 09:45-14:30, only once it trades above the entry.",
        day_hold="same day only: sell at TP or SL, or at 15:20 if neither"),
    "crypto": dict(
        swing="any time price is inside the entry zone (the daily candle closes at 05:00 Pakistan time).",
        day_open="only while price is at or under the limit; if it has already run past it, skip it.",
        day_stop="only once it trades above the entry; best 12:00-22:00 Pakistan time, when volume is highest.",
        day_hold="up to 24 hours: sell at TP or SL, or at the next 05:00 candle close if neither"),
}


def _hm(mins: int) -> str:
    return f"{mins // 60:02d}:{mins % 60:02d}"


def psx_windows(weekday: int = 0) -> list[tuple[str, str, str, str]]:
    """(from, to, name, what to do) for one PSX trading day. PSX_SHORT has the one-line versions."""
    o, c = PSX_HOURS.get(weekday, PSX_HOURS[0])
    return [
        (_hm(o - 60), _hm(o - PSX_PREOPEN_MIN), "Before the market",
         "Read the signals. Decide which ones you take and how much. Skip anything you can't watch."),
        (_hm(o - PSX_PREOPEN_MIN), _hm(o), "Pre-open",
         "Place the limit buy orders from the signal list. Limit orders only, never 'at market'."),
        (_hm(o), _hm(o + 15), "Opening 15 minutes",
         "'At the open' plans fill here. Prices jump around: don't chase above your limit. The moment "
         "you're filled, place the TP sell order and note the SL."),
        (_hm(o + 15), _hm(o + 120), "Morning session (best for entries)",
         "Usually the busiest part of the day. Buy-stop plans and scalps trigger here. Good fills, tight spreads."),
        (_hm(o + 120), _hm(c - 120), "Midday lull",
         "Volume drops and prices drift. No new scalps. Manage what you hold; move nothing except to cut a loss."),
        (_hm(c - 120), _hm(c - LAST_ENTRY_BEFORE_CLOSE), "Afternoon",
         "Volume returns. Last chance for a new day trade, only if it triggers cleanly."),
        (_hm(c - LAST_ENTRY_BEFORE_CLOSE), _hm(c - EXIT_BEFORE_CLOSE), "Last hour",
         "No new day trades. If a day trade hasn't reached TP, tighten up and prepare to sell."),
        (_hm(c - EXIT_BEFORE_CLOSE), _hm(c), "Closing",
         f"Sell every day trade and scalp by {_hm(c - EXIT_BEFORE_CLOSE)}. Swing trades stay, with their SL."),
    ]


PSX_SHORT = ("read the signals, choose your trades", "place the limit buy orders (never 'at market')",
             "'at the open' plans fill; don't chase above your limit; set TP and SL once filled",
             "best time for entries and scalps", "lull: no new scalps", "last new day trades",
             "no new day trades", "sell every day trade and scalp")
CRYPTO_SHORT = ("daily signals are calculated from this close", "calm: limit orders in the entry zone fill here",
                "volume builds: buy-stop entries more reliable", "busiest: best for scalps and breakouts",
                "volume fades: take profits", "thin: no new scalps")

CRYPTO_WINDOWS = [
    ("05:00", "05:30", "Daily candle close (00:00 UTC)",
     "Mizan's daily signals are calculated from this close. Run the briefing after it."),
    ("05:30", "12:00", "Asia session", "Calmer. Limit orders inside the entry zone fill here; breakouts often fail."),
    ("12:00", "17:30", "London session", "Volume builds. Buy-stop entries are more reliable from here on."),
    ("17:30", "22:00", "London + New York overlap (busiest)",
     "The biggest moves of the day. Best window for scalps and breakouts; also where stops get hit fastest."),
    ("22:00", "02:00", "New York afternoon", "Volume fades. Take profits; avoid new scalps late in the window."),
    ("02:00", "05:00", "Quiet hours", "Thin trading and wide spreads. No new scalps; keep the SL orders in place."),
]


def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def timing(market: str, now: datetime | None = None) -> dict:
    """Where we are in the trading day (Pakistan time) and what to do now.

    Returns dict(open, phase, do, next, windows, now) where windows is the day's full table."""
    now = (now or datetime.now(PKT)).astimezone(PKT)
    m = now.hour * 60 + now.minute
    if market == "crypto":
        cur = None
        for a, b, name, do in CRYPTO_WINDOWS:
            lo, hi = _mins(a), _mins(b)
            inside = lo <= m < hi if lo < hi else (m >= lo or m < hi)
            if inside:
                cur = (a, b, name, do)
        a, b, name, do = cur or CRYPTO_WINDOWS[0]
        return dict(open=True, phase=name, do=do, next=f"until {b} PKT", windows=CRYPTO_WINDOWS,
                    now=now.strftime("%H:%M"))
    wd = now.weekday()
    wins = psx_windows(wd if wd < 5 else 0)
    if wd < 5:
        o, c = PSX_HOURS[wd]
        for a, b, name, do in wins:
            if _mins(a) <= m < _mins(b):
                return dict(open=o <= m < c, phase=name, do=do, next=f"until {b} PKT", windows=wins,
                            now=now.strftime("%H:%M"))
        if m < _mins(wins[0][0]):
            return dict(open=False, phase="Market closed", do="The morning signals arrive before the pre-open.",
                        next=f"pre-open at {wins[1][0]} PKT", windows=wins, now=now.strftime("%H:%M"))
    nxt = now + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return dict(open=False, phase="Market closed",
                do="Review today's trades and read the evening plan. Swing SL orders must be re-entered tomorrow "
                   "if your broker cancels them overnight.",
                next=f"pre-open {nxt:%a} at {psx_windows(nxt.weekday())[1][0]} PKT", windows=wins,
                now=now.strftime("%H:%M"))


def timing_text(market: str, now: datetime | None = None, short: bool = True) -> list[str]:
    """The day's clock as message lines (short=False gives the full advice for each window)."""
    now = (now or datetime.now(PKT)).astimezone(PKT)
    if market == "crypto":
        head, wins, brief = "MARKET TIMING (crypto never closes; Pakistan time)", CRYPTO_WINDOWS, CRYPTO_SHORT
    else:
        wd = now.weekday() if now.weekday() < 5 else 0
        head = "MARKET TIMING (PSX, Pakistan time; confirm Friday and Ramadan hours with your broker)"
        wins, brief = psx_windows(wd), PSX_SHORT
    if short:
        return [head] + [f"{a}-{b} {txt}" for (a, b, _, _), txt in zip(wins, brief)]
    return [head] + [f"{a}-{b} {name}: {do}" for a, b, name, do in wins]
