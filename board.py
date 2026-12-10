"""The order board: a small plan for the next session, for every symbol in the list.

Two plan types, both built from the morning briefing's scan (no extra downloads):

* Dip orders: a limit BUY a set % under the 20-day high, a limit SELL at the profit target,
  and a stop. Only in uptrends, and only where the same repeat trade made money in the past.
* Quick trades (next session): the day-trade setup of each symbol, its entry (at the open or
  on a buy-stop), stop and target, and how often that target was hit before the stop on past
  days like today.

Choosing the quick-trade target
-------------------------------
The plain "best average" target tends to be a big, rarely hit one (a +20% target hit 6% of
the time can still average slightly positive). For a quick trade that is not a plan, it is a
lottery ticket. So the board picks the MOST RELIABLE target that still earns at least half of
the best average after costs. Same edge, far more often a win.

What counts as an edge
----------------------
Quick trade: a buy setup, 30+ past cases, an average result of at least +0.10% after costs on
both sides, and a target hit first at least 25% of the time.
Dip order: long-term uptrend, no Exit signal, 3+ completed past cycles, and a total past profit.

Plain pandas/numpy: no network, so it is tested offline.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import daytrade

MIN_AVG = 0.10           # % after costs: below this the "edge" is rounding noise
MIN_HIT = 25.0           # % target-first: below this a quick trade is a lottery ticket
GOOD_HIT = 60.0          # the "hit the target first ≥ 60%" tile
KEEP_SHARE = 0.5         # a more reliable target may give up at most half of the best average
MIN_DIP_CYCLES = 3
BEST_N = 10              # rows on "Best right now"

# Validation (stricter than "edge"): a quick trade must pass every check to be a validated signal.
PRICE_LIMIT = {"psx": 10.0, "crypto": float("inf")}   # PSX daily price limit, % (a target beyond it can't hit
                                                       # in one session). Edit if PSX changes its circuit rule.
VALID_HIT = 40.0         # target hit first in at least this % of past cases
VALID_AVG = 0.15         # average result per trade after costs, %
VALID_N = 40             # past cases
RECENT_SHARE = 1 / 3     # the most recent third of past cases must still make money
VALID_MIN_VALUE = {"psx": 5_000_000.0, "crypto": 2_000_000.0}   # traded value per day

# Momentum tier: strong movers (the kind that run to the upper limit). Bigger average result,
# lower hit rate, higher risk. Shown in their own list, never mixed with validated signals.
MOMENTUM_SETUPS = ("Momentum", "Breakout continuation", "Pullback bounce")
MOM_AVG = 0.30           # average result per trade after costs, %
MOM_N = 30
MOM_MIN_VALUE = {"psx": 1_000_000.0, "crypto": 1_000_000.0}
TIERS = ("Validated only", "Validated + momentum (high risk)", "Every signal with an edge")

PRICE_RANGES = ("All prices", "Penny stocks", "Custom range")
PENNY_MAX = {"psx": 10.0, "crypto": 1.0}            # "penny" = under this price (PKR / USD)
THIN_VALUE = {"psx": 2_000_000.0, "crypto": 250_000.0}   # 20-day average traded value per day

PLAN_TYPES = ("Dip orders", "Quick trades (next session)")
SHOWS = ("Best right now", "Every symbol with an edge", "Everything")


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


# ----------------------------------------------------------------------------
# Quick-trade fields for one symbol (called by briefing.analyse_symbol)
# ----------------------------------------------------------------------------
def reliable_pick(levels: pd.DataFrame, min_n: int = daytrade.MIN_SAMPLE) -> pd.Series | None:
    """The target hit first most often among those keeping ≥ half of the best average result."""
    ok = levels[(levels.n >= min_n) & (levels.avg > 0)]
    if ok.empty:
        return None
    top = ok.avg.max()
    keep = ok[ok.avg >= top * KEEP_SHARE]
    return keep.loc[keep.p_target.idxmax()]


def quick_fields(dp: daytrade.DayPlan, d: pd.DataFrame | None = None, market: str = "psx",
                 cost: float = 0.002) -> dict:
    """Flat quick-trade fields from a next-session day plan.

    Targets beyond the market's daily price limit are never picked. With the analysed history `d`,
    the picked target is replayed again to see whether it still works on the most recent third of
    past cases (a simple walk-forward check), and the chart context is recorded for validation."""
    n_same = int(dp.levels.n.max()) if len(dp.levels) else 0
    same = n_same >= daytrade.MIN_SAMPLE
    lv = dp.levels if same else dp.base_levels
    limit = PRICE_LIMIT.get(market, float("inf"))
    if len(lv) and dp.entry and np.isfinite(limit):
        lv = lv[lv.tp_atr * dp.atr / dp.entry * 100 <= limit]
    pk = reliable_pick(lv) if len(lv) else None
    out = dict(qt_setup=dp.setup, qt_tone=dp.tone, qt_mode=dp.entry_mode, qt_entry=float(dp.entry),
               qt_stop=float(dp.stop), qt_sl_pct=float((1 - dp.stop / dp.entry) * 100) if dp.entry else np.nan,
               qt_from="same setup" if same else "all days", qt_target=np.nan, qt_tp_pct=np.nan,
               qt_p=np.nan, qt_lo=np.nan, qt_p_stop=np.nan, qt_avg=np.nan, qt_n=0, qt_bars=np.nan, qt_blocked="",
               qt_recent_n=0, qt_recent_p=np.nan, qt_recent_avg=np.nan)
    if pk is not None:
        tgt = dp.entry + float(pk.tp_atr) * dp.atr
        out.update(qt_target=float(tgt), qt_tp_pct=float((tgt / dp.entry - 1) * 100), qt_p=float(pk.p_target),
                   qt_lo=float(pk.lo), qt_p_stop=float((pk.p_stop or 0) + (pk.p_both or 0)),
                   qt_avg=float(pk.avg), qt_n=int(pk.n))
        blk = [n for n in dp.notes if "sits between entry and target" in n]
        out["qt_blocked"] = blk[0].split(" (")[0] if blk else ""
    if d is not None and pk is not None and len(d):
        try:
            idx = daytrade.similar_days(d, dp.setup if same else None)
            sim = daytrade.simulate(d, idx, float(pk.tp_atr), dp.sl_atr, 1, dp.entry_mode, cost)
            f = sim[sim.filled.astype(bool)].sort_values("i")
            k = max(10, int(len(f) * RECENT_SHARE))
            rc = f.tail(k)
            out.update(qt_recent_n=int(len(rc)),
                       qt_recent_p=float((rc.outcome == "target").mean() * 100) if len(rc) else np.nan,
                       qt_recent_avg=float(rc.ret.mean()) if len(rc) else np.nan)
        except Exception:
            pass
    if d is not None and len(d):
        r = d.iloc[-1]
        g = lambda c_: float(r[c_]) if c_ in d and pd.notna(r[c_]) else np.nan
        out.update(ctx_above200=bool(r.close > r.sma200) if pd.notna(g("sma200")) else None,
                   ctx_above50=bool(r.close > r.sma50) if pd.notna(g("sma50")) else None,
                   ctx_rsi=g("rsi"), ctx_rsi2=g("rsi2"), ctx_rel_vol=g("rel_vol"), ctx_adx=g("adx"),
                   ctx_atr_pct=float(dp.atr / dp.entry * 100) if dp.entry else np.nan)
    return out


# ----------------------------------------------------------------------------
# Small-profit day trades (any price; penny is just a filter): small target, high hit rate,
# small loss, real costs including the broker's per-share minimum
# ----------------------------------------------------------------------------
PENNY_SCAN_MAX = float("inf")  # small-profit plans are computed for every price
PENNY_LEVELS = (0.2, 0.3, 0.4, 0.5, 0.75)   # small targets, in ATRs
PENNY_SL_ATR = 0.6             # tight stop
MIN_COMM_PER_SHARE = 0.03      # PKR per share minimum brokerage on low-priced shares: CHECK YOUR BROKER
SAFE_HIT = 55.0                # target hit first in at least this % of past cases
SAFE_STOP_MAX = 35.0           # stop hit in at most this % of past cases
SAFE_N = 30
SAFE_MAX_STOP_PCT = 4.0        # stop no further than this % below the buy
SAFE_MAX_LOSS_PCT = 1.0        # default: lose at most this % of the amount if the stop is hit
SAFE_MAX_VOL_SHARE = 5.0       # buy at most this % of an average day's volume
SAFE_MIN_VALUE = 1_000_000.0   # PKR traded per day
SAFE_CHASE_PCT = 0.5           # skip if it opens more than this % above the buy price

# Best available (near miss): a plan that failed a few SOFT checks but none of the HARD ones.
# Hard checks are about whether the trade can pay at all and can be filled (Shariah, positive average and
# expected profit after costs, enough past cases, liquidity, not locked at the limit). They are never relaxed.
# Soft checks are quality thresholds; missing up to NEAR_MAX_SOFT of them moves the plan to the best-available
# tier, which is traded at NEAR_SIZE of the normal amount.
NEAR_MAX_SOFT = 2
NEAR_HIT = 45.0                # floor under the soft "target hit first" threshold
NEAR_STOP_MAX = 45.0           # ceiling over the soft "stop hit" threshold
NEAR_SIZE = 0.5                # share of the normal size for best-available trades


def penny_cost(price: float, base: float = 0.002, min_comm: float = MIN_COMM_PER_SHARE) -> float:
    """Cost per side as a fraction: the normal % cost, or the per-share minimum brokerage if bigger."""
    if not (price > 0):
        return base
    return max(base, min_comm / price + 0.0005)


def _tick_up(x: float, t: float = 0.01) -> float:
    return round(math.ceil(round(x / t, 6)) * t, 6)


def _tick_dn(x: float, t: float = 0.01) -> float:
    return round(math.floor(round(x / t, 6)) * t, 6)


FIXED_TP = (1.0, 1.5, 2.0, 3.0)   # fixed small targets (%) tested on every stock's own history
TARGET_CHOICES = ("Most reliable (auto)",) + tuple(f"+{x:g}%" for x in FIXED_TP)


def _fx(pct: float) -> str:
    return f"pn_fx{int(round(pct * 10))}"


def penny_fields(d: pd.DataFrame, dp: daytrade.DayPlan, market: str = "psx", base_cost: float = 0.002) -> dict:
    """A one-day plan with a small, reliable target and a tight stop, tested with real costs.

    Besides the most reliable ATR-sized target, each fixed target in FIXED_TP (+1%, +1.5%, ...)
    is tested too (pn_fx15_p, pn_fx15_avg, ... for +1.5%), so the user can pick one size for all."""
    out = dict(pn_entry=np.nan, pn_tp=np.nan, pn_stop=np.nan, pn_tp_pct=np.nan, pn_sl_pct=np.nan, pn_p=np.nan,
               pn_p_stop=np.nan, pn_avg=np.nan, pn_n=0, pn_cost=np.nan, pn_mode=dp.entry_mode, pn_tone=dp.tone)
    for x in FIXED_TP:
        out.update({f"{_fx(x)}_p": np.nan, f"{_fx(x)}_ps": np.nan, f"{_fx(x)}_avg": np.nan, f"{_fx(x)}_n": 0})
    # A plan is worked out on buy-setup days AND on ordinary days ("No clear edge"): the replay decides whether
    # it pays. Ordinary-day plans can never be 'safe' (see the "buy setup today" check); they can only reach
    # the best-available tier. Weak days ('avoid': below the long-term trend) get no plan at all.
    if market != "psx" or not (0 < dp.entry <= PENNY_SCAN_MAX) or dp.tone == "avoid" or not (dp.atr > 0):
        return out
    e = dp.entry
    cost = penny_cost(e, base_cost)
    same = daytrade.similar_days(d, dp.setup)
    idx = same if len(same) >= SAFE_N * 1.5 else daytrade.similar_days(d, None)
    st_ = _tick_dn(e - PENNY_SL_ATR * dp.atr)
    if st_ >= e:
        st_ = round(e - 0.01, 2)
    out.update(pn_entry=float(e), pn_stop=float(st_), pn_sl_pct=float((1 - st_ / e) * 100), pn_cost=float(cost))
    # fixed small targets, in ATRs of this stock
    try:
        fx = daytrade.odds_table(d, idx, tuple(x / 100 * e / dp.atr for x in FIXED_TP), PENNY_SL_ATR, 1,
                                 dp.entry_mode, cost)
        for x, r in zip(FIXED_TP, fx.itertuples()):
            out.update({f"{_fx(x)}_p": float(r.p_target), f"{_fx(x)}_ps": float((r.p_stop or 0) + (r.p_both or 0)),
                        f"{_fx(x)}_avg": float(r.avg), f"{_fx(x)}_n": int(r.n)})
    except Exception:
        pass
    tbl = daytrade.odds_table(d, idx, PENNY_LEVELS, PENNY_SL_ATR, 1, dp.entry_mode, cost)
    tick_pct = 0.01 / e * 100
    lim = PRICE_LIMIT.get(market, float("inf"))
    ok = tbl[(tbl.n >= SAFE_N) & (tbl.avg > 0) & (tbl.tp_pct >= 2 * tick_pct) & (tbl.tp_pct <= lim)]
    if ok.empty:
        return out
    pk = ok.loc[ok.p_target.idxmax()]
    tp = _tick_up(e + float(pk.tp_atr) * dp.atr)
    out.update(pn_tp=float(tp), pn_tp_pct=float((tp / e - 1) * 100), pn_p=float(pk.p_target),
               pn_p_stop=float((pk.p_stop or 0) + (pk.p_both or 0)), pn_avg=float(pk.avg), pn_n=int(pk.n))
    return out


def use_fixed_target(rows: pd.DataFrame, pct: float) -> pd.DataFrame:
    """Swap each plan's target for a fixed +pct% and its tested odds (rows without them drop out)."""
    k = _fx(pct)
    if f"{k}_p" not in rows:
        return rows.iloc[0:0]
    df = rows.copy()
    e = pd.to_numeric(df.pn_entry, errors="coerce")
    df["pn_tp"] = [_tick_up(x * (1 + pct / 100)) if np.isfinite(x) else np.nan for x in e]
    df["pn_tp_pct"] = (df.pn_tp / e - 1) * 100
    df["pn_p"] = pd.to_numeric(df[f"{k}_p"], errors="coerce")
    df["pn_p_stop"] = pd.to_numeric(df[f"{k}_ps"], errors="coerce")
    df["pn_avg"] = pd.to_numeric(df[f"{k}_avg"], errors="coerce")
    df["pn_n"] = pd.to_numeric(df[f"{k}_n"], errors="coerce")
    return df[df.pn_p.notna() & e.notna()]


GRADES = ("A+", "A", "B")
AN_MIN_N = 50


def model_lift(model: dict | None, pct: float) -> float:
    m = (model or {}).get(str(float(pct))) or (model or {}).get(str(pct)) or {}
    return float(m.get("lift", np.nan)) if m else np.nan


def add_grades(df: pd.DataFrame, target_pct: float | None, model: dict | None = None) -> pd.DataFrame:
    """Analog odds for each plan's target and an A+ / A / B grade.

    A+ = passes every safety check, the analogs agree (target first ≥ SAFE_HIT, positive average),
         a momentum burst (A/A-/B), and the engine beat ordinary days out of sample (lift ≥ 1.1).
    A  = passes every check and the analogs agree.
    B  = passes every check, but the analogs don't agree (or there are none)."""
    if df.empty:
        return df
    df = df.copy()
    pcts = [target_pct if target_pct else min(FIXED_TP, key=lambda x: abs(x - (t if t == t else 1.5)))
            for t in df.pn_tp_pct]
    keys = [f"an{int(round(x * 10))}" for x in pcts]
    g = lambda r, k, f: pd.to_numeric(r.get(f"{k}_{f}", np.nan), errors="coerce")
    recs = df.to_dict("records")
    df["an_target"] = pcts
    df["an_p"] = [g(r, k, "p") for r, k in zip(recs, keys)]
    df["an_ps"] = [g(r, k, "ps") for r, k in zip(recs, keys)]
    df["an_avg"] = [g(r, k, "avg") for r, k in zip(recs, keys)]
    df["an_n"] = [g(r, k, "n") for r, k in zip(recs, keys)]
    df["lift"] = [model_lift(model, x) for x in pcts]
    agree = (df.an_p >= SAFE_HIT) & (df.an_avg > 0) & (df.an_n >= AN_MIN_N)
    brst = df["mb_rating"].isin(["A", "A-", "B"]) if "mb_rating" in df else pd.Series(False, index=df.index)
    useful = df.lift >= analog_min_lift()
    df["grade"] = np.where(df.safe & agree & brst & useful, "A+",
                           np.where(df.safe & agree, "A", np.where(df.safe, "B", "")))
    order = {"A+": 0, "A": 1, "B": 2, "": 3}
    df["_g"] = df.grade.map(order)
    df["_a"] = df.an_p.fillna(-1)
    return df.sort_values(["_g", "_a", "pn_p"], ascending=[True, False, False]).drop(columns=["_g", "_a"]) \
        .reset_index(drop=True)


def analog_min_lift() -> float:
    import analog
    return analog.MIN_LIFT


def safe_penny(rows: pd.DataFrame, amount: float, max_price: float = 10.0, max_loss_pct: float = SAFE_MAX_LOSS_PCT,
               min_comm: float = MIN_COMM_PER_SHARE, target_pct: float | None = None,
               model: dict | None = None) -> pd.DataFrame:
    """Shariah penny stocks with a safe one-day plan: shares sized so a stop loses at most
    `max_loss_pct` of the amount, profit and loss after real penny costs, and the checks."""
    if rows.empty or "pn_tp" not in rows:
        return pd.DataFrame()
    if target_pct:
        rows = use_fixed_target(rows, target_pct)
        if rows.empty:
            return pd.DataFrame()
    df = rows.copy()
    for c in ("close", "pn_entry", "pn_tp", "pn_stop", "pn_tp_pct", "pn_sl_pct", "pn_p", "pn_p_stop", "pn_avg",
              "pn_n", "avg_value"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    df = df[df.pn_tp.notna() & (df.close <= (max_price or float("inf")))].copy()
    if df.empty:
        return df
    if "shariah" not in df:
        df["shariah"] = "Shariah"                        # KMI lists only hold Shariah stocks
    df["cost"] = [penny_cost(e, 0.002, min_comm) for e in df.pn_entry]
    risk_ps = df.pn_entry * (1 + df.cost) - df.pn_stop * (1 - df.cost)
    q_amt = (amount / (df.pn_entry * (1 + df.cost))).fillna(0)
    q_risk = (amount * max_loss_pct / 100 / risk_ps.where(risk_ps > 0)).fillna(0)
    df["qty"] = np.floor(np.minimum(q_amt, q_risk))
    df["invest"] = df.qty * df.pn_entry
    df["profit"] = df.qty * (df.pn_tp * (1 - df.cost) - df.pn_entry * (1 + df.cost))
    df["loss"] = df.qty * (df.pn_stop * (1 - df.cost) - df.pn_entry * (1 + df.cost))
    vol_day = df.avg_value / df.close
    df["vol_share"] = df.qty / vol_day * 100
    df["buy_max"] = [_tick_dn(e * (1 + SAFE_CHASE_PCT / 100)) for e in df.pn_entry]
    # expected money per trade from the past odds (trades closed at the close count as ~0)
    df["expected"] = df.pn_p / 100 * df.profit + df.pn_p_stop / 100 * df.loss
    checks = []
    for r in df.itertuples():
        a50 = getattr(r, "ctx_above50", None)
        tone = getattr(r, "pn_tone", "buy")
        tone = "buy" if not isinstance(tone, str) or not tone else tone      # scans from before pn_tone existed
        # (check, passed, hard). Hard checks are never relaxed; see NEAR_MAX_SOFT above.
        c = [("Shariah", r.shariah != "Non-Shariah", True),
             (f"Target hit first ≥ {SAFE_HIT:g}%", r.pn_p >= SAFE_HIT, False),
             (f"Stop hit ≤ {SAFE_STOP_MAX:g}%", r.pn_p_stop <= SAFE_STOP_MAX, False),
             ("Average > 0 after penny costs", r.pn_avg > 0, True),
             (f"{SAFE_N}+ past cases", r.pn_n >= SAFE_N, True),
             (f"Stop within {SAFE_MAX_STOP_PCT:g}%", r.pn_sl_pct <= SAFE_MAX_STOP_PCT, False),
             ("Profit after costs > 0", r.profit > 0, True),
             ("Expected profit per trade > 0 (wins × profit beat stops × loss)", r.expected > 0, True),
             ("Didn't close at the upper limit (could open locked, no fill)",
              not (_num(r, "chg_pct", 0) >= PRICE_LIMIT["psx"] - 0.5), True),
             ("Liquid (PKR 1M+ a day)", bool(r.avg_value >= SAFE_MIN_VALUE) if np.isfinite(r.avg_value) else False,
              True),
             (f"Order ≤ {SAFE_MAX_VOL_SHARE:g}% of a day's volume",
              bool(r.vol_share <= SAFE_MAX_VOL_SHARE) if np.isfinite(r.vol_share) else False, True),
             ("Above its 50-day average", bool(a50) if a50 is not None and a50 == a50 else False, False),
             ("A buy setup today (not an ordinary day)", tone == "buy", False)]
        checks.append(c)
    df["safe"] = [all(bool(ok) for _, ok, _ in c) for c in checks]
    df["safe_checks"] = [f"{sum(bool(ok) for _, ok, _ in c)}/{len(c)}" for c in checks]
    df["safe_why"] = ["" if v else "; ".join(n for n, ok, _ in c if not ok) for v, c in zip(df.safe, checks)]
    hard_ok = [all(bool(ok) for _, ok, hard in c if hard) for c in checks]
    soft_bad = [sum(1 for _, ok, hard in c if not hard and not bool(ok)) for c in checks]
    floors = ((df.pn_p >= NEAR_HIT) & (df.pn_p_stop <= NEAR_STOP_MAX)).fillna(False).to_numpy()
    # best available: failed 1..NEAR_MAX_SOFT soft checks, no hard check, and still above the floors
    df["near"] = [bool(h and 0 < n <= NEAR_MAX_SOFT and f) for h, n, f in zip(hard_ok, soft_bad, floors)]
    df["guide"] = [order_guide(r) for r in df.itertuples()]
    df = df.sort_values(["safe", "pn_p", "pn_avg"], ascending=False).reset_index(drop=True)
    return add_grades(df, target_pct, model)


def order_guide(r, exit_by: str = "15:20") -> str:
    """Where to place the order and where to get out, in plain steps."""
    q = int(r.qty) if r.qty == r.qty else 0
    gap_tp, gap_sl = r.pn_tp - r.pn_entry, r.pn_entry - r.pn_stop
    how = (f"at the open, place a LIMIT BUY for {q:,} shares at {r.buy_max:.2f}. It usually fills near "
           f"{r.pn_entry:.2f}; if it opens above {r.buy_max:.2f}, it won't fill: skip the trade") \
        if r.pn_mode != "stop" else \
        (f"only if it trades at {r.pn_entry:.2f} or higher, buy {q:,} shares (buy-stop); otherwise no trade")
    return (f"1) BUY: {how}. "
            f"2) TAKE PROFIT: the moment you're filled, place a LIMIT SELL at {r.pn_tp:.2f} "
            f"(+{r.pn_tp_pct:.2f}%, about PKR {r.profit:,.0f} after costs). If you were filled above "
            f"{r.pn_entry:.2f}, use your fill price + {gap_tp:.2f}. "
            f"3) STOP: if it trades at {r.pn_stop:.2f} or lower (fill price − {gap_sl:.2f}), sell at once "
            f"(about PKR {abs(r.loss):,.0f} loss). Use a stop order if your broker has one, otherwise a Mizan "
            "trade-watcher alert. "
            f"4) TIME EXIT: if neither happens by {exit_by}, sell at the market price. Never hold it overnight.")


# ----------------------------------------------------------------------------
# Money per trade
# ----------------------------------------------------------------------------
def shares(amount: float, price: float, cost: float, fractional: bool = False) -> float:
    if not (price > 0) or not (amount > 0):
        return 0.0
    raw = amount / (price * (1 + cost))
    return math.floor(raw * 1e6) / 1e6 if fractional else float(int(raw))


def pnl(qty: float, buy: float, sell: float, cost: float) -> float:
    """Profit or loss in money after paying `cost` on the buy and on the sell."""
    return qty * (sell * (1 - cost) - buy * (1 + cost))


# ----------------------------------------------------------------------------
# The board
# ----------------------------------------------------------------------------
def has_quick(rows: pd.DataFrame) -> bool:
    return "qt_setup" in rows.columns


def quick_board(rows: pd.DataFrame, amount: float, cost: float, fractional: bool = False) -> pd.DataFrame:
    """One row per symbol with its next-session quick trade, money per trade and edge."""
    if rows.empty or not has_quick(rows):
        return pd.DataFrame()
    df = rows.copy()
    for c in ("qt_entry", "qt_stop", "qt_target", "qt_p", "qt_lo", "qt_avg", "qt_n", "qt_tp_pct", "qt_sl_pct",
              "qt_p_stop"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["qty"] = [shares(amount, e, cost, fractional) for e in df.qt_entry]
    df["profit"] = [pnl(q, e, t, cost) if np.isfinite(t) else np.nan
                    for q, e, t in zip(df.qty, df.qt_entry, df.qt_target)]
    df["loss"] = [pnl(q, e, s, cost) for q, e, s in zip(df.qty, df.qt_entry, df.qt_stop)]
    df["expected"] = df.qty * df.qt_entry * df.qt_avg / 100
    df["edge"] = ((df.qt_tone == "buy") & (df.qt_n >= daytrade.MIN_SAMPLE) & (df.qt_avg >= MIN_AVG)
                  & (df.qt_p >= MIN_HIT) & (df.qty > 0)).fillna(False)
    df["buy_how"] = np.where(df.qt_mode == "stop", "Above today's high", "At the open")
    df["why_not"] = [_why_not_quick(r) for r in df.itertuples()]
    return df


def _why_not_quick(r) -> str:
    if r.edge:
        return ""
    if r.qt_tone == "avoid":
        return "Weak setup: stay out"
    if r.qt_tone != "buy":
        return "No setup today"
    if _nan(r.qt_avg) or r.qt_n < daytrade.MIN_SAMPLE:
        return "No target paid after costs"
    if r.qt_avg < MIN_AVG:
        return "Average too small to matter"
    if r.qt_p < MIN_HIT:
        return "Target rarely hit first"
    if r.qty <= 0:
        return "Amount too small for one share"
    return ""


def dip_board(rows: pd.DataFrame, amount: float, cost: float, near_pct: float, fractional: bool = False,
              sl_pct: float = 8.0) -> pd.DataFrame:
    """One row per symbol with its dip-buy order, money per trade and edge."""
    if rows.empty or "dip_buy" not in rows.columns:
        return pd.DataFrame()
    df = rows.copy()
    for c in ("dip_buy", "dip_sell", "dip_gap", "dip_total", "dip_trades", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df.dip_buy.notna()].copy()
    if df.empty:
        return df
    if "dip_sl_pct" in df:
        sl = pd.to_numeric(df.dip_sl_pct, errors="coerce").fillna(sl_pct)
    else:
        sl = pd.Series(sl_pct, index=df.index)
    df["dip_stop"] = np.where(sl > 0, df.dip_buy * (1 - sl / 100), np.nan)
    if "dip_win" not in df:
        df["dip_win"] = np.nan
    df["qty"] = [shares(amount, b, cost, fractional) for b in df.dip_buy]
    df["profit"] = [pnl(q, b, s, cost) for q, b, s in zip(df.qty, df.dip_buy, df.dip_sell)]
    df["loss"] = [pnl(q, b, s, cost) if np.isfinite(s) else np.nan
                  for q, b, s in zip(df.qty, df.dip_buy, df.dip_stop)]
    cap = pd.to_numeric(df["dip_cap"], errors="coerce") if "dip_cap" in df else pd.Series(np.nan, index=df.index)
    df["dip_past"] = df.dip_total * (amount / cap.where(cap > 0))     # replay profit at THIS amount
    df["close_to"] = df.dip_gap.abs() <= near_pct
    df["fills_open"] = df.dip_gap >= 0          # price already at / under the buy line
    df["edge"] = (df.dip_ok.astype(bool) & ~df.dip_holding.astype(bool) & (df.dip_total > 0)
                  & (df.dip_trades >= MIN_DIP_CYCLES) & (df.qty > 0)).fillna(False)
    df["why_not"] = [_why_not_dip(r) for r in df.itertuples()]
    return df


def _why_not_dip(r) -> str:
    if r.edge:
        return ""
    if not r.dip_ok:
        return "Downtrend or Exit signal"
    if r.dip_holding:
        return "Replay still holding one"
    if r.dip_trades < MIN_DIP_CYCLES:
        return "Too few past cycles"
    if not (r.dip_total > 0):
        return "Lost money in the past"
    return "Amount too small"


def view(board: pd.DataFrame, plan_type: str, show: str) -> pd.DataFrame:
    """Filter and sort the board for one of the three 'Board shows' choices."""
    if board.empty:
        return board
    if plan_type == PLAN_TYPES[0]:
        if show == SHOWS[0]:
            b = board[board.edge & board.close_to]
        elif show == SHOWS[1]:
            b = board[board.edge]
        else:
            b = board
        b = b.assign(_k=-b.dip_gap.where(b.dip_gap < 0, 0)).sort_values(["_k", "dip_total"], ascending=[True, False])
        b = b.drop(columns="_k")
        return b.head(BEST_N) if show == SHOWS[0] else b
    if show == SHOWS[0]:
        b = board[board.edge].sort_values(["expected", "qt_p"], ascending=False).head(BEST_N)
    elif show == SHOWS[1]:
        b = board[board.edge].sort_values(["expected", "qt_p"], ascending=False)
    else:
        b = board.assign(_e=board.edge.astype(int)).sort_values(["_e", "expected"], ascending=False).drop(columns="_e")
    return b


# ----------------------------------------------------------------------------
# Price ranges, penny stocks and liquidity
# ----------------------------------------------------------------------------
def in_range(rows: pd.DataFrame, lo: float | None = None, hi: float | None = None,
             min_value: float | None = None) -> pd.DataFrame:
    """Rows whose last close is within [lo, hi]; optionally drop thinly traded ones.

    A symbol with no traded-value figure (scans before v3.1) is kept, not dropped."""
    if rows.empty or "close" not in rows:
        return rows
    c = pd.to_numeric(rows["close"], errors="coerce")
    ok = c.notna()
    if lo is not None and lo > 0:
        ok &= c >= lo
    if hi is not None and hi > 0:
        ok &= c <= hi
    if min_value and "avg_value" in rows:
        v = pd.to_numeric(rows["avg_value"], errors="coerce")
        ok &= v.isna() | (v >= min_value)
    return rows[ok]


def liquidity(v: float, market: str = "psx") -> str:
    if _nan(v):
        return "Unknown"
    thin = THIN_VALUE.get(market, THIN_VALUE["psx"])
    if v < thin:
        return "Thin"
    if v < thin * 10:
        return "Fair"
    return "Good"


def penny_list(rows: pd.DataFrame, max_price: float, amount: float, cost: float, near_pct: float,
               market: str = "psx", fractional: bool = False) -> pd.DataFrame:
    """Every symbol under `max_price`, with today's signal, setups and whether a plan has an edge."""
    pr = in_range(rows, None, max_price)
    if pr.empty:
        return pd.DataFrame()
    out = pr[["symbol", "close"]].copy()
    for c in ("chg_pct", "label", "score", "ready", "avg_value"):
        out[c] = pr[c] if c in pr else np.nan
    out["liquid"] = [liquidity(v, market) for v in pd.to_numeric(out.avg_value, errors="coerce")]
    out["qty"] = [shares(amount, p, cost, fractional) for p in pd.to_numeric(out.close, errors="coerce")]
    q = quick_board(pr, amount, cost, fractional)
    if not q.empty:
        out = out.merge(q[["symbol", "qt_setup", "edge"]].rename(columns={"edge": "quick_edge"}), on="symbol",
                        how="left")
    else:
        out["qt_setup"], out["quick_edge"] = "", False
    dp = dip_board(pr, amount, cost, near_pct, fractional)
    if not dp.empty:
        out = out.merge(dp[["symbol", "dip_buy", "dip_gap", "edge"]].rename(columns={"edge": "dip_edge"}),
                        on="symbol", how="left")
    else:
        out["dip_buy"], out["dip_gap"], out["dip_edge"] = np.nan, np.nan, False
    out["quick_edge"] = out.quick_edge.fillna(False).astype(bool)
    out["dip_edge"] = out.dip_edge.fillna(False).astype(bool)
    out["_k"] = out.quick_edge.astype(int) + out.dip_edge.astype(int)
    return out.sort_values(["_k", "score"], ascending=False).drop(columns="_k").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Live check (today's high and low next to each plan)
# ----------------------------------------------------------------------------
def live_status(row, plan_type: str, live: dict | None) -> str:
    """Where each plan stands given today's live price, high and low."""
    if not live or "error" in live:
        return "No live price"
    now, hi, lo = live.get("price"), live.get("high"), live.get("low")
    if _nan(now):
        return "No live price"
    if plan_type == PLAN_TYPES[0]:
        buy, sell, stop = row.dip_buy, row.dip_sell, row.dip_stop
        if lo <= buy:
            if not _nan(stop) and lo <= stop:
                return "Bought, then fell to the stop"
            if hi >= sell:
                return "Bought; sell price touched today"
            return f"Bought at {buy:,.4g}; now {(now / buy - 1) * 100:+.1f}%"
        return f"Waiting: {(buy / now - 1) * 100:+.1f}% to the buy"
    entry, tgt, stop = row.qt_entry, row.qt_target, row.qt_stop
    if row.qt_mode == "stop" and hi < entry:
        return f"Not triggered: needs {entry:,.4g}"
    t_hit = not _nan(tgt) and hi >= tgt
    s_hit = lo <= stop
    if t_hit and s_hit:
        return "Target and stop both touched: check your fills"
    if t_hit:
        return "Target touched"
    if s_hit:
        return "Stop touched"
    return f"Open: now {(now / entry - 1) * 100:+.1f}% from plan"


# ----------------------------------------------------------------------------
# Validation: only signals that pass every check
# ----------------------------------------------------------------------------
def _num(r, c, default=np.nan):
    v = getattr(r, c, default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def validation_checks(r, market: str = "psx", market_up: bool | None = None) -> list[tuple[str, bool | None]]:
    """(check, passed) for one quick-trade row. None = can't tell (run a new scan)."""
    limit = PRICE_LIMIT.get(market, float("inf"))
    tp = _num(r, "qt_tp_pct")
    rp, ra = _num(r, "qt_recent_p"), _num(r, "qt_recent_avg")
    a200 = getattr(r, "ctx_above200", None)
    rsi2 = _num(r, "ctx_rsi2")
    val = _num(r, "avg_value")
    blk = getattr(r, "qt_blocked", None)
    return [
        ("Has an edge", bool(getattr(r, "edge", False))),
        (f"TP inside the daily price limit (≤{limit:g}%)" if np.isfinite(limit) else "TP size", bool(tp <= limit)
         if np.isfinite(tp) else False),
        (f"Target hit first ≥ {VALID_HIT:g}%", bool(_num(r, "qt_p", 0) >= VALID_HIT)),
        (f"Average ≥ +{VALID_AVG:g}% after costs", bool(_num(r, "qt_avg", -9) >= VALID_AVG)),
        (f"{VALID_N}+ past cases", bool(_num(r, "qt_n", 0) >= VALID_N)),
        ("Still works on recent cases", None if not np.isfinite(ra) else bool(ra > 0 and rp >= VALID_HIT - 10)),
        ("Uptrend (above 200-day average)", None if a200 is None or (isinstance(a200, float) and np.isnan(a200))
         else bool(a200)),
        ("Liquid enough", None if not np.isfinite(val) else bool(val >= VALID_MIN_VALUE.get(market, 0))),
        ("No resistance level before TP", None if blk is None or (isinstance(blk, float) and np.isnan(blk))
         else not bool(blk)),
        ("Not overbought (RSI-2 ≤ 90)", None if not np.isfinite(rsi2) else bool(rsi2 <= 90)),
        ("Market not in a downtrend", None if market_up is None else bool(market_up)),
    ]


def momentum_checks(r, market: str = "psx") -> list[tuple[str, bool | None]]:
    """(check, passed) for the momentum tier."""
    limit = PRICE_LIMIT.get(market, float("inf"))
    tp = _num(r, "qt_tp_pct")
    ra = _num(r, "qt_recent_avg")
    val = _num(r, "avg_value")
    return [
        ("Has an edge", bool(getattr(r, "edge", False))),
        ("Momentum-type setup", str(getattr(r, "qt_setup", "")) in MOMENTUM_SETUPS),
        ("TP inside the daily price limit", bool(tp <= limit) if np.isfinite(tp) else False),
        (f"Average ≥ +{MOM_AVG:g}% after costs", bool(_num(r, "qt_avg", -9) >= MOM_AVG)),
        (f"{MOM_N}+ past cases", bool(_num(r, "qt_n", 0) >= MOM_N)),
        ("Still works on recent cases", None if not np.isfinite(ra) else bool(ra > 0)),
        ("Some liquidity", None if not np.isfinite(val) else bool(val >= MOM_MIN_VALUE.get(market, 0))),
    ]


def validate(q: pd.DataFrame, market: str = "psx", market_up: bool | None = None) -> pd.DataFrame:
    """Add `valid` (passes every check), `checks_passed` ('9/11'), `val_why` (what failed), and
    `tier`: 'Validated', 'Momentum (high risk)' or '' (edge only / nothing)."""
    if q.empty:
        return q
    q = q.copy()
    mom = [all(ok is True for _, ok in momentum_checks(r, market)) for r in q.itertuples()]
    res = [validation_checks(r, market, market_up) for r in q.itertuples()]
    q["valid"] = [all(ok is True for _, ok in c) for c in res]
    q["checks_passed"] = [f"{sum(ok is True for _, ok in c)}/{len(c)}" for c in res]
    q["val_score"] = [sum(ok is True for _, ok in c) / len(c) * 100 for c in res]
    q["val_why"] = ["" if v else "; ".join(n if ok is False else f"{n}: re-scan to check"
                                           for n, ok in c if ok is not True)
                    for v, c in zip(q.valid, res)]
    q["tier"] = ["Validated" if v else "Momentum (high risk)" if m else "" for v, m in zip(q.valid, mom)]
    return q


def tier_filter(q: pd.DataFrame, tier: str) -> pd.DataFrame:
    """Rows to show for one of TIERS (q must have gone through validate)."""
    if q.empty or "tier" not in q:
        return q
    if tier == TIERS[0]:
        return q[q.tier == "Validated"]
    if tier == TIERS[1]:
        q = q[q.tier != ""]
        return q.assign(_t=(q.tier != "Validated").astype(int)).sort_values("_t", kind="stable").drop(columns="_t")
    return q


# ----------------------------------------------------------------------------
# Track record: what actually happened in the next session
# ----------------------------------------------------------------------------
def next_bar_outcome(entry: float, tp: float, stop: float, mode: str, o: float, h: float, l: float, c: float,
                     cost: float, limit_pct: float = float("inf")) -> tuple[str, float]:
    """(result, % after costs) of a quick trade on the session after the signal.

    'At the open' plans buy at the real open; target and stop move with it by the same amount.
    Buy-stop plans fill only if the high reaches the entry. If target and stop were both touched,
    the stop is assumed first (the cautious reading)."""
    if not all(np.isfinite(x) for x in (entry, stop, o, h, l, c)):
        return "No data", np.nan
    if np.isfinite(limit_pct) and mode != "stop" and o >= entry * (1 + limit_pct / 100) - 0.011:
        # opened at the upper limit ('At the open' plans are made from the last close): no room left today
        return "Opened locked at the upper limit", np.nan
    if mode == "stop":
        if h < entry:
            return "Not triggered", np.nan
        e = max(o, entry)
        t_, s_ = tp, stop
    else:
        e = o
        t_, s_ = (tp - entry + o) if np.isfinite(tp) else np.nan, stop - entry + o
    t_hit = np.isfinite(t_) and h >= t_
    s_hit = l <= s_
    if t_hit and s_hit:
        res, out = "Stop (both touched)", s_
    elif t_hit:
        res, out = "Target hit", max(t_, e)
    elif s_hit:
        res, out = "Stop hit", s_
    else:
        res, out = "Closed at the close", c
    return res, ((out / e) * (1 - cost) ** 2 - 1) * 100


# ----------------------------------------------------------------------------
# Live board: live price, today's low/high, buy / TP / stop and what to do now,
# refreshed every LIVE_EVERY seconds while the market is open.
# ----------------------------------------------------------------------------
LIVE_EVERY = 15          # seconds between refreshes while the market is open
LIVE_EVERY_CLOSED = 300  # PSX closed: prices don't move, so check rarely
BUY_ZONE_PCT = 0.5       # up to this % above the buy price still counts as "in the buy zone"
TICK = {"psx": 0.01, "crypto": 1e-8}


def market_open(market: str, now: pd.Timestamp | None = None) -> bool:
    """PSX regular session, Monday to Friday 09:30 to 15:30 Pakistan time. Crypto never closes."""
    if market == "crypto":
        return True
    now = (now if now is not None else pd.Timestamp.now(tz="Asia/Karachi")).tz_convert("Asia/Karachi")
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= mins <= 15 * 60 + 30


def goal_sell_price(qty: float, buy: float, goal: float, cost: float, tick: float) -> float:
    """Lowest sell price on the tick grid that makes `goal` money after costs on both sides."""
    if not (qty > 0) or not (buy > 0):
        return float("nan")
    p = (goal + qty * buy * (1 + cost)) / (qty * (1 - cost))
    return math.ceil(p / tick - 1e-9) * tick


def _levels(b: pd.DataFrame, plan_type: str) -> pd.DataFrame:
    """Buy / TP / stop of each plan in one shape for both plan types."""
    if plan_type == PLAN_TYPES[0]:
        return pd.DataFrame(dict(symbol=b.symbol, close=b.close, buy=b.dip_buy, tp=b.dip_sell, stop=b.dip_stop,
                                 plan_tp_pct=(b.dip_sell / b.dip_buy - 1) * 100, mode="limit", qty=b.qty))
    return pd.DataFrame(dict(symbol=b.symbol, close=b["close"] if "close" in b else b.qt_entry, buy=b.qt_entry,
                             tp=b.qt_target,
                             stop=b.qt_stop, plan_tp_pct=b.qt_tp_pct, mode=b.qt_mode, qty=b.qty))


def live_action(plan_type: str, mode: str, buy: float, tp: float, stop: float, live: dict | None,
                limit_pct: float = float("inf")) -> tuple[str, str]:
    """(what to do now, tone) for one plan. Tone: buy / tp / stop / wait / none."""
    if not live or "error" in live or _nan(live.get("price")):
        return "No live price", "none"
    now = live["price"]
    lo_ = live.get("low", now) if not _nan(live.get("low")) else now
    if (plan_type == PLAN_TYPES[1] and mode != "stop" and np.isfinite(limit_pct)
            and lo_ >= buy * (1 + limit_pct / 100) - 0.011):
        return "Locked at the upper limit all day: no fill, don't chase", "wait"
    hi = live.get("high", now) if not _nan(live.get("high")) else now
    lo = live.get("low", now) if not _nan(live.get("low")) else now
    has_stop = not _nan(stop)
    t_hit = not _nan(tp) and hi >= tp
    if plan_type == PLAN_TYPES[0]:                                   # dip order: limit buy below the price
        if lo <= buy:
            if has_stop and lo <= stop:
                return "Stop hit: exit", "stop"
            if t_hit:
                return "TP hit: book profit", "tp"
            return f"Filled at {buy:,.4g}: hold for TP ({(now / buy - 1) * 100:+.1f}%)", "buy"
        if now <= buy * (1 + BUY_ZONE_PCT / 100):
            return f"BUY ZONE: limit buy at {buy:,.4g}", "buy"
        return f"Wait: {(buy / now - 1) * 100:+.1f}% to the buy", "wait"
    s_hit = has_stop and lo <= stop                                  # quick trade
    if mode == "stop" and hi < buy:
        return f"Wait: buy only above {buy:,.4g} ({(buy / now - 1) * 100:+.1f}%)", "wait"
    if t_hit and s_hit:
        return "TP and stop both touched: check fills", "stop"
    if t_hit:
        return "TP hit: book profit", "tp"
    if s_hit:
        return "Stop hit: skip / exit", "stop"
    if now <= buy * (1 + BUY_ZONE_PCT / 100):
        return f"BUY ZONE: buy near {buy:,.4g}", "buy"
    return f"Above buy by {(now / buy - 1) * 100:.1f}%: don't chase", "wait"


_TONE_ORDER = {"tp": 0, "buy": 1, "stop": 2, "wait": 3, "none": 4}


def session_start(market: str, now: pd.Timestamp | None = None) -> float:
    """Today's session start as a UTC timestamp (PSX 09:00 PKT, crypto 00:00 UTC)."""
    if market == "crypto":
        t = (now if now is not None else pd.Timestamp.now(tz="UTC")).tz_convert("UTC").normalize()
    else:
        t = (now if now is not None else pd.Timestamp.now(tz="Asia/Karachi")).tz_convert("Asia/Karachi") \
            .normalize() + pd.Timedelta(hours=9)
    return t.timestamp()


def apply_goal(b: pd.DataFrame, plan_type: str, goal: float, cost: float, market: str = "psx") -> pd.DataFrame:
    """Replace each plan's target with the sell price that makes `goal` money after costs.

    Adds `tested_tp_pct` (the plan's own tested target, %), `goal_tp_pct` and `goal_ok`
    (True when the move the goal needs is no bigger than the tested target)."""
    if b.empty or not (goal and goal > 0):
        return b
    b = b.copy()
    tick = TICK.get(market, 0.01)
    if plan_type == PLAN_TYPES[0]:
        buy, tgt = "dip_buy", "dip_sell"
    else:
        buy, tgt = "qt_entry", "qt_target"
    e = pd.to_numeric(b[buy], errors="coerce")
    b["tested_tp_pct"] = (pd.to_numeric(b[tgt], errors="coerce") / e - 1) * 100
    b[tgt] = [goal_sell_price(q, x, goal, cost, tick) for q, x in zip(b.qty, e)]
    b["goal_tp_pct"] = (b[tgt] / e - 1) * 100
    b["goal_ok"] = (b.goal_tp_pct <= b.tested_tp_pct.fillna(-1) + 1e-9).fillna(False)
    b["profit"] = [pnl(q, x, t, cost) if np.isfinite(t) else np.nan for q, x, t in zip(b.qty, e, b[tgt])]
    if plan_type == PLAN_TYPES[1]:
        b["qt_tp_pct"] = b.goal_tp_pct
    return b


def live_board(b: pd.DataFrame, plan_type: str, live: dict, cost: float, market: str = "psx") -> pd.DataFrame:
    """One row per plan: live price, change, today's low/high, buy, TP, stop, money, and what to do now.

    If the board went through apply_goal, `vs_tested` says whether the goal's move is within the
    plan's tested target."""
    if b.empty:
        return pd.DataFrame()
    L = _levels(b, plan_type).reset_index(drop=True)
    for c in ("close", "buy", "tp", "stop", "plan_tp_pct", "qty"):
        L[c] = pd.to_numeric(L[c], errors="coerce")
    L["tp_pct"] = (L.tp / L.buy - 1) * 100
    L["vs_tested"] = (np.where(b["goal_ok"].to_numpy(bool), "Within tested move", "Bigger than tested move")
                      if "goal_ok" in b else "")
    if "shariah" in b:
        L["shariah"] = b["shariah"].to_numpy()
    if "tier" in b:
        L["tier"] = b["tier"].to_numpy()
    L["profit"] = [pnl(q, e, t, cost) if np.isfinite(t) else np.nan for q, e, t in zip(L.qty, L.buy, L.tp)]
    L["loss"] = [pnl(q, e, s, cost) if np.isfinite(s) else np.nan for q, e, s in zip(L.qty, L.buy, L.stop)]
    lv = [live.get(s) or {} for s in L.symbol]
    ok = [("error" not in x) and not _nan(x.get("price")) for x in lv]
    L["now"] = [x.get("price", np.nan) if o else np.nan for x, o in zip(lv, ok)]
    L["t_low"] = [x.get("low", np.nan) if o else np.nan for x, o in zip(lv, ok)]
    L["t_high"] = [x.get("high", np.nan) if o else np.nan for x, o in zip(lv, ok)]
    L["chg_pct"] = (L.now / L.close - 1) * 100
    L["to_buy_pct"] = (L.buy / L.now - 1) * 100
    L["source"] = [x.get("source", x.get("error", "")) for x in lv]
    lim = PRICE_LIMIT.get(market, float("inf"))
    act = [live_action(plan_type, m, e, t, s, x, lim) for m, e, t, s, x in zip(L["mode"], L.buy, L.tp, L.stop, lv)]
    L["action"] = [a for a, _ in act]
    L["tone"] = [t for _, t in act]
    L["_o"] = L.tone.map(_TONE_ORDER)
    L["_d"] = L.to_buy_pct.abs().fillna(1e9)
    return L.sort_values(["_o", "_d"]).drop(columns=["_o", "_d"]).reset_index(drop=True)


def day_review(b: pd.DataFrame, plan_type: str, live: dict, cost: float, market: str = "psx") -> dict:
    """How the day went for each plan on a board, from today's live price, high and low.

    Returns counts and per-outcome lists of (symbol, money) for the evening briefing."""
    L = live_board(b, plan_type, live, cost, market)
    out = dict(tp=[], stop=[], open=[], waiting=[], nodata=[], locked=[], board=L)
    if L.empty:
        return out
    for r in L.itertuples():
        if r.tone == "tp":
            out["tp"].append((r.symbol, r.profit))
        elif r.tone == "stop":
            out["stop"].append((r.symbol, r.loss))
        elif r.tone == "none":
            out["nodata"].append((r.symbol, np.nan))
        elif r.action.startswith("Locked"):
            out["locked"].append((r.symbol, np.nan))
        elif r.action.startswith(("Filled", "BUY ZONE")):
            out["open"].append((r.symbol, (r.now / r.buy - 1) * 100))
        else:
            out["waiting"].append((r.symbol, r.to_buy_pct))
    return out


# ----------------------------------------------------------------------------
# Text (morning briefing section and "send this board to my phone")
# ----------------------------------------------------------------------------
def text(b: pd.DataFrame, plan_type: str, unit: str, px, k: int = 8) -> list[str]:
    """Short lines for a message. `px` formats a price."""
    out = []
    if b.empty:
        return out
    tag = lambda r: " [NON-SHARIAH]" if getattr(r, "shariah", "") == "Non-Shariah" else ""
    if plan_type == PLAN_TYPES[0]:
        for r in b.head(k).itertuples():
            stop = f", stop {px(r.dip_stop)}" if np.isfinite(r.dip_stop) else ""
            out.append(f"- {r.symbol}{tag(r)}: buy at {px(r.dip_buy)} ({r.dip_gap:+.1f}%), sell at {px(r.dip_sell)}{stop}"
                       f" | +{unit} {r.profit:,.0f} / {unit} {r.loss:,.0f}")
    else:
        for r in b.head(k).itertuples():
            how = "at the open" if r.qt_mode == "open" else f"above {px(r.qt_entry)}"
            out.append(f"- {r.symbol}{tag(r)} ({r.qt_setup.lower()}): buy {how} ~{px(r.qt_entry)}, sell {px(r.qt_target)} "
                       f"({r.qt_tp_pct:+.1f}%), stop {px(r.qt_stop)}; target first {r.qt_p:.0f}% of "
                       f"{int(r.qt_n)} past cases | +{unit} {r.profit:,.0f} / {unit} {r.loss:,.0f}")
    return out
