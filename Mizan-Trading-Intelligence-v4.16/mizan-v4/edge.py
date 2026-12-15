"""Pro signals: fewer, better-tested buy signals for every market (PSX, crypto, US stocks, gold).

v4.5 — TWO SYSTEMS, chosen per market by SYSTEM below:

* "trend" (crypto, incl. bStocks and gold on Binance): the rules that won the realistic walk-forward back-test on
  real Binance data (backtest.py, BACKTEST.md). PRO BUY = an active trend-family setup (mean reversion excluded:
  it lost money) + BTC regime RISK-ON + liquid. Exit: TREND RIDE (manage.py), no fixed target. Conviction only
  RANKS the signals (take the best 5). The other checks are still shown, as information: in the back-test, using
  them as hard gates made results WORSE out of sample (they rest on too few cases).
* "gates" (PSX): the v4.3 seven-gate system below with the v4.4 "protect profit" exit. Not yet back-tested on
  PSX here (no PSX data reachable); run `python backtest.py --market psx` on your computer to compare.

v4.3 seven-gate system:

The earlier planners (engine, Pro desk, day trade) each judge a symbol on its own. A professional desk adds the
checks that remove most bad trades. A symbol becomes a **PRO BUY** only when ALL seven gates pass:

1. **Setup active**: one of the 7 Pro setups fired on the last completed candle (or within 3 candles).
2. **Tested edge**: replaying that exact setup made money after costs. The symbol's own history is blended
   with the same setup on every other symbol of the same class (crypto / US stocks / gold / PSX), because one
   symbol alone rarely has enough cases (empirical-Bayes shrinkage: few own cases = trust the group more).
3. **Holds out of sample (walk-forward)**: the edge must also be positive on the LAST 30% of history, which the
   first 70% knew nothing about. Setups that only worked long ago are cut here.
4. **Market regime not risk-off**: BTC for crypto, the S&P 500 / Nasdaq token for US stocks, the gold token
   for gold, the KMI-30 basket for PSX. Long trades against a falling market fail far more often.
5. **Trends agree**: at least 2 of 3 timeframes up (4h or monthly, daily, weekly).
6. **Payoff**: with the managed exit (manage.py), past winners averaged at least as much as past losers, and
   T1 (a REALISTIC target, where ~60% of past trades got to) still pays at least 0.6R after costs.
7. **Liquid enough** to get in and out at the planned prices.

Each signal also gets a **conviction score 0-100** (edge 25, regime 15, trend agreement 15, relative strength 15,
volume 10, reward 10, timing 10, minus penalties) and an honest **tested hit rate with a 95% range**
(Wilson interval). Conviction ranks signals; it is NOT a win probability. The hit-rate range is the closest
thing to one, and it is a range on purpose.

No look-ahead: conditions use completed candles only and every trade is entered on the NEXT candle.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import manage
import markets
import pro

SYSTEM = {"crypto": "trend", "psx": "gates"}
EXIT_OF = {"trend": "trend", "gates": "protect"}
NO_BUY_SETUPS = {"trend": {"meanrev"}, "gates": set()}     # setups the system never buys
WEIGHTS = dict(edge=25, regime=15, mtf=15, rs=15, volume=10, reward=10, timing=10)   # sums to 100
OOS_SPLIT = 0.70            # walk-forward: first 70% = in-sample, last 30% = out-of-sample
MIN_OOS = 5                 # fewer own out-of-sample trades than this: use the class's pooled OOS result
PRIOR_K = 20                # shrinkage strength: own stats count n/(n+K), the class pool K/(n+K)
MIN_EFF_CASES = 20          # own + pooled cases needed before an edge counts
MIN_EDGE_R = 0.05           # blended average R a setup must beat (after costs)
MIN_RR = 0.6                # realistic T1 must still pay this many R after costs
MIN_PAYOFF = 1.0            # managed exit: average win / average loss
PRO_BUY = 65.0              # conviction needed (with all gates) for PRO BUY
WATCH = 50.0                # conviction for WATCH (with 5+ gates)
MIN_TURNOVER = {"psx": 5_000_000.0, "crypto": 1_000_000.0}     # 20-day average traded value per day
VERDICT_TONE = {"PRO BUY": "buy", "WATCH": "wait", "NO TRADE": ""}
GATE_NAMES = ("Setup active", "Tested edge", "Holds out of sample", "Market not risk-off", "Trends agree",
              "Payoff", "Liquid")


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else 0.0


def wilson(wins: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% range for a hit rate (works with fractional 'effective' counts)."""
    if n <= 0:
        return (np.nan, np.nan)
    p = wins / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half) * 100, min(1.0, mid + half) * 100)


def grade_for(q: float) -> str:
    for cut, g in ((80, "A+"), (70, "A"), (60, "B"), (50, "C")):
        if q >= cut:
            return g
    return "D"


# ----------------------------------------------------------------------------------------------------------
# Market regime
# ----------------------------------------------------------------------------------------------------------
def regime_frame(bench: pd.DataFrame | None) -> pd.DataFrame:
    """Per date: regime +1 RISK-ON / 0 NEUTRAL / -1 RISK-OFF from the benchmark's own trend.

    RISK-ON: above the 50-day average, the 50-day rising, and above the 200-day (or no 200-day yet).
    RISK-OFF: below the 50-day with the 50-day falling, or more than 20% under the 90-day high."""
    if bench is None or len(bench) < 30 or "close" not in bench:
        return pd.DataFrame(columns=["date", "regime"])
    b = bench[["date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    b = b.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    c = b.close.astype(float)
    e50 = c.ewm(span=50, adjust=False, min_periods=20).mean()
    e200 = c.ewm(span=200, adjust=False, min_periods=120).mean()
    up50 = e50 > e50.shift(5)
    dd = c / c.rolling(90, min_periods=20).max() - 1
    on = (c > e50) & up50 & ((c > e200) | e200.isna())
    off = ((c < e50) & ~up50) | (dd < -0.20)
    b["regime"] = np.where(on, 1, np.where(off, -1, 0))
    return b[["date", "regime"]]


REGIME_LABEL = {1: "RISK-ON", 0: "NEUTRAL", -1: "RISK-OFF"}


def regime_now(bench: pd.DataFrame | None, name: str = "") -> dict:
    rf = regime_frame(bench)
    if rf.empty:
        return dict(value=0, label="UNKNOWN", name=name, why="no benchmark data")
    v = int(rf.regime.iloc[-1])
    c = bench.close.astype(float)
    r20 = (c.iloc[-1] / c.iloc[-21] - 1) * 100 if len(c) > 21 else np.nan
    return dict(value=v, label=REGIME_LABEL[v], name=name,
                why=f"{name} {r20:+.1f}% in 20 days" if np.isfinite(r20) else name)


# ----------------------------------------------------------------------------------------------------------
# Trade-by-trade replay (same rules as pro.replay, but keeps every trade so it can be split and pooled)
# ----------------------------------------------------------------------------------------------------------
def trades(d: pd.DataFrame, key: str, cond: pd.Series, cost: float, hold: int,
           t1_r=None, slip: bool = True, exit_mode: str | None = None) -> pd.DataFrame:
    """Every trade of one setup, as it could REALLY have been traded (v4.5):

    * signal on a completed candle, order placed for the next one; a buy-stop stays valid
      manage.ENTRY_VALID_BARS candles, then it's cancelled;
    * stop-type fills (breakout buys, stop-losses, gaps) pay slippage (manage.slip_pct), a T1 limit order fills
      only if price trades through it, fees both ways (`cost`);
    * a candle that touches both the stop and T1 counts as the stop (daily candles can't tell which came first).

    t1_r=None: the old fixed exit (stop or T1 = 1.5R). t1_r=<number> or a function(signal bar) -> R: the MANAGED
    exit (manage.py). Pass a function to use only information known at that bar (walk-forward).
    exit_mode="trend": the v4.5 TREND RIDE exit (no target, break-even after +1.5R, 3-ATR trail, 60 days max).
    Columns: i (signal bar), date, r, outcome, bars, mfe (best gain in R before the stop), k (exit bar), oos."""
    entry, stop, t1, etype = pro._plan_arrays(d, key)
    lvl = pro.breakout_level(d, key)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    sig = cond.fillna(False).to_numpy(bool)
    dates = pd.to_datetime(d["date"]).dt.normalize().to_numpy()
    n = len(d)
    rows = []
    i, busy = 0, -1
    while i < n - 2:
        if not sig[i] or i <= busy or not np.isfinite(stop[i]) or stop[i] >= entry[i]:
            i += 1
            continue
        sp = manage.slip_pct(atr[i], c[i]) if slip else 0.0
        j = None
        if etype == "stop":
            for jj in range(i + 1, min(n, i + 1 + manage.ENTRY_VALID_BARS)):
                if h[jj] >= entry[i]:
                    j = jj
                    break
            if j is None:
                i += 1
                continue
            px_in = max(o[j], entry[i]) * (1 + sp)
        else:
            j = i + 1
            px_in = o[j] * (1 + sp / 3)               # market order at the open: small slippage
        sl = stop[i]
        risk = px_in - sl
        tp = px_in + (t1[i] - entry[i]) if etype == "stop" else t1[i]
        if risk <= 0 or tp <= px_in:
            i += 1
            continue
        mfe = manage.max_gain(h, l, o, j, n, px_in, sl, hold)
        if exit_mode == "trend":
            r_mult, res, k, _ = manage.simulate_trend(o, h, l, c, j, n, px_in, sl, atr[i], cost, slip=sp,
                                                      level=lvl[i] if lvl is not None else np.nan)
            rows.append((i, dates[i], float(r_mult), res, k - j + 1, mfe, k, j, px_in, sl, np.inf, sp))
            busy = k
            i = k + 1
            continue
        if t1_r is not None:
            tr_ = t1_r(i) if callable(t1_r) else t1_r
            r_mult, res, k, _ = manage.simulate(o, h, l, c, j, n, px_in, sl, px_in + tr_ * risk, hold, atr[i], cost,
                                                slip=sp)
            rows.append((i, dates[i], float(r_mult), res, k - j + 1, mfe, k, j, px_in, sl, px_in + tr_ * risk, sp))
            busy = k
            i = k + 1
            continue
        out_px, res, k = np.nan, "time", j
        for k in range(j, min(n, j + hold)):
            if k > j and o[k] <= sl:
                out_px, res = o[k] * (1 - sp), "stop"
                break
            if l[k] <= sl:
                out_px, res = sl * (1 - sp), "stop"
                break
            if h[k] >= tp * (1 + manage.THROUGH):
                out_px, res = (max(o[k], tp) if k > j else tp), "target"
                break
        if res == "time":
            out_px = c[k]
        r_mult = (out_px - px_in - cost * (px_in + out_px)) / (risk + cost * (px_in + sl))
        rows.append((i, dates[i], float(r_mult), res, k - j + 1, mfe, k, j, px_in, sl, tp, sp))
        busy = k
        i = k + 1
    tr = pd.DataFrame(rows, columns=["i", "date", "r", "outcome", "bars", "mfe", "k", "j", "px_in", "sl", "tp", "slip"])
    tr["oos"] = tr.i >= int(n * OOS_SPLIT)
    return tr


def walk_forward_t1(fixed: pd.DataFrame):
    """function(signal bar) -> realistic T1 (R) using only trades that had FINISHED before that bar."""
    if fixed is None or fixed.empty:
        return lambda i: manage.T1_DEFAULT_R
    k = fixed.k.to_numpy()
    mfe = fixed.mfe.to_numpy(float)

    def fn(i):
        return manage.realistic_t1_r(mfe[k < i])
    return fn


def summarize(tr: pd.DataFrame) -> dict:
    """n, win % (T1 before stop), average R, profit factor."""
    if tr is None or tr.empty:
        return dict(n=0, win=np.nan, avg_r=np.nan, pf=np.nan, wins=0, payoff=np.nan, mfe_med=np.nan)
    r = tr.r.to_numpy(float)
    wins = int((tr.outcome == "target").sum())
    g, lo = r[r > 0].sum(), -r[r <= 0].sum()
    aw = r[r > 0].mean() if (r > 0).any() else 0.0
    al = -r[r <= 0].mean() if (r <= 0).any() else np.nan
    return dict(n=len(r), win=wins / len(r) * 100, avg_r=float(r.mean()),
                pf=float(g / lo) if lo > 0 else (np.inf if g > 0 else np.nan), wins=wins,
                payoff=float(aw / al) if al and np.isfinite(al) and al > 0 else (np.inf if aw > 0 else np.nan),
                mfe_med=float(tr.mfe.median()) if "mfe" in tr else np.nan)


def build_prior(pool: dict) -> dict:
    """pool: {(cls, key): [trade frames]} -> {(cls, key): {"all": stats, "oos": stats}}."""
    out = {}
    for k, frames in pool.items():
        frames = [f for f in frames if f is not None and len(f)]
        if not frames:
            continue
        allt = pd.concat(frames, ignore_index=True)
        out[k] = {"all": summarize(allt), "oos": summarize(allt[allt.oos])}
    return out


def blend(own: dict, prior: dict | None, k: float = PRIOR_K) -> dict:
    """Shrink the symbol's own stats toward the class pool. Returns avg_r, win, eff_n, wins."""
    n = own.get("n", 0) or 0
    pn = (prior or {}).get("n", 0) or 0
    if n == 0 and pn == 0:
        return dict(avg_r=np.nan, win=np.nan, eff_n=0.0, wins=0.0)
    w_own = n / (n + k) if pn else 1.0
    a_own = own["avg_r"] if n else 0.0
    a_pr = prior["avg_r"] if pn else 0.0
    h_own = own["win"] if n else 0.0
    h_pr = prior["win"] if pn else 0.0
    avg_r = w_own * a_own + (1 - w_own) * a_pr
    win = w_own * h_own + (1 - w_own) * h_pr
    eff_n = n + (min(pn, 4 * k) * (1 - w_own) if pn else 0.0)
    return dict(avg_r=float(avg_r), win=float(win), eff_n=float(eff_n), wins=float(win / 100 * eff_n))


# ----------------------------------------------------------------------------------------------------------
# Multi-timeframe trend and relative strength
# ----------------------------------------------------------------------------------------------------------
def _trend_of(close: pd.Series) -> int:
    c = close.dropna().astype(float)
    if len(c) < 25:
        return 0
    e21 = c.ewm(span=21, adjust=False).mean()
    e50 = c.ewm(span=min(50, max(10, len(c) // 2)), adjust=False).mean()
    if c.iloc[-1] > e50.iloc[-1] and e21.iloc[-1] > e50.iloc[-1]:
        return 1
    if c.iloc[-1] < e50.iloc[-1] and e21.iloc[-1] < e50.iloc[-1]:
        return -1
    return 0


def mtf(d: pd.DataFrame, bars4h: pd.DataFrame | None = None) -> list[tuple[str, int]]:
    """[(timeframe, +1/0/-1)]: 4h (crypto) or monthly (PSX/no 4h), daily, weekly."""
    s = d.set_index(pd.to_datetime(d["date"]))["close"].astype(float)
    out = []
    if bars4h is not None and len(bars4h) >= 60:
        out.append(("4h", _trend_of(bars4h.close)))
    else:
        out.append(("Monthly", _trend_of(s.resample("ME").last()) if len(s) > 500 else 0))
    out.append(("Daily", _trend_of(s)))
    wk = s.resample("W").last()
    # weekly: above a rising 10-week average
    if len(wk) >= 14:
        m10 = wk.rolling(10).mean()
        out.append(("Weekly", 1 if wk.iloc[-1] > m10.iloc[-1] and m10.iloc[-1] >= m10.iloc[-3]
                    else -1 if wk.iloc[-1] < m10.iloc[-1] and m10.iloc[-1] < m10.iloc[-3] else 0))
    else:
        out.append(("Weekly", 0))
    return out


def excess_return(d: pd.DataFrame, bench: pd.DataFrame | None, bars: int = 63) -> float:
    """% return over `bars` days minus the benchmark's (relative strength)."""
    c = d.close.astype(float)
    if len(c) <= bars:
        bars = max(5, len(c) - 1)
    own = (c.iloc[-1] / c.iloc[-1 - bars] - 1) * 100
    if bench is None or len(bench) <= bars:
        return float(own)
    b = bench.close.astype(float)
    return float(own - (b.iloc[-1] / b.iloc[-1 - bars] - 1) * 100)


# ----------------------------------------------------------------------------------------------------------
# One symbol
# ----------------------------------------------------------------------------------------------------------
@dataclass
class Signal:
    symbol: str
    cls: str
    market: str
    date: str
    price: float
    chg: float
    setup: str = ""
    key: str = ""
    family: str = ""
    status: str = "OFF"
    entry: float = np.nan
    stop: float = np.nan
    t1: float = np.nan
    t2: float = np.nan
    rr1: float = np.nan
    risk_pct: float = np.nan
    hold: int = 0
    exit_rule: str = ""
    t1_r: float = manage.T1_DEFAULT_R               # realistic T1 in R (from past max gains)
    fixed: dict = field(default_factory=dict)        # same setup with the OLD fixed 1.5R exit, for comparison
    own: dict = field(default_factory=dict)          # own replay (managed exit), all history
    own_oos: dict = field(default_factory=dict)      # own replay, last 30% only
    same_regime: dict = field(default_factory=dict)  # own trades taken in today's market regime
    edge: dict = field(default_factory=dict)         # blended with the class pool
    oos_used: dict = field(default_factory=dict)
    oos_from: str = "own"
    regime: int = 0
    regime_label: str = "UNKNOWN"
    tf: list = field(default_factory=list)
    rs: float = np.nan
    rs_pct: float = np.nan
    vol_checks: list = field(default_factory=list)
    turnover: float = np.nan
    rsi: float = np.nan
    ext_atr: float = np.nan
    atr: float = np.nan
    system: str = "gates"
    gates: list = field(default_factory=list)        # [(name, ok, detail)]: must ALL pass for PRO BUY
    checks: list = field(default_factory=list)       # [(name, ok, detail)]: shown, but don't block (trend system)
    parts: dict = field(default_factory=dict)
    penalties: list = field(default_factory=list)
    conviction: float = 0.0
    grade: str = "D"
    verdict: str = "NO TRADE"
    win_lo: float = np.nan
    win_hi: float = np.nan
    notes: list = field(default_factory=list)
    trades_by_key: dict = field(default_factory=dict, repr=False)

    def row(self) -> dict:
        tf = " ".join(f"{n[0]}{'▲' if v > 0 else '▼' if v < 0 else '–'}" for n, v in self.tf)
        return dict(symbol=self.symbol, cls=self.cls, verdict=self.verdict, conviction=round(self.conviction, 1),
                    grade=self.grade, setup=self.setup, status=self.status, price=self.price, chg=self.chg,
                    entry=self.entry, stop=self.stop, t1=self.t1, t2=self.t2, rr1=self.rr1,
                    risk_pct=self.risk_pct, win=self.edge.get("win", np.nan), win_lo=self.win_lo,
                    win_hi=self.win_hi, avg_r=self.edge.get("avg_r", np.nan), eff_n=self.edge.get("eff_n", 0),
                    own_n=self.own.get("n", 0), oos_r=self.oos_used.get("avg_r", np.nan),
                    oos_n=self.oos_used.get("n", 0), regime=self.regime_label, trends=tf, rs=self.rs,
                    rs_pct=self.rs_pct, gates_ok=sum(1 for g in self.gates if g[1]), date=self.date,
                    hold=self.hold, key=self.key, atr=self.atr, t1_r=self.t1_r, fixed_r=self.fixed.get("avg_r", np.nan),
                    payoff=self.own.get("payoff", np.nan), mfe_med=self.own.get("mfe_med", np.nan),
                    system=self.system, exit=EXIT_OF.get(self.system, "protect"))


def evaluate(raw: pd.DataFrame, symbol: str, cls: str, market: str = "crypto", cost: float = 0.0015,
             bench: pd.DataFrame | None = None, bars4h: pd.DataFrame | None = None) -> Signal | None:
    """Analyse one symbol on daily candles. Call `score()` afterwards (with the class pool) for the verdict."""
    if raw is None or len(raw) < pro.MIN_BARS:
        return None
    d = pro.compute(raw)
    if len(d) < pro.MIN_BARS:
        return None
    r = d.iloc[-1]
    hold = pro.HOLD_BARS.get(market, 15)
    conds = pro._conditions(d)
    sets = pro.setups(d, market, cost)
    rf = regime_frame(bench)
    reg_map = dict(zip(rf.date, rf.regime)) if len(rf) else {}
    sig = Signal(symbol=symbol, cls=cls, market=market, date=str(pd.Timestamp(r.date).date()),
                 price=_f(r.close), chg=_f(r.chg_pct))
    # trades for every setup (used for the class pool), and today's best active setup
    system = SYSTEM.get(market, "gates")
    sig.system = system
    t1rs, fixed = {}, {}
    for key, cond in conds.items():
        hk = hold if key != "meanrev" else min(hold, 6)
        try:
            fx = trades(d, key, cond, cost, hk)                       # old fixed exit: also gives max gains
            t1rs[key] = manage.realistic_t1_r(fx.mfe)               # for TODAY's plan: all of it is the past
            fixed[key] = summarize(fx)
            if system == "trend":
                sig.trades_by_key[key] = trades(d, key, cond, cost, hk, exit_mode="trend")
            else:
                sig.trades_by_key[key] = trades(d, key, cond, cost, hk, t1_r=walk_forward_t1(fx))   # no look-ahead
        except Exception:
            sig.trades_by_key[key] = pd.DataFrame(columns=["i", "date", "r", "outcome", "bars", "mfe", "oos"])
    live = [s for s in sets if s.status in ("ACTIVE", "RECENT") and np.isfinite(s.rr1)
            and s.key not in NO_BUY_SETUPS.get(system, set())]
    best = None
    if live:
        def own_r(s):
            t = summarize(sig.trades_by_key.get(s.key))
            return (s.status == "ACTIVE", _f(t["avg_r"], -1) * t["n"] / (t["n"] + 10), s.rr1)
        best = max(live, key=own_r)
    if best is not None:
        tr = sig.trades_by_key.get(best.key, pd.DataFrame())
        sig.setup, sig.key, sig.family, sig.status = best.name, best.key, best.family, best.status
        sig.entry, sig.stop, sig.t1, sig.t2 = best.entry, best.stop, best.t1, best.t2
        sig.risk_pct, sig.hold = best.risk_pct, best.hold_bars
        # realistic T1 (where past trades of this setup actually got to), managed exit for the rest
        sig.t1_r, sig.fixed = t1rs.get(best.key, manage.T1_DEFAULT_R), fixed.get(best.key, {})
        risk = best.entry - best.stop
        if system == "trend":                   # no target: T1 = where the stop goes to break-even
            sig.t1_r = manage.TRAIL_BE_R
            sig.hold = manage.TRAIL_HOLD
        sig.t1 = best.entry + sig.t1_r * risk
        sig.t2 = max(best.t2, best.entry + 2 * risk) if np.isfinite(best.t2) else best.entry + 2 * risk
        sig.rr1 = ((sig.t1 - best.entry - cost * (best.entry + sig.t1)) / (risk + cost * (best.entry + best.stop))
                   if risk > 0 else np.nan)
        if system == "trend":
            sig.t2 = best.entry + 3 * risk
            sig.exit_rule = (f"Trend ride: no target. Stop {best.stop:.6g}; at T1 (+{manage.TRAIL_BE_R:g}R on a close) "
                             f"move it to break-even, then trail {manage.TRAIL_K:g} ATR under the highest close; out "
                             f"after {manage.TRAIL_HOLD} days at most. T2 (+3R) is just a typical good win.")
        else:
            sig.exit_rule = (f"Sell half at T1 (+{sig.t1_r:.1f}R, reached by ~60% of past trades); then stop to "
                         f"break-even, never give back over half the best gain, trail the rest "
                         f"{manage.TRAIL_ATR} ATR under the high; T2 is a stretch goal.")
        sig.own, sig.own_oos = summarize(tr), summarize(tr[tr.oos] if len(tr) else tr)
        if len(tr) and reg_map:
            cur = int(rf.regime.iloc[-1])
            same = tr[[reg_map.get(pd.Timestamp(x), 0) == cur for x in tr.date]]
            sig.same_regime = summarize(same)
    reg = regime_now(bench)
    sig.regime, sig.regime_label = reg["value"], reg["label"]
    sig.tf = mtf(d, bars4h)
    sig.rs = excess_return(d, bench)
    sig.vol_checks = [("Money flowing in (CMF > 0)", _f(r.cmf) > 0),
                      ("OBV above its average", _f(r.obv) > _f(r.obv_ema)),
                      ("Volume above normal", _f(r.rvol) >= 1.2)]
    sig.turnover = _f(d.traded_value.tail(20).mean()) if "traded_value" in d else np.nan
    sig.rsi = _f(r.get("rsi14", np.nan))
    sig.ext_atr = (_f(r.close) - _f(r.ema21)) / _f(r.atr) if _f(r.atr) > 0 else np.nan
    sig.atr = _f(r.atr)
    return sig


def score(sig: Signal, prior: dict | None = None, rs_pct: float | None = None) -> Signal:
    """Gates, conviction, grade and verdict. `prior` = build_prior(...) for the class; `rs_pct` = 0-100 rank of
    this symbol's relative strength among the scanned list (falls back to its excess return)."""
    pk = (prior or {}).get((sig.cls, sig.key), {}) if sig.key else {}
    sig.edge = blend(sig.own, pk.get("all"))
    if sig.own_oos.get("n", 0) >= MIN_OOS or not pk.get("oos", {}).get("n"):
        sig.oos_used, sig.oos_from = sig.own_oos, "own"
    else:
        sig.oos_used, sig.oos_from = pk["oos"], f"all {sig.cls.lower()}"
    if sig.edge["eff_n"] > 0 and np.isfinite(sig.edge["win"]):
        sig.win_lo, sig.win_hi = wilson(sig.edge["wins"], sig.edge["eff_n"])
    sig.rs_pct = rs_pct if rs_pct is not None and np.isfinite(rs_pct) else np.nan

    ups = sum(1 for _, v in sig.tf if v > 0)
    downs = sum(1 for _, v in sig.tf if v < 0)
    avg_r, eff_n = _f(sig.edge.get("avg_r")), sig.edge.get("eff_n", 0)
    oos_r, oos_n = _f(sig.oos_used.get("avg_r")), sig.oos_used.get("n", 0)
    own_p = sig.own.get("payoff", np.nan)
    pool_p = (pk.get("all") or {}).get("payoff", np.nan)
    payoff = own_p if sig.own.get("n", 0) >= 10 or not np.isfinite(_f(pool_p)) else pool_p
    liquid_min = MIN_TURNOVER.get(sig.market, 1e6) * (0.1 if sig.cls in (markets.STOCK, markets.GOLD) else 1)
    liquid = not np.isfinite(sig.turnover) or sig.turnover >= liquid_min
    sig.gates = [
        ("Setup active", sig.status in ("ACTIVE", "RECENT"),
         f"{sig.setup} ({sig.status.lower()})" if sig.setup else "no setup has fired"),
        ("Tested edge", np.isfinite(avg_r) and avg_r > MIN_EDGE_R and eff_n >= MIN_EFF_CASES,
         f"{avg_r:+.2f}R average on {eff_n:.0f} effective cases" if np.isfinite(avg_r) else "never tested"),
        ("Holds out of sample", oos_n >= MIN_OOS and np.isfinite(oos_r) and oos_r > 0,
         f"{oos_r:+.2f}R on the last 30% ({oos_n} trades, {sig.oos_from})" if oos_n else "no recent trades"),
        ("Market not risk-off", sig.regime >= 0, sig.regime_label.lower()),
        ("Trends agree", ups >= 2 and downs == 0, f"{ups} of {len(sig.tf)} timeframes up"),
        ("Payoff", np.isfinite(sig.rr1) and sig.rr1 >= MIN_RR and np.isfinite(payoff) and payoff >= MIN_PAYOFF,
         (f"wins {payoff:.2f}× the losses, T1 {sig.rr1:.2f}R after costs" if np.isfinite(payoff)
          else f"T1 {_f(sig.rr1, 0):.2f}R, payoff untested")),
        ("Liquid", liquid, f"{sig.turnover / 1e6:,.1f}M a day" if np.isfinite(sig.turnover) else "unknown"),
    ]
    if sig.system == "trend":
        # v4.5: only these three block a PRO BUY (what won the walk-forward back-test); the rest is information
        sig.checks = [g for g in sig.gates if g[0] not in ("Setup active", "Liquid", "Market not risk-off")]
        sig.gates = [
            ("Setup active", sig.status in ("ACTIVE", "RECENT") and sig.key not in NO_BUY_SETUPS["trend"],
             f"{sig.setup} ({sig.status.lower()})" if sig.setup else "no trend setup has fired"),
            ("Market risk-on", sig.regime >= 1, sig.regime_label.lower()),
            ("Liquid", liquid, f"{sig.turnover / 1e6:,.1f}M a day" if np.isfinite(sig.turnover) else "unknown"),
        ]
    rs_part = sig.rs_pct / 100 if np.isfinite(sig.rs_pct) else _clip01(0.5 + _f(sig.rs, 0) / 40)
    sig.parts = dict(
        edge=_clip01((avg_r + 0.2) / 0.7) * _clip01(eff_n / MIN_EFF_CASES) * (0.4 if oos_n >= MIN_OOS and oos_r < 0
                                                                                  else 1.0) if np.isfinite(avg_r) else 0.0,
        regime={1: 1.0, 0: 0.55, -1: 0.1}.get(sig.regime, 0.4),
        mtf=ups / max(1, len(sig.tf)),
        rs=rs_part,
        volume=sum(1 for _, ok in sig.vol_checks if ok) / max(1, len(sig.vol_checks)),
        reward=_clip01((_f(payoff, 0) - 0.8) / 1.2),
        timing={"ACTIVE": 1.0, "RECENT": 0.6}.get(sig.status, 0.0),
    )
    pen = []
    if _f(sig.rsi) >= 75:
        pen.append((f"RSI {sig.rsi:.0f}: overbought", 8))
    if _f(sig.ext_atr) > 3:
        pen.append((f"{sig.ext_atr:.1f} ATR above the 21 EMA: stretched", 8))
    if not liquid:
        pen.append(("thin trading", 10))
    if _f(sig.risk_pct) > 12:
        pen.append((f"stop {sig.risk_pct:.0f}% away: size very small", 5))
    if sig.symbol in markets.LEVERAGED_ETF:
        pen.append(("leveraged ETF token: decays, swings 2-3×", 10))
    sr = sig.same_regime
    if sr.get("n", 0) >= 5 and _f(sr.get("avg_r")) < 0:
        pen.append((f"lost {sr['avg_r']:+.2f}R in this kind of market before ({sr['n']} trades)", 6))
    sig.penalties = pen
    q = sum(WEIGHTS[k] * v for k, v in sig.parts.items()) - sum(p for _, p in pen)
    sig.conviction = float(max(0.0, min(100.0, q)))
    sig.grade = grade_for(sig.conviction)
    n_ok = sum(1 for g in sig.gates if g[1])
    if sig.system == "trend":
        g = {n: ok for n, ok, _ in sig.gates}
        if n_ok == len(sig.gates):
            sig.verdict = "PRO BUY"
        elif g["Setup active"] and g["Liquid"] and sig.regime == 0:
            sig.verdict = "WATCH"                # good setup, market only neutral: wait for risk-on
        else:
            sig.verdict = "NO TRADE"
    elif n_ok == len(sig.gates) and sig.conviction >= PRO_BUY:
        sig.verdict = "PRO BUY"
    elif sig.gates[0][1] and n_ok >= 5 and sig.conviction >= WATCH:
        sig.verdict = "WATCH"
    else:
        sig.verdict = "NO TRADE"
    notes = []
    if sig.cls == markets.STOCK:
        us = markets.us_session()
        if not us["open"]:
            notes.append(us["note"])
    sig.notes = notes
    return sig


def rank(signals: list[Signal]) -> pd.DataFrame:
    """Pool the trades by class, score every signal, rank by verdict then conviction."""
    sigs = [s for s in signals if s is not None]
    if not sigs:
        return pd.DataFrame()
    pool: dict = {}
    for s in sigs:
        for k, tr in s.trades_by_key.items():
            pool.setdefault((s.cls, k), []).append(tr)
    prior = build_prior(pool)
    by_cls: dict = {}
    for s in sigs:
        by_cls.setdefault(s.cls, []).append(s)
    for grp in by_cls.values():
        rs = pd.Series([_f(s.rs) for s in grp]).rank(pct=True) * 100
        for s, p in zip(grp, rs):
            score(s, prior, p if len(grp) >= 5 else None)
    df = pd.DataFrame([s.row() for s in sigs])
    df["_obj"] = sigs
    order = {"PRO BUY": 0, "WATCH": 1, "NO TRADE": 2}
    df["_o"] = df.verdict.map(order)
    df = df.sort_values(["_o", "conviction"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    df.attrs["prior"] = prior
    return df


def position_size(account: float, risk_pct: float, entry: float, stop: float, max_pos_pct: float = 25.0) -> dict:
    """Units so that hitting the stop loses `risk_pct`% of the account, capped at `max_pos_pct`% of it."""
    if not (account > 0 and entry > stop > 0):
        return dict(qty=0.0, cost=0.0, risk=0.0)
    qty = account * risk_pct / 100 / (entry - stop)
    qty = min(qty, account * max_pos_pct / 100 / entry)
    return dict(qty=qty, cost=qty * entry, risk=qty * (entry - stop))


# ----------------------------------------------------------------------------------------------------------
# Background desk: scans a list in a thread so the page never waits
# ----------------------------------------------------------------------------------------------------------
class Desk:
    """Scans `items` [(symbol, cls)] with evaluate(), then rank(). One per (market, list) for the server."""

    def __init__(self, key: str, daily_fn, bench_fn, bars4h_fn=None, market: str = "crypto",
                 cost: float = 0.0015, every: float = 900.0, workers: int = 4):
        self.key, self.daily_fn, self.bench_fn, self.bars4h_fn = key, daily_fn, bench_fn, bars4h_fn
        self.market, self.cost, self.every, self.workers = market, cost, every, workers
        self.items: list = []
        self.table = pd.DataFrame()
        self.regimes: dict = {}
        self.at = 0.0
        self.took = np.nan
        self.progress = (0, 0)
        self.err = ""
        self.failed: dict = {}
        self.lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        self.seen = time.time()
        self.on_done = None

    @property
    def running(self) -> bool:
        return self.progress[1] > 0 and self.progress[0] < self.progress[1]

    def set_items(self, items: list) -> None:
        items = list(dict.fromkeys(items))
        if items != self.items:
            self.items = items
            self._wake.set()

    def poke(self) -> None:
        self._wake.set()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"mizan-desk-{self.key}")
        self._thread.start()

    def run_once(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        items = list(self.items)
        self.progress = (0, len(items))
        benches, regimes = {}, {}
        for cls in sorted({c for _, c in items}):
            b, name = None, ""
            try:
                b, name = self.bench_fn(cls)
            except Exception:
                pass
            benches[cls] = b
            regimes[cls] = regime_now(b, name)
        out, failed = [], {}
        done = [0]

        def one(it):
            sym, cls = it
            try:
                raw = self.daily_fn(sym)
                s = evaluate(raw, sym, cls, self.market, self.cost, benches.get(cls))
                if s is not None and s.status in ("ACTIVE", "RECENT") and self.bars4h_fn is not None:
                    try:
                        s.tf = mtf(pro.compute(raw), self.bars4h_fn(sym))
                    except Exception:
                        pass
                return s, ""
            except Exception as e:
                return None, f"{type(e).__name__}: {str(e)[:80]}"
            finally:
                done[0] += 1
                self.progress = (done[0], len(items))

        with ThreadPoolExecutor(self.workers) as ex:
            for (sym, _), (s, err) in zip(items, ex.map(one, items)):
                if s is not None:
                    out.append(s)
                elif err:
                    failed[sym] = err
        table = rank(out)
        with self.lock:
            self.table, self.regimes, self.failed = table, regimes, failed
            self.at, self.took = time.time(), time.time() - t0
            self.progress = (len(items), len(items))
        if self.on_done is not None and not table.empty:
            try:
                self.on_done(table)
            except Exception as e:
                self.err = f"after-scan step failed: {type(e).__name__}"

    def _loop(self) -> None:
        while True:
            if self.items and time.time() - self.seen < 3600:
                try:
                    self.err = ""
                    self.run_once()
                except Exception as e:
                    self.err = f"{type(e).__name__}: {str(e)[:120]}"
                    self.progress = (0, 0)
            self._wake.wait(self.every)
            self._wake.clear()


_DESKS: dict = {}
_DL = threading.Lock()


def desk(key: str, **kw) -> Desk:
    with _DL:
        d = _DESKS.get(key)
        if d is None:
            d = _DESKS[key] = Desk(key, **kw)
            d.start()
        d.seen = time.time()
        return d
