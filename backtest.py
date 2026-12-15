"""Realistic walk-forward back-test of the WHOLE Pro-signal system (v4.5).

Single-setup replays (pro.replay, edge.trades) answer "did this setup make money on this symbol?". This answers
the question that matters: "if I had followed the app's signals every day, with a real account, what would
have happened?"

Realism rules
* Walk-forward: on each past day every gate is judged ONLY with what was known that day: setup statistics from
  trades that had already FINISHED, the realistic T1 from earlier trades' best gains, the market regime, trends
  of completed weeks/months, relative-strength rank across the list that day.
* Orders: signal on a completed daily candle; buy-stop entries valid 2 candles; slippage on every stop-type fill
  (manage.slip_pct); T1 limit orders need price to trade through; fees both ways (0.1% Binance, 0.2% PSX).
* Same-day stop and target: with HOURLY candles the real order is used; without them the stop is assumed first.
* Account: 10,000 start, 1% of equity risked per trade, max 25% of equity per position, max 5 open positions,
  one per symbol, cash only (no leverage). Daily mark-to-market equity, so drawdowns are real.
* Train / test split: rules are compared on the TRAIN years; the TEST years are reported separately and were
  never used to choose anything. Judge a strategy by its TEST column.

Limits: daily data only for regime/trend (the live app also uses 4h candles); symbols that were delisted are
missing (survivorship bias: results look somewhat better than reality); funding, taxes and outages ignored.

Run it on your own computer (it downloads the data):
    python backtest.py --market crypto --list MAJOR --years 8
    python backtest.py --market crypto --list BINANCE_ALL --max 60 --years 5
    python backtest.py --market psx --list KMI30 --years 8
or on saved files (SYMBOL_1d.parquet / .csv, optional SYMBOL_1h.*):
    python backtest.py --folder realdata --bench BTC
Fake-breakout / win-rate switches (compare against a run without them):
    python backtest.py --market psx --list KMI30 --fail-exit 3
    python backtest.py --market psx --list KMI30 --confirm --quality --no-chase 3 --partial 2
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import edge
import manage
import markets
import pro

FEE = {"crypto": 0.001, "psx": 0.002}
TRAIN_END = "2023-12-31"
START_EQUITY = 10_000.0


@dataclass
class Policy:
    """How the back-tested trader behaves."""
    name: str
    verdicts: tuple = ("PRO BUY",)          # which signals are taken ("ANY" = every setup trigger)
    exit: str = "managed"                   # "managed" (manage.py) or "fixed" (stop or 1.5R target)
    risk_pct: float = 1.0
    max_open: int = 5
    max_pos_pct: float = 25.0
    setups: tuple | None = None             # only these setups (None = all 7)
    regime_min: int = -1                    # extra: only when the regime is at least this (+1 risk-on)
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------
def _read(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    if getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_convert("UTC").dt.tz_localize(None)
    return df.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def load_folder(folder: str) -> dict:
    """{symbol: {"daily": df, "hourly": df|None}} from SYMBOL_1d.(parquet|csv) [+ SYMBOL_1h.*]."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*_1d.*"))):
        sym = os.path.basename(f).split("_1d.")[0].upper()
        hp = [x for x in glob.glob(os.path.join(folder, f"{sym}_1h.*"))]
        out[sym] = dict(daily=_read(f), hourly=_read(hp[0]) if hp else None)
    return out


def load_live(market: str, symbols: list[str], years: int) -> dict:
    import data
    out = {}
    for s in symbols:
        try:
            raw = data.crypto_history(s, years) if market == "crypto" else data.psx_history(s, years)
            out[s] = dict(daily=raw.reset_index(drop=True), hourly=None)
        except Exception as e:
            print(f"  skip {s}: {type(e).__name__}", file=sys.stderr)
    return out


def _hourly_by_day(hourly: pd.DataFrame | None) -> dict:
    if hourly is None or hourly.empty:
        return {}
    h = hourly.copy()
    h["day"] = h["date"].dt.normalize()
    return {d: g[["open", "high", "low", "close"]].to_numpy(float) for d, g in h.groupby("day")}


# ---------------------------------------------------------------------------------------------------------
# Point-in-time features
# ---------------------------------------------------------------------------------------------------------
def _trend_series(close: pd.Series) -> pd.Series:
    """+1/-1/0 per bar, same rule as edge._trend_of, computed causally."""
    e21 = close.ewm(span=21, adjust=False).mean()
    e50 = close.ewm(span=50, adjust=False).mean()
    up = (close > e50) & (e21 > e50)
    dn = (close < e50) & (e21 < e50)
    out = pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=close.index)
    out[close.expanding().count() < 25] = 0
    return out


def _completed(period_series: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Map each day to the value of the last COMPLETED period (week/month) before it."""
    s = period_series.copy()
    s.index = s.index + pd.Timedelta(days=1)          # a period's value is known the day after it closes
    return s.reindex(days, method="ffill").fillna(0).to_numpy()


def features(d: pd.DataFrame, bench: pd.DataFrame | None) -> pd.DataFrame:
    """Per-bar gate inputs known at that bar's close."""
    days = pd.to_datetime(d["date"]).dt.normalize()
    c = d.close.astype(float).set_axis(days)
    f = pd.DataFrame(index=d.index)
    f["daily"] = _trend_series(c).to_numpy()
    wk = c.resample("W").last()
    m10 = wk.rolling(10).mean()
    wk_t = pd.Series(np.where((wk > m10) & (m10 >= m10.shift(2)), 1,
                              np.where((wk < m10) & (m10 < m10.shift(2)), -1, 0)), index=wk.index)
    f["weekly"] = _completed(wk_t, pd.DatetimeIndex(days))
    mo = c.resample("ME").last()
    f["monthly"] = _completed(_trend_series(mo) if len(mo) >= 25 else mo * 0, pd.DatetimeIndex(days))
    if bench is not None and len(bench):
        rf = edge.regime_frame(bench)
        reg = rf.set_index("date").regime.reindex(pd.DatetimeIndex(days), method="ffill").fillna(0)
        f["regime"] = reg.to_numpy().astype(int)
        b = bench.assign(date=pd.to_datetime(bench.date).dt.normalize()).drop_duplicates("date").set_index("date")
        bc = b.close.astype(float).reindex(pd.DatetimeIndex(days), method="ffill")
        f["rs"] = ((c / c.shift(63) - 1) - (bc / bc.shift(63) - 1)).to_numpy() * 100
    else:
        f["regime"] = 0
        f["rs"] = (c / c.shift(63) - 1).to_numpy() * 100
    f["cmf_ok"] = (d.cmf > 0).to_numpy()
    f["obv_ok"] = (d.obv > d.obv_ema).to_numpy()
    f["rvol_ok"] = (d.rvol >= 1.2).to_numpy()
    f["rsi"] = d.rsi14.to_numpy()
    f["ext"] = ((d.close - d.ema21) / d.atr).to_numpy()
    f["turnover"] = d.traded_value.rolling(20, min_periods=5).mean().to_numpy() if "traded_value" in d else np.nan
    f["atr"] = d.atr.to_numpy()
    f["date"] = days.to_numpy()
    return f


# ---------------------------------------------------------------------------------------------------------
# Exit path with optional hourly resolution
# ---------------------------------------------------------------------------------------------------------
TRAIL_HOLD = manage.TRAIL_HOLD   # "trail" exit = manage.py TREND RIDE (copied here so tests can vary them)
TRAIL_BE_R = manage.TRAIL_BE_R
TRAIL_K = manage.TRAIL_K


def path(o, h, l, c, days, hours: dict, j, px_in, sl, tp1, hold, atr, cost, slip, managed,
         entry_trigger: float | None = None, level: float = np.nan) -> dict:
    """Simulate one trade day by day. Inside a day, hourly candles (when available) decide whether the stop or
    T1 came first; otherwise the stop is assumed first. Managed stops move at the day's close.
    Returns r (after fees and slippage), outcome, exit bar, t1 bar, and `events` [(bar, share sold, price)]."""
    n = len(c)
    risk0 = px_in - sl
    trail = managed == "trail"
    part_share = manage.PART
    if trail:                                   # no target: the whole position rides the trend
        tp1, managed, hold = np.inf, False, TRAIL_HOLD
        if manage.PARTIAL_R > 0:                # v4.6 option: bank a share at +PARTIAL_R, the rest rides
            tp1, managed, part_share = px_in + manage.PARTIAL_R * risk0, "partial", manage.PARTIAL_SHARE
    stop, left, took, hi = sl, 1.0, False, px_in
    hi_c = px_in
    events = []
    k = j
    finished = False
    fail_next = False
    for k in range(j, min(n, j + hold)):
        if fail_next:                           # v4.6: closed back inside the old range -> out at this open
            events.append((k, left, o[k] * (1 - slip)))
            left, finished = 0.0, True
            break
        hb = hours.get(days[k])
        if hb is not None and len(hb):
            bars_ = hb
            start = 0
            if k == j and entry_trigger is not None:            # trade begins in the hour the buy-stop filled
                idx = np.nonzero(hb[:, 1] >= entry_trigger)[0]
                start = int(idx[0]) + 1 if len(idx) else len(hb)
                if len(idx) and hb[idx[0], 3] <= stop:          # the fill hour closed under the stop
                    events.append((k, left, stop * (1 - slip)))
                    left, finished = 0.0, True
                    break
            for (ho, hh, hl, hc) in bars_[start:]:
                if ho <= stop:
                    events.append((k, left, ho * (1 - slip)))
                    left, finished = 0.0, True
                    break
                if hl <= stop:
                    events.append((k, left, stop * (1 - slip)))
                    left, finished = 0.0, True
                    break
                if not took and hh >= tp1 * (1 + manage.THROUGH):
                    if managed:
                        events.append((k, part_share, tp1))
                        left -= part_share
                        took = True
                    else:
                        events.append((k, left, tp1))
                        left, finished = 0.0, True
                        break
            if finished:
                break
        else:
            if k > j and o[k] <= stop:
                events.append((k, left, o[k] * (1 - slip)))
                left, finished = 0.0, True
                break
            if l[k] <= stop:
                events.append((k, left, stop * (1 - slip)))
                left, finished = 0.0, True
                break
            if not took and h[k] >= tp1 * (1 + manage.THROUGH):
                if managed:
                    events.append((k, part_share, tp1))
                    left -= part_share
                    took = True
                else:
                    events.append((k, left, tp1))
                    left, finished = 0.0, True
                    break
        if trail and manage.FAIL_EXIT_BARS and np.isfinite(level) and k < j + manage.FAIL_EXIT_BARS \
                and c[k] < level:
            fail_next = True
        if trail:
            hi_c = max(hi_c, c[k])
            new = stop
            if (hi_c - px_in) / risk0 >= TRAIL_BE_R:
                new = max(new, px_in * (1 + 2 * cost))
            if np.isfinite(atr) and atr > 0:
                new = max(new, hi_c - TRAIL_K * atr)
            stop = min(new, c[k]) if new > c[k] else new
        if managed is True:
            hi = max(hi, h[k])
            g = (hi - px_in) / risk0
            new = stop
            if took or g >= manage.BE_AT_R:
                new = max(new, px_in * (1 + 2 * cost))
            if g >= manage.LOCK_AT_R:
                new = max(new, px_in + manage.LOCK_KEEP * (hi - px_in))
            if took and np.isfinite(atr) and atr > 0:
                new = max(new, hi - manage.TRAIL_ATR * atr)
            stop = min(new, c[k]) if new > c[k] else new
    if left > 1e-9:
        events.append((k, left, c[k]))
    gross = sum(sh * (px - px_in) for _, sh, px in events)
    fees = cost * (px_in + sum(sh * px for _, sh, px in events))
    r = (gross - fees) / risk0
    t1k = next((e[0] for e in events if took and e[2] == tp1), None)
    outcome = ("trail" if trail and r > 0 else "stop" if trail else None) or ("target" if took or (not managed and events and events[-1][2] == tp1) else (
        "stop" if r < 0 and any(px <= sl * (1 + slip) for _, _, px in events) else "time" if r <= 0 else "lock"))
    return dict(r=float(r), outcome=outcome, k=int(k), t1k=t1k, events=events)


# ---------------------------------------------------------------------------------------------------------
# Candidate trades for one symbol
# ---------------------------------------------------------------------------------------------------------
def extra_conditions(d: pd.DataFrame) -> dict:
    """Setups being tried in the back-test before they join the app (pro._conditions holds the app's own)."""
    return {}


def _entries(d: pd.DataFrame, key: str, cond: pd.Series, hold: int):
    """(i, j, px_in, sl, tp, slip, trigger) per trade, the same order rules as edge.trades, non-overlapping
    is handled by the caller."""
    return pro._plan_arrays(d, key)


def symbol_trades(sym: str, raw: pd.DataFrame, hourly: pd.DataFrame | None, bench: pd.DataFrame | None,
                  cls: str, market: str, exit_mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every setup trade on one symbol (non-overlapping per setup, as the live statistics count them), with
    daily-candle statistics (what the app sees) AND the hourly-resolved real result (what you'd have got)."""
    d = pro.compute(raw)
    if len(d) < pro.MIN_BARS:
        return pd.DataFrame(), pd.DataFrame()
    cost = FEE[market]
    hold = pro.HOLD_BARS.get(market, 15)
    feat = features(d, bench)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    days = pd.to_datetime(d.date).dt.normalize().to_numpy()
    hours = _hourly_by_day(hourly)
    rows = []
    conds = dict(pro._conditions(d))
    conds.update(extra_conditions(d))
    for key, cond in conds.items():
        hk = hold if key != "meanrev" else min(hold, 6)
        entry, stop, t1, etype = _entries(d, key, cond, hk)
        lvl = pro.breakout_level(d, key)
        if exit_mode in ("fixed", "managed") and key != "trend50":
            fx = edge.trades(d, key, cond, cost, hk)
            tr = fx if exit_mode == "fixed" else edge.trades(d, key, cond, cost, hk, t1_r=edge.walk_forward_t1(fx))
            items = [(t.i, t.j, t.px_in, t.sl, t.tp, t.slip, t.r, t.outcome, t.mfe, t.k) for t in tr.itertuples()]
            mode = exit_mode
        else:                                   # trail exit (and trend50 always trails): simulate directly
            mode = "trail"
            items = []
            sig = cond.fillna(False).to_numpy(bool)
            atr_ = d.atr.to_numpy(float)
            i, busy, n = 0, -1, len(d)
            while i < n - 2:
                if not sig[i] or i <= busy or not np.isfinite(stop[i]) or stop[i] >= entry[i]:
                    i += 1
                    continue
                sp = manage.slip_pct(atr_[i], c[i])
                j = None
                if etype == "stop":
                    for jj in range(i + 1, min(n, i + 1 + manage.ENTRY_VALID_BARS)):
                        if h[jj] >= entry[i]:
                            j = jj
                            break
                    if j is None:
                        i += 1
                        continue
                    px = max(o[j], entry[i]) * (1 + sp)
                else:
                    j, px = i + 1, o[i + 1] * (1 + sp / 3)
                sl_ = stop[i]
                if px - sl_ <= 0:
                    i += 1
                    continue
                st = path(o, h, l, c, days, {}, j, px, sl_, np.inf, hk, atr_[i], cost, sp, "trail",
                          entry[i] if etype == "stop" else None, lvl[i] if lvl is not None else np.nan)
                mfe = manage.max_gain(h, l, o, j, n, px, sl_, TRAIL_HOLD)
                items.append((i, j, px, sl_, np.inf, sp, st["r"], st["outcome"], mfe, st["k"]))
                busy = st["k"]
                i = st["k"] + 1
        for (i_, j_, px_in, sl_, tp_, sp_, r_stat, out_stat, mfe_, k_) in items:
            p = path(o, h, l, c, days, hours, j_, px_in, sl_, tp_, hk, feat.atr.iat[i_], cost, sp_,
                     mode if mode == "trail" else mode == "managed", entry[i_] if etype == "stop" else None,
                     lvl[i_] if lvl is not None else np.nan)
            rows.append(dict(sym=sym, cls=cls, key=key, i=i_, sig_date=days[i_], fill_date=days[j_],
                             exit_date=days[min(k_, len(days) - 1)], r_stat=r_stat, outcome_stat=out_stat, mfe=mfe_,
                             r=p["r"], outcome=p["outcome"], real_exit=days[p["k"]], j=j_, px_in=px_in, sl=sl_,
                             tp=tp_ if np.isfinite(tp_) else px_in * 10, events=[(pd.Timestamp(days[k2]), sh, px2)
                                                                                for k2, sh, px2 in p["events"]],
                             hold=hk, hourly=bool(hours.get(days[j_]) is not None)))
    tr_all = pd.DataFrame(rows)
    feat["sym"] = sym
    return tr_all, feat


# ---------------------------------------------------------------------------------------------------------
# Walk-forward scoring of every trade with the 7 gates
# ---------------------------------------------------------------------------------------------------------
def _stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return dict(n=0, win=np.nan, avg_r=np.nan, pf=np.nan, wins=0, payoff=np.nan, mfe_med=np.nan)
    t = pd.DataFrame(dict(r=df.r_stat.to_numpy(), outcome=df.outcome_stat.to_numpy(), mfe=df.mfe.to_numpy()))
    return edge.summarize(t)


def score_all(trades: pd.DataFrame, feats: dict, market: str, first_date: dict,
              system: str = "gates") -> pd.DataFrame:
    """Add verdict / conviction / gates to every trade using ONLY trades finished before its signal day."""
    if trades.empty:
        return trades
    t = trades.sort_values("sig_date").reset_index(drop=True)
    rs_tab = pd.DataFrame({s: pd.Series(f.rs.to_numpy(), index=pd.DatetimeIndex(f.date)) for s, f in feats.items()})
    rs_tab = rs_tab[~rs_tab.index.duplicated()].sort_index()
    rs_rank = rs_tab.rank(axis=1, pct=True) * 100
    verdicts, conv, grades, n_ok, failed = [], [], [], [], []
    ex = t.exit_date.to_numpy()
    sd = t.sig_date.to_numpy()
    for idx, r in enumerate(t.itertuples()):
        done = ex < r.sig_date
        same_key = (t.key.to_numpy() == r.key) & done
        own = t[same_key & (t.sym.to_numpy() == r.sym)]
        pool = t[same_key & (t.cls.to_numpy() == r.cls)]
        span0 = first_date[r.sym]
        cut = r.sig_date - (r.sig_date - span0) * (1 - edge.OOS_SPLIT)
        own_oos = own[own.sig_date >= cut]
        pool_oos = pool[pool.sig_date >= cut]
        f = feats[r.sym].iloc[r.i]
        sig = edge.Signal(symbol=r.sym, cls=r.cls, market=market, date=str(r.sig_date)[:10], price=0, chg=0)
        sig.key, sig.setup, sig.status = r.key, r.key, "ACTIVE"
        sig.system = system
        sig.entry, sig.stop = r.px_in, r.sl
        risk = r.px_in - r.sl
        cost = FEE[market]
        sig.t1 = r.tp
        sig.rr1 = (r.tp - r.px_in - cost * (r.px_in + r.tp)) / (risk + cost * (r.px_in + r.sl)) if risk > 0 else np.nan
        sig.risk_pct = risk / r.px_in * 100
        sig.own, sig.own_oos = _stats(own), _stats(own_oos)
        sig.regime = int(f.regime)
        sig.regime_label = edge.REGIME_LABEL.get(sig.regime, "NEUTRAL")
        sig.tf = [("Monthly", int(f.monthly)), ("Daily", int(f.daily)), ("Weekly", int(f.weekly))]
        sig.rs = float(f.rs) if np.isfinite(f.rs) else np.nan
        sig.vol_checks = [("cmf", bool(f.cmf_ok)), ("obv", bool(f.obv_ok)), ("rvol", bool(f.rvol_ok))]
        sig.turnover, sig.rsi, sig.ext_atr = float(f.turnover), float(f.rsi), float(f.ext)
        try:
            rp = rs_rank.at[pd.Timestamp(r.sig_date), r.sym]
        except KeyError:
            rp = np.nan
        prior = {(r.cls, r.key): {"all": _stats(pool), "oos": _stats(pool_oos)}}
        edge.score(sig, prior, rp if rs_tab.shape[1] >= 5 else None)
        verdicts.append(sig.verdict)
        conv.append(sig.conviction)
        grades.append(sig.grade)
        n_ok.append(sum(1 for g in sig.gates if g[1]))
        failed.append(",".join(g[0] for g in sig.gates if not g[1]))
    t["verdict"], t["conviction"], t["grade"], t["gates_ok"], t["failed"] = verdicts, conv, grades, n_ok, failed
    t["regime"] = [int(feats[s].regime.iat[i]) for s, i in zip(t.sym, t.i)]
    t["tf_up"] = [int(sum(feats[s][c].iat[i] > 0 for c in ("daily", "weekly", "monthly"))) for s, i in zip(t.sym, t.i)]
    t["tf_down"] = [int(sum(feats[s][c].iat[i] < 0 for c in ("daily", "weekly", "monthly"))) for s, i in zip(t.sym, t.i)]
    return t


# ---------------------------------------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------------------------------------
def portfolio(scored: pd.DataFrame, closes: pd.DataFrame, pol: Policy, start: str | None = None,
              end: str | None = None) -> dict:
    """Day-by-day account. Returns equity (Series), trades taken (DataFrame) and metrics."""
    t = scored
    if pol.verdicts != ("ANY",):
        t = t[t.verdict.isin(pol.verdicts)]
    if pol.setups:
        t = t[t.key.isin(pol.setups)]
    if pol.regime_min > -1:
        t = t[t.regime >= pol.regime_min]
    if pol.extra.get("min_tf_up"):
        t = t[(t.tf_up >= pol.extra["min_tf_up"]) & (t.tf_down == 0)]
    days = closes.index
    if start:
        days = days[days >= pd.Timestamp(start)]
        t = t[t.fill_date >= pd.Timestamp(start)]
    if end:
        days = days[days <= pd.Timestamp(end)]
        t = t[t.fill_date <= pd.Timestamp(end)]
    by_fill = {d: g.sort_values("conviction", ascending=False) for d, g in t.groupby("fill_date")}
    cash = START_EQUITY
    open_: dict = {}                      # sym -> dict(qty, trade row, sold share)
    eq, taken = [], []
    sym_idx = {s: i for i, s in enumerate(closes.columns)}
    cl = closes.to_numpy(float)
    day_pos = {d: i for i, d in enumerate(closes.index)}
    for d in days:
        di = day_pos[d]
        # 1) exits (events dated today)
        for sym in list(open_):
            p = open_[sym]
            for (k, share, px) in p["events_by_date"].get(d, []):
                q = p["qty0"] * share
                cash += q * px * (1 - FEE["crypto" if p["mk"] == "crypto" else "psx"])
                p["qty"] -= q
            if p["qty"] <= 1e-12 or d >= p["exit"]:
                if p["qty"] > 1e-12:              # safety: close any rest at today's close
                    cash += p["qty"] * cl[di, sym_idx[sym]]
                taken.append(dict(sym=sym, key=p["row"].key, fill=p["row"].fill_date, exit=d, r=p["row"].r,
                                  verdict=p["row"].verdict, grade=p["row"].grade, risk_cash=p["risk_cash"]))
                del open_[sym]
        # mark to market
        equity = cash + sum(p["qty"] * cl[di, sym_idx[s]] for s, p in open_.items()
                            if np.isfinite(cl[di, sym_idx[s]]))
        # 2) entries filled today (ranked by conviction)
        for r in by_fill.get(d, pd.DataFrame()).itertuples():
            if len(open_) >= pol.max_open or r.sym in open_:
                continue
            risk_ps = r.px_in - r.sl
            if risk_ps <= 0:
                continue
            qty = equity * pol.risk_pct / 100 / risk_ps
            qty = min(qty, equity * pol.max_pos_pct / 100 / r.px_in, cash / (r.px_in * 1.002))
            if qty <= 0:
                continue
            fee = FEE["crypto" if r.cls != "PSX" else "psx"]
            cash -= qty * r.px_in * (1 + fee)
            ev = {}
            for (kd, share, px) in r.events:
                ev.setdefault(kd if kd >= d else d, []).append((kd, share, px))
            exit_day = max(ev) if ev else d
            open_[r.sym] = dict(qty=qty, qty0=qty, row=r, events_by_date=ev, exit=exit_day,
                                mk="crypto" if r.cls != "PSX" else "psx", risk_cash=qty * risk_ps)
        equity = cash + sum(p["qty"] * cl[di, sym_idx[s]] for s, p in open_.items()
                            if np.isfinite(cl[di, sym_idx[s]]))
        eq.append((d, equity, len(open_)))
    e = pd.DataFrame(eq, columns=["date", "equity", "open"]).set_index("date")
    tk = pd.DataFrame(taken)
    return dict(equity=e, trades=tk, metrics=metrics(e, tk))


def metrics(e: pd.DataFrame, tk: pd.DataFrame) -> dict:
    if e.empty:
        return {}
    eq = e.equity
    yrs = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    ret = eq.iloc[-1] / eq.iloc[0] - 1
    dr = eq.pct_change().dropna()
    dd = (eq / eq.cummax() - 1).min()
    r = tk.r if len(tk) else pd.Series(dtype=float)
    g, lo = r[r > 0].sum(), -r[r <= 0].sum()
    return dict(trades=len(tk), win_pct=float((r > 0).mean() * 100) if len(r) else np.nan,
                avg_r=float(r.mean()) if len(r) else np.nan, pf=float(g / lo) if lo > 0 else np.nan,
                total_pct=float(ret * 100), cagr_pct=float(((1 + ret) ** (1 / yrs) - 1) * 100) if ret > -1 else -100,
                max_dd_pct=float(dd * 100), sharpe=float(dr.mean() / dr.std() * math.sqrt(365)) if dr.std() > 0
                else np.nan, exposure_pct=float((e.open > 0).mean() * 100))


def buy_hold(closes: pd.DataFrame, cols: list[str], start=None, end=None) -> dict:
    c = closes[cols]
    if start:
        c = c[c.index >= pd.Timestamp(start)]
    if end:
        c = c[c.index <= pd.Timestamp(end)]
    c = c.dropna(axis=1, how="all").ffill()
    first = c.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    eq = (c / first).mean(axis=1) * START_EQUITY
    return metrics(pd.DataFrame(dict(equity=eq, open=1)), pd.DataFrame())


# ---------------------------------------------------------------------------------------------------------
# Whole run
# ---------------------------------------------------------------------------------------------------------
def prepare(universe: dict, bench_sym: str | None, market: str, exit_mode: str, cls_fn=None) -> tuple:
    bench = universe[bench_sym]["daily"] if bench_sym and bench_sym in universe else None
    all_tr, feats, first = [], {}, {}
    for sym, dd in universe.items():
        if sym.startswith("_"):                       # benchmark-only series (e.g. the PSX basket)
            continue
        cls = cls_fn(sym) if cls_fn else ("PSX" if market == "psx" else markets.classify(sym))
        tr, f = symbol_trades(sym, dd["daily"], dd.get("hourly"), bench, cls, market, exit_mode)
        if len(f):
            feats[sym] = f
            first[sym] = pd.Timestamp(f.date.iloc[0])
        if len(tr):
            all_tr.append(tr)
    trades = pd.concat(all_tr, ignore_index=True) if all_tr else pd.DataFrame()
    scored = score_all(trades, feats, market, first, "trend" if exit_mode == "trail" else "gates")
    closes = pd.DataFrame({s: dd["daily"].assign(date=pd.to_datetime(dd["daily"].date).dt.normalize())
                           .drop_duplicates("date").set_index("date").close for s, dd in universe.items()
                           if not s.startswith("_")}).sort_index()
    return scored, closes


DEFAULT_POLICIES = [
    Policy("v4.5 app: PRO BUY, trend system, trend-ride exit", ("PRO BUY",), "trail"),
    Policy("v4.4 app: PRO BUY, 7 gates, protect-profit exit", ("PRO BUY",), "managed"),
    Policy("v4.3 app: PRO BUY, 7 gates, fixed 1.5R target", ("PRO BUY",), "fixed"),
    Policy("Every setup signal, fixed 1.5R target", ("ANY",), "fixed"),
]


def run(universe: dict, bench_sym: str | None, market: str = "crypto", policies=None,
        train_end: str = TRAIN_END, verbose: bool = True) -> pd.DataFrame:
    policies = policies or DEFAULT_POLICIES
    cache = {}
    rows = []
    for pol in policies:
        if pol.exit not in cache:
            cache[pol.exit] = prepare(universe, bench_sym, market, pol.exit)
        scored, closes = cache[pol.exit]
        for period, (a, b) in (("TRAIN", (None, train_end)), ("TEST", (str(pd.Timestamp(train_end) +
                                                                          pd.Timedelta(days=1))[:10], None))):
            m = portfolio(scored, closes, pol, a, b)["metrics"]
            rows.append(dict(policy=pol.name, period=period, **m))
    bh_cols = list(closes.columns)
    for period, (a, b) in (("TRAIN", (None, train_end)), ("TEST", (str(pd.Timestamp(train_end) +
                                                                      pd.Timedelta(days=1))[:10], None))):
        rows.append(dict(policy=f"Buy & hold all {len(bh_cols)} (equal weight)", period=period,
                         **buy_hold(closes, bh_cols, a, b)))
    out = pd.DataFrame(rows)
    out.attrs["scored"] = cache
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Mizan realistic walk-forward back-test")
    ap.add_argument("--folder", help="folder with SYMBOL_1d.parquet/csv (+ optional SYMBOL_1h.*)")
    ap.add_argument("--market", choices=["crypto", "psx"], default="crypto")
    ap.add_argument("--list", default="MAJOR", help="crypto: MAJOR, BINANCE_ALL, ... ; psx: KMI30, KSE100, ...")
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--bench", default=None, help="benchmark symbol (default BTC for crypto)")
    ap.add_argument("--train-end", default=TRAIN_END)
    ap.add_argument("--out", default="backtest_results.csv")
    g = ap.add_argument_group("fake-breakout / win-rate switches (v4.6): test them on YOUR market")
    g.add_argument("--quality", action="store_true", help="breakout day must close strong, 0.2 ATR over the level, "
                                                          "on 1.3x volume")
    g.add_argument("--confirm", action="store_true", help="buy a breakout only if the next day trades above its high")
    g.add_argument("--fail-exit", type=int, default=0, help="sell if a close falls back under the breakout level "
                                                            "within N days (e.g. 3)")
    g.add_argument("--no-chase", type=float, default=0, help="skip breakouts more than X ATR above the 21 EMA (e.g. 3)")
    g.add_argument("--partial", type=float, default=0, help="trend exit: sell 1/3 at +X R (e.g. 2)")
    g.add_argument("--no-guards", action="store_true", help="v4.7: switch OFF the pump guard (guards.py) to compare "
                   "with v4.6")
    a = ap.parse_args(argv)
    pro.BO_QUALITY, pro.BO_CONFIRM, pro.BO_MAX_EXT = a.quality, a.confirm, a.no_chase or None
    manage.FAIL_EXIT_BARS, manage.PARTIAL_R = a.fail_exit, a.partial
    pro.PUMP_GUARD = not a.no_guards
    if a.folder:
        uni = load_folder(a.folder)
    else:
        import data
        syms = data.crypto_universe(a.list) if a.market == "crypto" else data.psx_universe(a.list)
        uni = load_live(a.market, syms[:a.max], a.years)
    bench = a.bench or ("BTC" if a.market == "crypto" else None)
    if a.market == "psx" and bench is None:
        import data
        uni["_KMI30"] = dict(daily=data.psx_benchmark(a.years).assign(open=np.nan, high=np.nan, low=np.nan,
                                                                      volume=0), hourly=None)
        bench = "_KMI30"
    print(f"{len(uni)} symbols · benchmark {bench} · train to {a.train_end}, test after", file=sys.stderr)
    res = run(uni, bench, a.market, train_end=a.train_end)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    res.to_csv(a.out, index=False)
    print(f"\nSaved {a.out}. Judge by the TEST rows: those years were never used to choose anything.")


if __name__ == "__main__":
    main()
