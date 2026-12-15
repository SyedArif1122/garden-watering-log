"""Deep check: extra evidence for deciding whether to take a signal.

Everything here looks only at the past (no look-ahead) and reports ranges, not promises.

- similar_days: the past days whose indicator readings were closest to today's, and what
  price did over the next 5, 10 and 20 bars (compared with any random day).
- volume_zones: volume-by-price. Price levels where the most volume traded act as real
  support and resistance.
- recent_edge: whether the rules have worked in the last 12 months as well as before.
- streak_risk: a simulation of the next 50 trades at your risk setting (losing streaks,
  drawdown), built by reshuffling this symbol's past trade results.
- readiness: every check above folded into one pass / caution / fail list and a verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import daytrade
import engine

HORIZONS = (5, 10, 20)

# Indicator readings used to judge "how similar is this day to today".
FEATURES = {
    "score": "Signal score",
    "rsi": "RSI",
    "adx": "ADX (trend strength)",
    "log_rel_vol": "Volume vs average",
    "ema_gap_atr": "Distance from EMA 20 (in ATR)",
    "from_high_pct": "Distance from 1-year high",
    "cmf": "Money flow (CMF)",
    "atr_pct": "Daily swing (ATR %)",
    "wk_trend": "Weekly trend",
    "rs": "Strength vs market",
}


def _feature_frame(d: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    f["score"] = d["score"]
    f["rsi"] = d["rsi"]
    f["adx"] = d["adx"]
    f["log_rel_vol"] = np.log(d["rel_vol"].clip(lower=0.05))
    atr = d["atr"].replace(0, np.nan)
    f["ema_gap_atr"] = (d["close"] - d["ema20"]) / atr
    f["from_high_pct"] = d["from_high_pct"]
    f["cmf"] = d["cmf"]
    f["atr_pct"] = d["atr"] / d["close"] * 100
    f["wk_trend"] = d["wk_trend"]
    f["rs"] = d["rs"]
    # Drop any feature this symbol doesn't have (e.g. no benchmark, too short for 1-year high).
    usable = [c for c in f.columns if f[c].notna().mean() > 0.6]
    return f[usable].astype(float)


@dataclass
class Similar:
    n: int = 0
    features: list[str] = field(default_factory=list)
    table: pd.DataFrame = field(default_factory=pd.DataFrame)       # one row per horizon
    outcomes10: list[float] = field(default_factory=list)            # 10-bar results of matches
    baseline10: list[float] = field(default_factory=list)            # 10-bar results of all days
    matches: pd.DataFrame = field(default_factory=pd.DataFrame)      # dates and results
    verdict: str = "Not enough history"
    tone: str = "wait"
    why: str = ""


def similar_days(d: pd.DataFrame, cost: float = 0.002, k: int = 40, spacing: int = 5) -> Similar:
    """Find the k past days most like today and replay buying the next open."""
    out = Similar()
    if len(d) < 120:
        out.why = "Needs at least 120 bars of history to find enough comparable days."
        return out
    f = _feature_frame(d)
    if f.shape[1] < 4:
        out.why = "Too few indicators are available yet for a fair comparison."
        return out
    today = f.iloc[-1]
    feats = [c for c in f.columns if not np.isnan(today[c])]
    o, c = d["open"].to_numpy(float), d["close"].to_numpy(float)
    last_ok = len(d) - 1 - max(HORIZONS)           # need the full 20 bars after a match
    cand = f.iloc[:last_ok][feats].dropna()
    if len(cand) < 60:
        out.why = "Too few complete past days to compare with."
        return out

    med = cand.median()
    iqr = (cand.quantile(0.75) - cand.quantile(0.25)).replace(0, np.nan)
    iqr = iqr.fillna(cand.std()).replace(0, 1.0)
    z = (cand - med) / iqr
    zt = (today[feats] - med) / iqr
    dist = np.sqrt(((z - zt) ** 2).sum(axis=1)).sort_values()

    picked: list[int] = []
    for i in dist.index:                            # greedy, keep picks apart so one
        if all(abs(i - j) >= spacing for j in picked):   # stretch of days isn't counted 5 times
            picked.append(int(i))
        if len(picked) >= k:
            break
    if len(picked) < 15:
        out.why = "Too few distinct comparable days."
        return out

    def fwd(idx: np.ndarray, h: int) -> np.ndarray:
        entry = o[idx + 1]
        ok = entry > 0
        r = (c[idx + h][ok] / entry[ok] - 1) * 100 - 2 * cost * 100
        return r

    idx = np.array(sorted(picked))
    base_idx = np.array([i for i in cand.index if i + max(HORIZONS) < len(d)])
    rows = []
    for h in HORIZONS:
        r, b = fwd(idx, h), fwd(base_idx, h)
        rows.append(dict(horizon=f"{h} bars", cases=len(r), up_pct=(r > 0).mean() * 100,
                         median=float(np.median(r)), average=float(r.mean()),
                         worst_quarter=float(np.percentile(r, 25)), best_quarter=float(np.percentile(r, 75)),
                         any_day_up_pct=(b > 0).mean() * 100, any_day_median=float(np.median(b))))
    out.table = pd.DataFrame(rows)
    out.n = len(idx)
    out.features = [FEATURES[x] for x in feats]
    out.outcomes10 = fwd(idx, 10).round(2).tolist()
    out.baseline10 = fwd(base_idx, 10).round(2).tolist()
    m = pd.DataFrame(dict(date=d["date"].iloc[idx].dt.strftime("%Y-%m-%d").to_numpy(),
                          similarity=(1 / (1 + dist.loc[idx].to_numpy())).round(2),
                          score=d["score"].iloc[idx].to_numpy(),
                          after_5=fwd(idx, 5), after_10=fwd(idx, 10), after_20=fwd(idx, 20)))
    out.matches = m.sort_values("similarity", ascending=False).reset_index(drop=True)

    t10 = out.table.iloc[1]
    edge = t10.up_pct - t10.any_day_up_pct
    if t10.up_pct >= 55 and t10["median"] > 0 and edge >= 3:
        out.verdict, out.tone = "Similar days mostly rose", "buy"
    elif t10["median"] > 0 and edge >= -5:
        out.verdict, out.tone = "Similar days did about as well as usual", "wait"
    else:
        out.verdict, out.tone = "Similar days did worse than usual", "sell"
    out.why = (f"After the {out.n} most similar past days, price was higher 10 bars later "
               f"{t10.up_pct:.0f}% of the time (any day: {t10.any_day_up_pct:.0f}%), median "
               f"{t10['median']:+.1f}% after costs. Worst quarter of cases: {t10.worst_quarter:+.1f}% or lower.")
    return out


@dataclass
class Zones:
    profile: pd.DataFrame = field(default_factory=pd.DataFrame)   # price, volume share per bin
    zones: list[dict] = field(default_factory=list)                # lo, hi, share, kind
    poc: float = float("nan")                                      # busiest price
    support: dict | None = None
    resistance: dict | None = None
    stop_protected: bool = False
    stop_inside: dict | None = None      # the zone the stop sits in, if any
    safer_stop: float = float("nan")     # just under that zone
    note: str = ""


def volume_zones(d: pd.DataFrame, stop: float, bars: int = 250, bins: int = 40) -> Zones:
    """Volume-by-price over the last `bars`: each bar's volume is spread evenly over its range."""
    out = Zones()
    v = d.tail(bars)
    if len(v) < 40 or v["volume"].sum() <= 0:
        out.note = "Needs at least 40 bars with volume."
        return out
    lo, hi = float(v["low"].min()), float(v["high"].max())
    if not hi > lo:
        out.note = "Price hasn't moved enough to build a profile."
        return out
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for l, h, q in zip(v["low"].to_numpy(float), v["high"].to_numpy(float), v["volume"].to_numpy(float)):
        if not (q > 0) or np.isnan(l) or np.isnan(h):
            continue
        a = max(0, np.searchsorted(edges, l, side="right") - 1)
        b = min(bins - 1, np.searchsorted(edges, h, side="right") - 1)
        vol[a:b + 1] += q / (b - a + 1)
    share = vol / vol.sum() * 100
    mids = (edges[:-1] + edges[1:]) / 2
    out.profile = pd.DataFrame(dict(price=mids, share=share, lo=edges[:-1], hi=edges[1:]))
    out.poc = float(mids[int(np.argmax(vol))])

    heavy = share >= np.percentile(share, 70)
    zones, i = [], 0
    while i < bins:
        if heavy[i]:
            j = i
            while j + 1 < bins and heavy[j + 1]:
                j += 1
            zones.append(dict(lo=float(edges[i]), hi=float(edges[j + 1]), share=float(share[i:j + 1].sum())))
            i = j + 1
        else:
            i += 1
    close = float(d["close"].iloc[-1])
    for z in zones:
        z["kind"] = "support" if z["hi"] < close else "resistance" if z["lo"] > close else "current"
    out.zones = zones
    below = [z for z in zones if z["hi"] <= close or z["kind"] == "current"]
    above = [z for z in zones if z["lo"] > close]
    out.support = max(below, key=lambda z: z["hi"]) if below else None
    out.resistance = min(above, key=lambda z: z["lo"]) if above else None
    # Protected = a heavy-volume zone sits between the stop and the price, so buyers who paid
    # those prices tend to defend them before the stop is reached.
    # A stop in the middle of a zone tends to get hit when price tests that zone.
    out.stop_protected = any(z["lo"] >= stop and z["lo"] < close for z in zones)
    inside = [z for z in zones if z["lo"] < stop < z["hi"]]
    if inside:
        out.stop_inside = inside[0]
        atr = float(d["atr"].iloc[-1]) if "atr" in d and d["atr"].iloc[-1] > 0 else (hi - lo) / bins
        out.safer_stop = inside[0]["lo"] - 0.25 * atr
    return out


def plan_trades(d: pd.DataFrame, risk_atr: float, hold: int, cost: float, reward_r: float = 1.5) -> pd.DataFrame:
    """The swing plan taken on every past Buy day, one trade at a time.

    Buy the next open, stop `risk_atr` ATRs below, Target 1 at `reward_r` × that, exit at the
    close after `hold` bars. A new trade starts only after the last one has closed, as it would
    for a real trader, so overlapping days aren't counted twice.
    """
    mask = (d["score"] >= engine.BUY).fillna(False).to_numpy()
    idx = np.flatnonzero(mask)
    idx = idx[idx < len(d) - 1]
    risk_atr = max(0.3, float(risk_atr)) if np.isfinite(risk_atr) else 2.0
    sim = daytrade.simulate(d, idx, reward_r * risk_atr, risk_atr, hold, "open", cost)
    sim = sim[sim["filled"].astype(bool)] if len(sim) else sim
    rows, free = [], -1
    for r in sim.itertuples():
        if r.i <= free:
            continue
        end = min(int(r.i + r.bars), len(d) - 1)
        rows.append(dict(entry_date=d["date"].iloc[int(r.i) + 1], exit_date=d["date"].iloc[end],
                         ret_pct=float(r.ret), outcome=r.outcome))
        free = end
    return pd.DataFrame(rows, columns=["entry_date", "exit_date", "ret_pct", "outcome"])


@dataclass
class Edge:
    recent: dict = field(default_factory=dict)
    earlier: dict = field(default_factory=dict)
    verdict: str = "Not enough trades"
    tone: str = "wait"
    why: str = ""


def recent_edge(trades: pd.DataFrame, d: pd.DataFrame, months: int = 12) -> Edge:
    """Compare backtest trades that closed in the last `months` with the ones before."""
    out = Edge()
    if trades is None or trades.empty:
        out.why = "There were no Buy days to trade on this symbol in the tested period."
        return out
    t = trades[trades.reason != "Open"] if "reason" in trades.columns else trades
    cut = d["date"].max() - pd.DateOffset(months=months)
    ex = pd.to_datetime(t.exit_date)
    rec, old = t[ex >= cut].ret_pct.tolist(), t[ex < cut].ret_pct.tolist()
    out.recent, out.earlier = engine.trade_summary(rec), engine.trade_summary(old)
    r, e = out.recent, out.earlier
    if r["trades"] < 5:
        out.verdict, out.tone = "Too few recent trades to tell", "wait"
        out.why = (f"Only {r['trades']} trades closed in the last {months} months. Lean on the "
                   "Scanner's list-wide numbers instead.")
    elif r["avg"] > 0 and (e["trades"] < 5 or r["avg"] >= e["avg"] * 0.5):
        out.verdict, out.tone = "Edge still working", "buy"
        out.why = (f"Last {months} months: {r['trades']} trades, average {r['avg']:+.2f}% "
                   f"(earlier: {e['avg']:+.2f}% over {e['trades']}).")
    elif r["avg"] > 0:
        out.verdict, out.tone = "Edge fading", "wait"
        out.why = (f"Still positive lately ({r['avg']:+.2f}% per trade) but well below the earlier "
                   f"{e['avg']:+.2f}%. Use a smaller size.")
    else:
        out.verdict, out.tone = "Not working lately", "sell"
        out.why = (f"Last {months} months the rules lost {r['avg']:+.2f}% per trade over "
                   f"{r['trades']} trades. Markets change; wait until this recovers.")
    return out


@dataclass
class Streaks:
    ok: bool = False
    n_trades: int = 50
    losing_streak_typical: int = 0
    losing_streak_bad: int = 0
    drawdown_typical: float = 0.0
    drawdown_bad: float = 0.0
    result_typical: float = 0.0
    result_bad: float = 0.0
    chance_down: float = 0.0
    note: str = ""


def streak_risk(rets: list[float], risk_pct: float, n_trades: int = 50, sims: int = 3000,
                seed: int = 7) -> Streaks:
    """Reshuffle past trade results into many possible futures of `n_trades` trades.

    Each trade is turned into R (its result divided by the average loss), then sized so one
    average loss costs `risk_pct` of the account. Reports the typical and the bad (1 in 20) case.
    """
    out = Streaks(n_trades=n_trades)
    r = np.asarray([x for x in rets if np.isfinite(x)], float)
    losses = r[r <= 0]
    if len(r) < 20 or len(losses) == 0 or losses.mean() == 0:
        out.note = "Needs at least 20 past trades (with some losses) to simulate."
        return out
    R = r / abs(losses.mean())
    rng = np.random.default_rng(seed)
    draws = rng.choice(R, size=(sims, n_trades), replace=True) * risk_pct / 100
    eq = np.cumprod(1 + np.clip(draws, -0.99, None), axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((sims, 1)), eq], axis=1), axis=1)[:, 1:]
    dd = (1 - eq / peak).max(axis=1) * 100
    lose = draws <= 0
    streak = np.zeros(sims, int)
    run = np.zeros(sims, int)
    for j in range(n_trades):
        run = np.where(lose[:, j], run + 1, 0)
        streak = np.maximum(streak, run)
    final = (eq[:, -1] - 1) * 100
    out.ok = True
    out.losing_streak_typical = int(np.median(streak))
    out.losing_streak_bad = int(np.percentile(streak, 95))
    out.drawdown_typical = float(np.median(dd))
    out.drawdown_bad = float(np.percentile(dd, 95))
    out.result_typical = float(np.median(final))
    out.result_bad = float(np.percentile(final, 5))
    out.chance_down = float((final < 0).mean() * 100)
    return out


@dataclass
class Readiness:
    verdict: str
    tone: str
    summary: str
    checks: list[tuple[str, str, str]]     # (name, "pass" | "warn" | "fail", detail)
    passed: int
    total: int


def readiness(d: pd.DataFrame, plan, odds: dict, sim: Similar, zones: Zones, edge: Edge,
              snap: dict, extra: list[tuple[str, str, str]] | None = None) -> Readiness:
    r = d.iloc[-1]
    px = engine.px
    ck: list[tuple[str, str, str]] = []

    sc = float(r.score)
    ck.append(("Signal is a Buy", "pass" if sc >= engine.BUY else "fail",
               f"Score {sc:+.1f}; a Buy needs +{engine.BUY:g} or more."))
    g = plan.grade
    ck.append(("Setup grade", "pass" if g in ("A", "B") else "warn" if g == "C" else "fail",
               f"Grade {g}. A and B are the setups worth taking."))
    if sim.n:
        ck.append(("Similar past days", {"buy": "pass", "wait": "warn", "sell": "fail"}[sim.tone], sim.verdict + "."))
    else:
        ck.append(("Similar past days", "warn", sim.why))
    if odds.get("n"):
        p, avg = odds["p_target"], odds["avg"]
        st = "pass" if p >= 45 and avg > 0 else "warn" if avg > 0 else "fail"
        ck.append(("Target 1 before stop", st, f"{p:.0f}% in {odds['n']} past cases, average {avg:+.2f}% per trade."))
    else:
        ck.append(("Target 1 before stop", "warn", "No past Buy days to replay."))
    rr = plan.rr_to_resistance
    vz_res = zones.resistance["lo"] if zones.resistance else float("nan")
    risk = plan.entry - plan.stop
    rr_vol = (vz_res - plan.entry) / risk if risk > 0 and not np.isnan(vz_res) else float("nan")
    room = np.nanmin([rr, rr_vol]) if not (np.isnan(rr) and np.isnan(rr_vol)) else float("nan")
    ck.append(("Room before resistance", "pass" if np.isnan(room) or room >= 1.5 else "warn" if room >= 1 else "fail",
               "No resistance overhead." if np.isnan(room) else
               f"Nearest resistance (price or volume zone) is {room:.1f}R away; 1.5R or more is good."))
    if zones.zones:
        if zones.stop_protected:
            ck.append(("Stop protected by volume", "pass",
                       "A heavy-volume zone sits fully between price and the stop."))
        elif zones.stop_inside:
            ck.append(("Stop protected by volume", "warn",
                       f"The stop ({px(plan.stop)}) sits inside the {px(zones.stop_inside['lo'])}–"
                       f"{px(zones.stop_inside['hi'])} volume zone, where price often dips. Just under it, "
                       f"near {px(zones.safer_stop)}, is safer; use a smaller size to keep the same risk."))
        else:
            ck.append(("Stop protected by volume", "warn",
                       f"No heavy-volume zone above the stop at {px(plan.stop)}; it may be hit more easily."))
    ck.append(("Rules still working here", {"buy": "pass", "wait": "warn", "sell": "fail"}[edge.tone], edge.verdict + "."))
    if snap.get("market_up") is not None:
        ck.append(("Wider market supportive", "pass" if snap["market_up"] else "fail",
                   "Market is in an uptrend." if snap["market_up"] else "Market is in a downtrend; most stocks fall with it."))
    ck.append(("Weekly trend", "pass" if r.wk_trend > 0 else "warn" if not r.wk_trend < 0 else "fail",
               {1: "Up.", -1: "Down: daily buys against it fail more often."}.get(
                   None if pd.isna(r.wk_trend) else int(np.sign(r.wk_trend)), "Flat or unknown.")))
    ck.append(("Liquid enough", "fail" if bool(r.g_illiquid) else "pass",
               "Too little traded value: hard to get in and out at fair prices." if bool(r.g_illiquid)
               else "Enough daily traded value."))
    if getattr(plan, "trigger_conflict", False):
        ck.append(("Entry still possible", "fail",
                   f"Today's high already ran past the don't-chase line ({px(plan.max_chase)}). "
                   "Only a pullback into the entry zone is worth buying."))

    ck += list(extra or [])
    fails = sum(1 for _, s, _ in ck if s == "fail")
    warns = sum(1 for _, s, _ in ck if s == "warn")
    passed = sum(1 for _, s, _ in ck if s == "pass")
    if sc < engine.BUY:
        v, tone = "Not a buy today", "sell"
        s = "The signal itself isn't a Buy, so the other checks are for watching, not acting."
    elif fails == 0 and warns <= 1:
        v, tone = "Ready: the key checks pass", "buy"
        s = "This is the kind of setup the rules are built for. Still use the stop: good setups fail too."
    elif fails == 0:
        v, tone = "Tradable, with cautions", "wait"
        s = f"{warns} cautions. Consider a smaller position or wait for the 'Buy above' trigger."
    else:
        v, tone = f"Skip: {fails} check{'s' if fails > 1 else ''} failed", "sell"
        s = "Wait for a cleaner setup. Skipping weak trades is how the good ones pay."
    return Readiness(v, tone, s, ck, passed, len(ck))
