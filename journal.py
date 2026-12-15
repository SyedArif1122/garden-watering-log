"""Signal journal (v4.3): every PRO BUY / WATCH the app shows is written down, then graded against what the price
did next. This is the app's LIVE track record: the only accuracy number that can't be fooled by hindsight.

A recorded signal resolves like a real order would:
  * it is FILLED when a later daily candle trades at or above the entry (buy stop) within FILL_BARS candles,
    otherwise it EXPIRES unfilled (no gain, no loss);
  * once filled it follows the MANAGED exit of manage.py (v4.4): half at T1, then break-even, profit lock and a
    trailing stop for the rest; a candle touching both stop and T1 counts as the stop (worst case); after the hold
    period the rest closes at that candle's close.
  * v4.5: crypto signals (exit "trend") follow the TREND RIDE exit instead: no target, break-even after +1.5R,
    trail 3 ATR under the highest close, 60 days at most.
  * `best_pct` records the best gain the trade reached, so "it pumped but I still lost" is visible.
Results are in R (1R = the planned risk), after costs.

The scorecard groups resolved signals by market class, verdict, grade and setup, with a 95% range on the hit
rate. Under 20 resolved signals the numbers are shown but marked "too few to judge".

File: mizan_data/signals.json (next to the portfolio). Set MIZAN_JOURNAL to use another path.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time

import numpy as np
import pandas as pd

import manage
import pro
from edge import wilson

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mizan_data", "signals.json")
FILL_BARS = 2            # candles a buy-stop entry stays valid (same as manage.ENTRY_VALID_BARS)
COST = {"psx": 0.002, "crypto": 0.0015}
MIN_JUDGE = 20
AT_OPEN_KEYS = {"breakout", "trend50", "meanrev"}   # entry = signal close -> bought at the next open
_LOCK = threading.Lock()
FIELDS = ("id", "symbol", "cls", "market", "verdict", "grade", "conviction", "setup", "key", "date", "entry",
          "stop", "t1", "t2", "hold", "rr1", "win_lo", "win_hi", "recorded_at", "status", "filled_on",
          "fill_px", "exit_on", "exit_px", "r", "outcome", "atr", "t1_r", "best_pct", "exit")


def _path() -> str:
    return os.environ.get("MIZAN_JOURNAL") or DEFAULT_FILE


def load(path: str | None = None) -> list[dict]:
    p = path or _path()
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def save(rows: list[dict], path: str | None = None) -> None:
    p = path or _path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else
                  float(x) if isinstance(x, (np.floating, np.integer)) else str(x))
    os.replace(tmp, p)


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def sig_id(r: dict) -> str:
    return f"{r['market']}:{r['symbol']}:{r.get('key', '')}:{r['date']}"


def record(table: pd.DataFrame, market: str, verdicts=("PRO BUY", "WATCH"), path: str | None = None) -> int:
    """Add new signals from an edge.rank() table. The same symbol + setup + candle date is stored once.
    Returns how many were added."""
    if table is None or table.empty:
        return 0
    with _LOCK:
        rows = load(path)
        have = {r["id"] for r in rows}
        added = 0
        for r in table[table.verdict.isin(verdicts)].to_dict("records"):
            if not np.isfinite(r.get("entry", np.nan)) or not np.isfinite(r.get("stop", np.nan)):
                continue
            rec = {k: _clean(r.get(k)) for k in FIELDS if k in r}
            rec.update(market=market, recorded_at=time.time(), status="OPEN")
            rec["id"] = sig_id(rec)
            if rec["id"] in have:
                continue
            rows.append(rec)
            have.add(rec["id"])
            added += 1
        if added:
            save(rows, path)
        return added


def resolve_one(rec: dict, bars: pd.DataFrame) -> dict:
    """Grade one OPEN signal with the daily candles AFTER its signal date. Returns the updated record."""
    rec = dict(rec)
    if bars is None or bars.empty:
        return rec
    b = bars.copy()
    b["date"] = pd.to_datetime(b["date"]).dt.normalize()
    after = b[b.date > pd.Timestamp(rec["date"])].reset_index(drop=True)
    if after.empty:
        return rec
    entry, stop, t1 = float(rec["entry"]), float(rec["stop"]), float(rec["t1"])
    hold = int(rec.get("hold") or 10)
    cost = COST.get(rec.get("market", "crypto"), 0.002)
    fill_i, fill_px = None, None
    atr0 = float(rec.get("atr") or np.nan)
    sp = manage.slip_pct(atr0, entry)
    if rec.get("key") in AT_OPEN_KEYS and not pro.BO_CONFIRM:
        # v4.7: these setups buy at the next OPEN (as in the back-test), not with a buy-stop. Before, a gap down
        # that never traded back up to the signal close was graded "not filled", hiding real losses.
        fill_i, fill_px = 0, float(after.open[0]) * (1 + sp / 3)
    for i in range(min(FILL_BARS, len(after))):
        if fill_i is not None:
            break
        if after.high[i] >= entry:
            fill_i, fill_px = i, max(float(after.open[i]), entry) * (1 + sp)     # buy-stop fills with slippage
            break
    if fill_i is None:
        if len(after) >= FILL_BARS:
            rec.update(status="EXPIRED", outcome="not filled", r=0.0, exit_on=str(after.date[FILL_BARS - 1].date()))
        return rec
    rec.update(filled_on=str(after.date[fill_i].date()), fill_px=fill_px)
    risk = fill_px - stop
    if risk <= 0:
        rec.update(status="CLOSED", outcome="stop", exit_on=str(after.date[fill_i].date()), exit_px=fill_px, r=-1.0)
        return rec
    tp = fill_px + (t1 - entry)
    o, h, l, c = (after[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(after)
    atr = float(rec.get("atr") or np.nan)
    if not np.isfinite(atr):                                  # older records: estimate from the candles
        atr = float((after.high - after.low).head(14).mean())
    if rec.get("exit") == "trend":            # v4.5 trend ride: no target, break-even + 3-ATR trail
        r_mult, res, k, mfe, finished = manage.simulate_trend(o, h, l, c, fill_i, n, fill_px, stop, atr, cost,
                                                              detail=True, slip=sp)
    else:
        r_mult, res, k, mfe, finished = manage.simulate(o, h, l, c, fill_i, n, fill_px, stop, tp, hold, atr, cost,
                                                        detail=True, slip=sp)
    best = float(after.high[fill_i:k + 1].max())
    rec["best_pct"] = (best / fill_px - 1) * 100
    if not finished:
        rec.update(status="FILLED", half_banked=res == "target")   # still running
        return rec
    rec.update(status="CLOSED", outcome=res, exit_on=str(after.date[k].date()), exit_px=None, r=float(r_mult))
    return rec


def resolve(fetch_daily, path: str | None = None, max_n: int = 60) -> int:
    """Grade every OPEN / FILLED signal. fetch_daily(market, symbol) -> daily candles. Returns how many changed."""
    with _LOCK:
        rows = load(path)
    todo = [i for i, r in enumerate(rows) if r.get("status") in ("OPEN", "FILLED")][:max_n]
    changed = 0
    for i in todo:
        r = rows[i]
        try:
            new = resolve_one(r, fetch_daily(r.get("market", "crypto"), r["symbol"]))
        except Exception:
            continue
        if new != r:
            rows[i] = new
            changed += 1
    if changed:
        with _LOCK:
            cur = {x["id"]: x for x in load(path)}
            for i in todo:
                cur[rows[i]["id"]] = rows[i]
            save(list(cur.values()), path)
    return changed


def frame(path: str | None = None) -> pd.DataFrame:
    rows = load(path)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=FIELDS)


def scorecard(df: pd.DataFrame, by=("cls", "verdict")) -> pd.DataFrame:
    """Resolved (CLOSED) signals: count, hit rate with 95% range, average R, total R, profit factor."""
    if df is None or df.empty or "status" not in df:
        return pd.DataFrame()
    c = df[df.status == "CLOSED"].copy()
    if c.empty:
        return pd.DataFrame()
    c["r"] = pd.to_numeric(c.r, errors="coerce")
    out = []
    for keys, g in c.groupby(list(by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        n = len(g)
        wins = int((g.outcome == "target").sum())
        lo, hi = wilson(wins, n)
        gain, loss = g.r[g.r > 0].sum(), -g.r[g.r <= 0].sum()
        out.append(dict(zip(by, keys)) | dict(
            signals=n, hit_pct=wins / n * 100, range_95=f"{lo:.0f}-{hi:.0f}%", avg_r=g.r.mean(), total_r=g.r.sum(),
            profit_factor=gain / loss if loss > 0 else np.inf if gain > 0 else np.nan,
            judge="too few to judge" if n < MIN_JUDGE else ("working" if g.r.mean() > 0 else "not working")))
    return pd.DataFrame(out).sort_values("signals", ascending=False).reset_index(drop=True)


def summary(df: pd.DataFrame) -> dict:
    if df is None or df.empty or "status" not in df:
        return dict(total=0, open=0, closed=0, expired=0, hit=np.nan, avg_r=np.nan)
    c = df[df.status == "CLOSED"]
    r = pd.to_numeric(c.r, errors="coerce") if len(c) else pd.Series(dtype=float)
    return dict(total=len(df), open=int(df.status.isin(["OPEN", "FILLED"]).sum()), closed=len(c),
                expired=int((df.status == "EXPIRED").sum()),
                hit=float((c.outcome == "target").mean() * 100) if len(c) else np.nan,
                avg_r=float(r.mean()) if len(c) else np.nan)
