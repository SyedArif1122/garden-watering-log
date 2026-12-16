"""Signal lifecycle (v4.7): a BUY that leaves "Top setups now" is never silently gone.

Before v4.7 the Top setups list was rebuilt from scratch on every refresh. When a plan stopped qualifying (the
stop was hit, T1 was hit, or the engine score fell from Buy to Exit / avoid as on PORTAL on 13 Dec 2026) the
card just vanished, so it looked like the signal had been "removed", with no word on what to do with the trade.

Now every plan shown in the list is remembered (symbol, planner, entry, stop, T1, when first shown) and, when it
leaves the list, the reason is recorded and shown for KEEP_DAYS days:

    STOP HIT          live price at or under the stop             -> the trade is over: be out
    TARGET 1 HIT      live price (or the day's high) reached T1   -> book / manage per the plan
    PLAN CANCELLED    the planner no longer says BUY (score fell, -> if you bought: the reason to exit is now
                      pump guard, market risk-off ...)                stronger than the reason you bought; exit or
                                                                       tighten the stop to the last swing low
    OUT-RANKED        still a BUY, just not in the top list      -> nothing changed: keep following the plan

Storage: mizan_data/setup_memory.json (MIZAN_MEMORY to change it). Pure functions + a tiny JSON store, so it is
unit-tested (tests/test_guards.py). On free hosting the file is lost when the app restarts (DEPLOY.md);
the Pro journal (journal.py) has the same limit.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time

import numpy as np
import pandas as pd

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mizan_data", "setup_memory.json")
KEEP_DAYS = 7
_LOCK = threading.Lock()
ADVICE = {
    "STOP HIT": "Stop reached: the trade is over. If you are still in, sell; don't move the stop down.",
    "TARGET 1 HIT": "T1 reached: book part of the position and move the stop to your entry.",
    "PLAN CANCELLED": "The planner no longer says BUY. If you bought, exit or tighten the stop to the last swing "
                      "low; don't add.",
    "OUT-RANKED": "Still a valid BUY, just ranked lower now. Nothing changed: keep following the plan.",
}


def _path(path: str | None = None) -> str:
    return path or os.environ.get("MIZAN_MEMORY") or DEFAULT_FILE


def load(path: str | None = None) -> dict:
    try:
        with open(_path(path), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save(mem: dict, path: str | None = None) -> None:
    p = _path(path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(mem, f, default=float)
    os.replace(tmp, p)


def _f(x) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _key(market: str, symbol: str, source: str) -> str:
    return f"{market}:{symbol}:{source}"


def reason_for(rec: dict, row: dict | None, still_buy: bool) -> str:
    """Why a remembered plan is no longer in the list. `row` = the symbol's current radar row (or None)."""
    row = row or {}
    price = _f(row.get("live_price"))
    if not np.isfinite(price):
        price = _f(row.get("close"))
    hi = np.nanmax([_f(row.get("live_high")), price, _f(rec.get("best"))])
    stop, t1 = _f(rec.get("stop")), _f(rec.get("t1"))
    if np.isfinite(price) and np.isfinite(stop) and price <= stop:
        return "STOP HIT"
    if np.isfinite(hi) and np.isfinite(t1) and hi >= t1:
        return "TARGET 1 HIT"
    if not still_buy:
        return "PLAN CANCELLED"
    return "OUT-RANKED"


def update(shown: pd.DataFrame, radar: pd.DataFrame, scored: pd.DataFrame | None, market: str,
           now: float | None = None, path: str | None = None) -> list[dict]:
    """Remember what is shown now; close out what left. Returns the recently closed records (newest first)."""
    now = time.time() if now is None else now
    with _LOCK:
        mem = load(path)
        live_keys = set()
        rows = {} if radar is None or radar.empty else {r["symbol"]: r for r in radar.to_dict("records")}
        buys = set()
        if scored is not None and not scored.empty:
            buys = {(s, src) for s, src in zip(scored.symbol, scored.source)}
        for r in ([] if shown is None or shown.empty else shown.to_dict("records")):
            k = _key(market, r["symbol"], r.get("source", ""))
            live_keys.add(k)
            rec = mem.get(k)
            price = _f(r.get("live_price"))
            if rec is None or rec.get("closed"):
                rec = dict(symbol=r["symbol"], source=r.get("source", ""), setup=str(r.get("setup", "")),
                           market=market, entry=_f(r.get("p_entry")), stop=_f(r.get("p_stop")),
                           t1=_f(r.get("p_t1")), first=now, best=price)
            rec.update(last=now, last_price=price, status=str(r.get("status", "")), closed=False,
                       best=np.nanmax([_f(rec.get("best")), price, _f(r.get("live_high"))]))
            mem[k] = rec
        for k, rec in list(mem.items()):
            if not k.startswith(f"{market}:"):
                continue
            if rec.get("closed"):
                if now - rec.get("closed_at", now) > KEEP_DAYS * 86400:
                    del mem[k]
                continue
            if k in live_keys:
                continue
            row = rows.get(rec["symbol"])
            still = (rec["symbol"], rec.get("source", "")) in buys
            why = reason_for(rec, row, still)
            price = _f((row or {}).get("live_price"))
            price = price if np.isfinite(price) else _f((row or {}).get("close"))
            extra = ""
            if why == "PLAN CANCELLED" and row is not None:
                extra = str(row.get("guard_why") or "") or (f"signal now {row.get('signal')}" if row.get("signal") else "")
            rec.update(closed=True, closed_at=now, reason=why, detail=extra, exit_price=price,
                       move_pct=(price / rec["entry"] - 1) * 100 if np.isfinite(price) and _f(rec.get("entry")) > 0
                       else np.nan)
        save(mem, path)
    out = [r for k, r in mem.items() if k.startswith(f"{market}:") and r.get("closed")]
    return sorted(out, key=lambda r: r.get("closed_at", 0), reverse=True)


def line(rec: dict) -> str:
    """One plain line for the UI / alerts."""
    mv = rec.get("move_pct")
    mv = f" ({mv:+.1f}% from entry)" if isinstance(mv, (int, float)) and np.isfinite(mv) else ""
    det = f": {rec['detail']}" if rec.get("detail") else ""
    when = time.strftime("%d %b %H:%M", time.localtime(rec.get("closed_at", 0)))
    return (f"{rec['symbol']} ({rec.get('source', '')}) left the list {when}: {rec.get('reason', '')}{det}{mv}. "
            f"{ADVICE.get(rec.get('reason', ''), '')}")
