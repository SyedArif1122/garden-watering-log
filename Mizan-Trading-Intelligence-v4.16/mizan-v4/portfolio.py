"""Shared portfolio, trade journal and risk maths for Mizan (PSX + Binance Spot).

Pure Python/pandas: no Streamlit and no network, so everything here is testable offline.

Sources are always labelled:
    "manual"             typed in by you
    "meezan-statement"   imported from a statement/CSV you exported yourself (not broker-confirmed)
    "binance"            read from the Binance account API at view time (broker-confirmed, never stored)

PKR and USDT balances are never added together silently: a combined total is only shown
with the USDT->PKR rate that was used, and that rate is labelled as user-entered.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mizan_data", "portfolio.json")
_LOCK = threading.Lock()

SOURCES = {
    "manual": "Manual entry",
    "meezan-statement": "Meezan statement import (not broker-confirmed)",
    "binance": "Binance API (broker-confirmed)",
}
CURRENCY = {"psx": "PKR", "crypto": "USDT"}


def _path() -> str:
    return os.environ.get("MIZAN_PORTFOLIO_FILE") or DEFAULT_FILE


def empty_book() -> dict:
    return {
        "version": 1,
        "settings": {"psx_capital": 100_000.0, "crypto_capital": 0.0, "usdt_pkr": 0.0,
                     "usdt_pkr_set_at": 0.0, "max_risk_pct": 0.5, "max_daily_loss_pct": 2.0},
        "holdings": [],
        "trades": [],
    }


def load() -> dict:
    p = _path()
    with _LOCK:
        try:
            with open(p, encoding="utf-8") as f:
                book = json.load(f)
        except (OSError, ValueError):
            return empty_book()
    base = empty_book()
    base["settings"].update(book.get("settings") or {})
    base["holdings"] = [h for h in book.get("holdings") or [] if h.get("source") != "binance"]
    base["trades"] = list(book.get("trades") or [])
    return base


def save(book: dict) -> None:
    """Atomic write. Broker-confirmed Binance rows are never written to disk."""
    p = _path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    clean = dict(book)
    clean["holdings"] = [h for h in book.get("holdings", []) if h.get("source") != "binance"]
    with _LOCK:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean, f, indent=1, default=str)
        os.replace(tmp, p)


# ----------------------------------------------------------------------------
# Holdings
# ----------------------------------------------------------------------------
def _num(x, default=np.nan) -> float:
    try:
        v = float(str(x).replace(",", "").strip())
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def add_holding(book: dict, market: str, symbol: str, qty: float, avg_cost: float,
                source: str = "manual", note: str = "") -> dict:
    if market not in CURRENCY:
        raise ValueError("market must be 'psx' or 'crypto'")
    if source not in SOURCES:
        raise ValueError(f"unknown source {source}")
    qty, avg_cost = _num(qty), _num(avg_cost)
    if not (qty > 0 and avg_cost > 0):
        raise ValueError("Quantity and average cost must be positive numbers.")
    row = dict(id=uuid.uuid4().hex[:10], market=market, symbol=symbol.upper().strip(), qty=qty,
               avg_cost=avg_cost, currency=CURRENCY[market], source=source, note=note,
               added=time.time())
    book["holdings"].append(row)
    return row


def remove_holding(book: dict, hid: str) -> None:
    book["holdings"] = [h for h in book["holdings"] if h.get("id") != hid]


_COLS = {
    "symbol": ("symbol", "scrip", "security", "ticker", "stock", "script", "company symbol"),
    "qty": ("qty", "quantity", "holding", "holdings", "shares", "balance", "volume", "units", "free balance"),
    "avg_cost": ("avg cost", "average cost", "avg price", "average price", "avg rate", "cost price",
                 "average rate", "buy avg", "rate", "cost"),
}


def parse_statement(df: pd.DataFrame) -> pd.DataFrame:
    """Map a holdings CSV/Excel export (Meezan, CDC, any broker) to symbol / qty / avg_cost.

    Column names are matched loosely. Rows without a symbol or a positive quantity are dropped.
    Raises ValueError naming the missing column when the file can't be understood.
    """
    norm = {c: " ".join(str(c).lower().replace("_", " ").replace(".", " ").split()) for c in df.columns}
    pick = {}
    for want, names in _COLS.items():
        for c, n in norm.items():
            if n in names and c not in pick.values():
                pick[want] = c
                break
        if want not in pick:
            for c, n in norm.items():          # looser: column contains the word
                if any(k in n for k in names) and c not in pick.values():
                    pick[want] = c
                    break
    missing = [k for k in ("symbol", "qty") if k not in pick]
    if missing:
        raise ValueError(f"Couldn't find a column for {', '.join(missing)}. "
                         f"Columns in the file: {', '.join(map(str, df.columns))}")
    out = pd.DataFrame({
        "symbol": df[pick["symbol"]].astype(str).str.upper().str.strip(),
        "qty": df[pick["qty"]].map(_num),
        "avg_cost": df[pick["avg_cost"]].map(_num) if "avg_cost" in pick else np.nan,
    })
    out = out[(out.symbol.str.len() > 0) & (out.symbol != "NAN") & (out.qty > 0)]
    return out.reset_index(drop=True)


def binance_holdings(balances: list[dict], prices: dict[str, float],
                     min_value: float = 1.0) -> list[dict]:
    """Turn Binance account balances into holding rows (broker-confirmed; avg cost unknown)."""
    rows = []
    for b in balances or []:
        asset = str(b.get("asset", "")).upper()
        qty = _num(b.get("free", 0), 0.0) + _num(b.get("locked", 0), 0.0)
        if qty <= 0:
            continue
        px_ = 1.0 if asset in ("USDT", "USDC", "FDUSD") else prices.get(asset, np.nan)
        if np.isfinite(px_) and qty * px_ < min_value:
            continue
        rows.append(dict(id=f"bn-{asset}", market="crypto", symbol=asset, qty=qty, avg_cost=np.nan,
                         currency="USDT", source="binance", note="free + locked", added=time.time()))
    return rows


def valuation(holdings: list[dict], prices: dict[tuple[str, str], dict]) -> pd.DataFrame:
    """One row per holding with live value and unrealised P&L.

    prices: {(market, symbol): {"price": float, "source": str, "time": float}}.
    A missing price leaves value as NaN and says so in price_source; nothing is guessed.
    """
    cols = ["id", "market", "symbol", "qty", "avg_cost", "currency", "source", "price", "price_source",
            "price_time", "cost", "value", "upnl", "upnl_pct"]
    if not holdings:
        return pd.DataFrame(columns=cols)
    rows = []
    for h in holdings:
        p = prices.get((h["market"], h["symbol"])) or {}
        price = _num(p.get("price"))
        if h["market"] == "crypto" and h["symbol"] in ("USDT",):
            price, p = 1.0, {"source": "stable 1:1", "time": time.time()}
        cost = h["qty"] * h["avg_cost"] if np.isfinite(_num(h.get("avg_cost"))) else np.nan
        value = h["qty"] * price if np.isfinite(price) else np.nan
        upnl = value - cost if np.isfinite(value) and np.isfinite(cost) else np.nan
        rows.append(dict(id=h.get("id"), market=h["market"], symbol=h["symbol"], qty=h["qty"],
                         avg_cost=_num(h.get("avg_cost")), currency=h["currency"], source=h["source"],
                         price=price, price_source=p.get("source", "unavailable"),
                         price_time=p.get("time", np.nan), cost=cost, value=value, upnl=upnl,
                         upnl_pct=upnl / cost * 100 if np.isfinite(upnl) and cost else np.nan))
    return pd.DataFrame(rows, columns=cols)


# ----------------------------------------------------------------------------
# Trade journal
# ----------------------------------------------------------------------------
def add_trade(book: dict, market: str, symbol: str, qty: float, entry: float, stop: float,
              target: float = np.nan, fees: float = 0.0, opened: str | None = None,
              style: str = "Swing", note: str = "") -> dict:
    qty, entry, stop = _num(qty), _num(entry), _num(stop)
    if not (qty > 0 and entry > 0 and stop > 0):
        raise ValueError("Quantity, entry and stop must be positive.")
    if stop >= entry:
        raise ValueError("Long-only: the stop must be below the entry.")
    t = dict(id=uuid.uuid4().hex[:10], market=market, symbol=symbol.upper().strip(), qty=qty, entry=entry,
             stop=stop, target=_num(target), fees=_num(fees, 0.0), style=style, note=note,
             currency=CURRENCY[market], opened=opened or pd.Timestamp.now(tz="Asia/Karachi").isoformat(),
             exit=np.nan, closed=None, status="open")
    book["trades"].append(t)
    return t


def close_trade(book: dict, tid: str, exit_price: float, extra_fees: float = 0.0,
                closed: str | None = None) -> dict:
    exit_price = _num(exit_price)
    if not exit_price > 0:
        raise ValueError("Exit price must be positive.")
    for t in book["trades"]:
        if t["id"] == tid:
            if t.get("status") == "closed":
                raise ValueError("Trade is already closed.")
            t.update(exit=exit_price, fees=_num(t.get("fees"), 0.0) + _num(extra_fees, 0.0), status="closed",
                     closed=closed or pd.Timestamp.now(tz="Asia/Karachi").isoformat())
            return t
    raise KeyError(tid)


def delete_trade(book: dict, tid: str) -> None:
    book["trades"] = [t for t in book["trades"] if t["id"] != tid]


def trades_frame(book: dict) -> pd.DataFrame:
    cols = ["id", "market", "symbol", "style", "qty", "entry", "stop", "target", "exit", "fees", "currency",
            "opened", "closed", "status", "risk", "pnl", "r_multiple", "note"]
    if not book.get("trades"):
        return pd.DataFrame(columns=cols)
    t = pd.DataFrame(book["trades"])
    for c in ("qty", "entry", "stop", "target", "exit", "fees"):
        t[c] = pd.to_numeric(t.get(c), errors="coerce")
    t["fees"] = t["fees"].fillna(0.0)
    t["risk"] = (t.entry - t.stop) * t.qty
    t["pnl"] = np.where(t.status == "closed", (t.exit - t.entry) * t.qty - t.fees, np.nan)
    t["r_multiple"] = t.pnl / t.risk.replace(0, np.nan)
    for c in cols:
        if c not in t:
            t[c] = np.nan
    return t[cols]


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    """(max drawdown as a positive amount, as a percent of the running peak)."""
    e = pd.Series(equity, dtype="float64").dropna()
    if e.empty:
        return 0.0, 0.0
    peak = e.cummax()
    dd = peak - e
    i = int(dd.values.argmax())
    pct = float(dd.iloc[i] / peak.iloc[i] * 100) if peak.iloc[i] > 0 else 0.0
    return float(dd.iloc[i]), pct


@dataclass
class Stats:
    closed: int
    open: int
    wins: int
    win_rate: float
    avg_r: float
    expectancy: float
    profit_factor: float
    realized: float
    best: float
    worst: float
    max_dd: float
    max_dd_pct: float
    open_risk: float


def stats(trades: pd.DataFrame, market: str, start_capital: float) -> tuple[Stats, pd.DataFrame]:
    """Performance for one market (one currency). Returns stats and the equity curve by close date."""
    t = trades[trades.market == market] if len(trades) else trades
    c = t[t.status == "closed"].copy() if len(t) else t
    o = t[t.status == "open"] if len(t) else t
    curve = pd.DataFrame(columns=["date", "equity", "pnl"])
    if len(c):
        c["date"] = pd.to_datetime(c.closed, errors="coerce", utc=True).dt.tz_convert("Asia/Karachi").dt.date
        daily = c.groupby("date").pnl.sum().sort_index()
        curve = pd.DataFrame({"date": list(daily.index), "pnl": daily.values})
        curve["equity"] = start_capital + curve.pnl.cumsum()
        start = pd.DataFrame({"date": [curve.date.iloc[0] - pd.Timedelta(days=1)], "pnl": [0.0],
                              "equity": [start_capital]})
        curve = pd.concat([start, curve], ignore_index=True)
    wins = int((c.pnl > 0).sum()) if len(c) else 0
    gross_w = float(c.pnl[c.pnl > 0].sum()) if len(c) else 0.0
    gross_l = float(-c.pnl[c.pnl <= 0].sum()) if len(c) else 0.0
    dd, ddp = max_drawdown(curve.equity) if len(curve) else (0.0, 0.0)
    s = Stats(
        closed=len(c), open=len(o), wins=wins,
        win_rate=wins / len(c) * 100 if len(c) else np.nan,
        avg_r=float(c.r_multiple.mean()) if len(c) else np.nan,
        expectancy=float(c.pnl.mean()) if len(c) else np.nan,
        profit_factor=gross_w / gross_l if gross_l > 0 else (np.inf if gross_w > 0 else np.nan),
        realized=float(c.pnl.sum()) if len(c) else 0.0,
        best=float(c.pnl.max()) if len(c) else np.nan,
        worst=float(c.pnl.min()) if len(c) else np.nan,
        max_dd=dd, max_dd_pct=ddp,
        open_risk=float(o.risk.sum()) if len(o) else 0.0,
    )
    return s, curve


# ----------------------------------------------------------------------------
# Position sizing
# ----------------------------------------------------------------------------
@dataclass
class Size:
    qty: float
    risk_amount: float          # the budget you allowed
    risk_per_unit: float        # entry - stop + round-trip costs per unit
    actual_risk: float          # qty * risk_per_unit (<= budget)
    position_value: float
    fees_est: float
    rr: float                   # reward:risk to target after costs
    capped_by: str              # "", "max position", "cash", "lot size"
    reason: str                 # empty when qty > 0, else why it is zero


def position_size(capital: float, risk_pct: float, entry: float, stop: float, target: float = np.nan,
                  cost_per_side: float = 0.0, max_pos_pct: float = 100.0, cash: float = np.inf,
                  fractional: bool = False, step: float = 1.0, min_notional: float = 0.0,
                  max_risk_amount: float = np.inf) -> Size:
    """Quantity = risk budget / (entry - stop + costs), then capped and rounded DOWN.

    Long only. cost_per_side is a fraction (0.002 = 0.2%) applied to entry and exit.
    For PSX use fractional=False and step = market lot (1 share on the ready market).
    For Binance pass the pair's LOT_SIZE stepSize and NOTIONAL minimum.
    """
    capital, entry, stop = _num(capital), _num(entry), _num(stop)
    budget = min(capital * risk_pct / 100 if capital > 0 else 0.0, max_risk_amount)
    zero = lambda why: Size(0.0, budget, np.nan, 0.0, 0.0, 0.0, np.nan, "", why)  # noqa: E731
    if not (entry > 0 and stop > 0):
        return zero("Entry and stop must be positive.")
    if stop >= entry:
        return zero("Stop must be below entry (long only).")
    rpu = (entry - stop) + cost_per_side * (entry + stop)
    qty = budget / rpu
    capped = ""
    caps = [("max position", capital * max_pos_pct / 100 / (entry * (1 + cost_per_side))),
            ("cash", cash / (entry * (1 + cost_per_side)) if np.isfinite(cash) else np.inf)]
    for name, cap in caps:
        if cap < qty:
            qty, capped = cap, name
    step = step if step and step > 0 else (1e-8 if fractional else 1.0)
    rounded = math.floor(qty / step + 1e-9) * step
    rounded = round(rounded, 10)
    if rounded <= 0:
        return zero(f"Risk budget too small for one {'step' if fractional else 'share'} at this stop distance.")
    if rounded * entry < min_notional:
        return zero(f"Order value {rounded * entry:,.2f} is below the exchange minimum {min_notional:,.2f}.")
    fees = cost_per_side * entry * rounded + cost_per_side * stop * rounded
    tgt = _num(target)
    rr = ((tgt - entry) - cost_per_side * (entry + tgt)) / rpu if np.isfinite(tgt) and tgt > entry else np.nan
    return Size(rounded, budget, rpu, rounded * rpu, rounded * entry, fees, rr, capped, "")


def combined_total(pkr: float, usdt: float, usdt_pkr: float) -> float:
    """PKR + USDT converted at the user's rate. NaN if no rate was set (never guessed)."""
    if not (usdt_pkr and usdt_pkr > 0):
        return np.nan if usdt else pkr
    return pkr + usdt * usdt_pkr
