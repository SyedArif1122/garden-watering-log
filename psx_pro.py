"""PSX pro tools (v4.3): what a Karachi desk watches beyond single-stock charts.

* **Sector rotation** (relative-rotation style): each sector's strength vs the market basket and whether that
  strength is rising. Quadrants: LEADING (strong and rising), WEAKENING (strong, fading), LAGGING (weak and
  falling), IMPROVING (weak, turning up). Buy setups in LEADING / IMPROVING sectors work more often.
* **Live board scans** from ONE trading-board request: volume shockers (today's volume vs the 30-day average,
  adjusted for how much of the session has passed), stocks near the upper / lower price lock, opening gaps.
* **Fundamental guard rails** from the PSX screener: P/E, dividend yield, free float, market cap. Low free float
  = few shares really trade = easy to push around: flagged.

All functions take DataFrames, so they are tested offline; the downloads live in data.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LOCK_PCT = 10.0             # PSX daily price limit used across the app (setups.UPPER_LOCK); edit if PSX changes it
LOCK_MIN_RS = 1.0           # ...or this many rupees, whichever is larger (matters for stocks under Rs 10)
NEAR_LOCK = 1.5             # within this many % of the lock = "near lock"
SHOCK_X = 2.5               # volume this many times normal (pace-adjusted) = volume shocker
MIN_SHOCK_VALUE = 2_000_000.0  # PKR traded today before a shocker counts
LOW_FLOAT = 15.0            # free float under this % = flagged
GAP_PCT = 2.0               # open this many % above/below yesterday's close = gap
RS_BARS = 63                # strength look-back (about 3 months)
MOM_BARS = 10               # how fast the strength is changing
QUADRANT_TONE = {"LEADING": "buy", "IMPROVING": "wait", "WEAKENING": "hold", "LAGGING": "sell"}


def _closes(frames: dict) -> pd.DataFrame:
    cols = {}
    for sym, df in frames.items():
        if df is None or len(df) < 30:
            continue
        s = df.assign(date=pd.to_datetime(df["date"]).dt.normalize()).drop_duplicates("date")
        cols[sym] = s.set_index("date")["close"].astype(float)
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def sector_rotation(frames: dict, sectors: dict, bench: pd.DataFrame | None = None,
                    min_members: int = 2) -> pd.DataFrame:
    """frames: {symbol: daily candles}; sectors: {symbol: sector}. One row per sector:
    sector, members, rs (strength vs market, 100 = in line), momentum (change of rs, 100 = flat), quadrant,
    ret_20 (% in 20 days), leaders (best 3 members)."""
    px = _closes(frames)
    if px.empty:
        return pd.DataFrame()
    rets = px.pct_change().clip(-0.2, 0.2)
    if bench is not None and len(bench) > 30:
        b = bench.assign(date=pd.to_datetime(bench["date"]).dt.normalize()).drop_duplicates("date")
        mkt = b.set_index("date")["close"].astype(float).pct_change().reindex(rets.index).fillna(0)
    else:
        mkt = rets.mean(axis=1).fillna(0)
    mkt_idx = (1 + mkt).cumprod()
    out = []
    groups: dict = {}
    for sym in px.columns:
        sec = (sectors or {}).get(sym, "") or "Other"
        groups.setdefault(sec, []).append(sym)
    for sec, syms in groups.items():
        if len(syms) < min_members:
            continue
        sec_idx = (1 + rets[syms].mean(axis=1, skipna=True).fillna(0)).cumprod()
        ratio = (sec_idx / mkt_idx)
        rs_line = ratio / ratio.rolling(RS_BARS, min_periods=20).mean() * 100
        rs = rs_line.iloc[-1]
        mom = rs_line.iloc[-1] / rs_line.iloc[-1 - MOM_BARS] * 100 if len(rs_line) > MOM_BARS else np.nan
        if not (np.isfinite(rs) and np.isfinite(mom)):
            continue
        quad = ("LEADING" if rs >= 100 and mom >= 100 else "WEAKENING" if rs >= 100 else
                "IMPROVING" if mom >= 100 else "LAGGING")
        r20 = {s: (px[s].dropna().iloc[-1] / px[s].dropna().iloc[-21] - 1) * 100
               for s in syms if px[s].dropna().size > 21}
        lead = sorted(r20, key=r20.get, reverse=True)[:3]
        out.append(dict(sector=sec, members=len(syms), rs=float(rs), momentum=float(mom), quadrant=quad,
                        ret_20=float(np.nanmean(list(r20.values()))) if r20 else np.nan,
                        leaders=", ".join(f"{s} {r20[s]:+.0f}%" for s in lead)))
    df = pd.DataFrame(out)
    if df.empty:
        return df
    order = {"LEADING": 0, "IMPROVING": 1, "WEAKENING": 2, "LAGGING": 3}
    return df.assign(_o=df.quadrant.map(order)).sort_values(["_o", "rs"], ascending=[True, False]) \
             .drop(columns="_o").reset_index(drop=True)


def sector_of_quadrant(rot: pd.DataFrame) -> dict:
    """{sector: quadrant} for tagging signals."""
    return {} if rot is None or rot.empty else dict(zip(rot.sector, rot.quadrant))


def board_scan(board: pd.DataFrame, screener: pd.DataFrame | None = None, session_frac: float = 1.0,
               lock_pct: float = LOCK_PCT) -> pd.DataFrame:
    """One row per symbol on the live board with: price, change %, gap %, volume, value (PKR), rel_vol (vs the
    30-day average, pace-adjusted), and flags: VOLUME SHOCK, NEAR UPPER LOCK, UPPER LOCK, NEAR LOWER LOCK,
    LOWER LOCK, GAP UP, GAP DOWN."""
    if board is None or board.empty:
        return pd.DataFrame()
    b = board.copy()
    price = pd.to_numeric(b.get("current"), errors="coerce")
    ldcp = pd.to_numeric(b.get("ldcp"), errors="coerce")
    op = pd.to_numeric(b.get("open"), errors="coerce") if "open" in b else pd.Series(np.nan, index=b.index)
    vol = pd.to_numeric(b.get("volume"), errors="coerce")
    out = pd.DataFrame(index=b.index.rename("symbol"))
    out["price"] = price
    out["chg_pct"] = (price / ldcp.where(ldcp > 0) - 1) * 100
    out["gap_pct"] = (op / ldcp.where(ldcp > 0) - 1) * 100
    out["volume"] = vol
    out["value"] = vol * price
    frac = min(1.0, max(0.1, float(session_frac or 1.0)))
    if screener is not None and len(screener) and "volume_avg_30d" in screener:
        avg = pd.to_numeric(screener["volume_avg_30d"], errors="coerce").reindex(out.index)
        out["rel_vol"] = vol / (avg * frac).where(avg > 0)
        for c in ("pe_ratio", "dividend_yield", "free_float", "market_cap"):
            if c in screener:
                out[c] = pd.to_numeric(screener[c], errors="coerce").reindex(out.index)
    else:
        out["rel_vol"] = np.nan
    # the lock is the larger of LOCK_PCT % and LOCK_MIN_RS rupees (a Rs 6 stock can move Rs 1 = 16.7%)
    out["lock_pct"] = np.fmax(lock_pct, LOCK_MIN_RS / ldcp.where(ldcp > 0) * 100).fillna(lock_pct)
    flags = []
    for r in out.itertuples():
        lp = r.lock_pct
        f = []
        if np.isfinite(r.rel_vol) and r.rel_vol >= SHOCK_X and (r.value or 0) >= MIN_SHOCK_VALUE:
            f.append("VOLUME SHOCK")
        ch = r.chg_pct
        if np.isfinite(ch):
            if ch >= lp - 0.05:
                f.append("UPPER LOCK")
            elif ch >= lp - NEAR_LOCK:
                f.append("NEAR UPPER LOCK")
            elif ch <= -lp + 0.05:
                f.append("LOWER LOCK")
            elif ch <= -lp + NEAR_LOCK:
                f.append("NEAR LOWER LOCK")
        if np.isfinite(r.gap_pct) and abs(r.gap_pct) >= GAP_PCT:
            f.append("GAP UP" if r.gap_pct > 0 else "GAP DOWN")
        flags.append(f)
    out["flags"] = flags
    return out


def shockers(scan: pd.DataFrame, k: int = 15) -> pd.DataFrame:
    if scan is None or scan.empty:
        return pd.DataFrame()
    m = scan["flags"].apply(lambda f: "VOLUME SHOCK" in f)
    return scan[m].sort_values("rel_vol", ascending=False).head(k)


def locks(scan: pd.DataFrame) -> pd.DataFrame:
    if scan is None or scan.empty:
        return pd.DataFrame()
    m = scan["flags"].apply(lambda f: any("LOCK" in x for x in f))
    return scan[m].sort_values("chg_pct", ascending=False)


def guard_rails(row: dict) -> list[str]:
    """Plain warnings from screener fundamentals for one stock."""
    w = []
    ff = row.get("free_float", np.nan)
    if np.isfinite(ff) and ff < LOW_FLOAT:
        w.append(f"free float only {ff:.0f}%: few shares trade, price is easy to push around")
    pe = row.get("pe_ratio", np.nan)
    if np.isfinite(pe) and (pe < 0 or pe > 40):
        w.append("losses (negative P/E)" if pe < 0 else f"P/E {pe:.0f}: expensive")
    return w


def lock_note(chg_pct: float, lock_pct: float = LOCK_PCT) -> str:
    """What a lock means for a buy order on PSX."""
    if not np.isfinite(chg_pct):
        return ""
    if chg_pct >= lock_pct - 0.05:
        return ("At the upper lock: only buyers, almost no sellers. A new buy order is unlikely to fill today and "
                "the next open often gaps (either way). Don't chase.")
    if chg_pct >= lock_pct - NEAR_LOCK:
        return "Close to the upper lock: little room left today; a limit order near the lock rarely pays."
    if chg_pct <= -lock_pct + NEAR_LOCK:
        return "At/near the lower lock: sellers can't get out. Never 'catch' a lower-locked stock."
    return ""
