"""Pre-move watchlist (v4.2): coins that are LOADING UP before a move, not coins that already moved.

The rest of Mizan plans entries from completed DAILY candles and drops coins that have already run
(EXTENDED / AT TARGET 1). That is correct for tested plans, but it means a quiet coin that is about to
break out never appears until it is up 12%+. This module looks for the conditions that usually come
first, on every Binance spot USDT coin, on 1-hour candles:

    coil     30  Bollinger Bands inside the Keltner Channels (TTM squeeze ON, not yet released) and
                 band width near its tightest of the last ~3 weeks
    accum    25  OBV and Chaikin Money Flow rising while price stays flat (buyers absorbing quietly)
    wake     25  last 3 hours' volume 2-3x the normal hourly volume while price has barely moved
    base     20  a tight range over the last 2 days, higher lows, price in the upper half of the range
    + sentiment  up to +20 from sentiment.py (Binance futures/Launchpool/airdrop/listing news, CoinGecko
                 trending). A delisting / Monitoring Tag notice removes the coin.

Rejected on purpose: coins already up more than MAX_24H_MOVE % in 24 h, coins more than CHASE_PCT %
above their breakout level, and coins in a 1-hour downtrend. Waiting for those is the opposite of early.

Statuses: LOADING (conditions building) -> READY (3+ checks, price within READY_PCT % of the breakout)
-> BREAKING OUT (crossed the breakout level in the last BREAKOUT_BARS candles) ; FAILED (closed below the
invalidation level, dropped).

This is an EARLY WATCH, NOT A BACKTESTED PLAN. Most coins on the list will not move much: it narrows
hundreds of coins to the few worth watching. Size small and respect the invalidation level.

Pure functions except `scan` (takes fetchers as arguments) and `Watcher` (background thread, no Streamlit).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
WEIGHTS = dict(coil=30, accum=25, wake=25, base=20)        # sums to 100
INTERVAL = "1h"
BARS = 500                    # 1h candles per coin (~3 weeks)
MIN_BARS = 120                # fewer than this: not enough history to judge a coil
BASE_BARS = 48                # the base = the last 2 days
RECENT_BARS = 12              # "higher low" = the low of the last 12 h above the low of the base before it
WAKE_BARS = 3                 # "volume waking up" looks at the last 3 candles
NORMAL_BARS = 72              # ...against the median hourly volume of the 3 days before
MAX_BASE_WIDTH = 15.0         # base wider than this % is not a coil
MAX_24H_MOVE = 8.0            # already up more than this in 24 h: missed, rejected
CHASE_PCT = 3.0               # more than this % above the breakout level: missed, rejected
READY_PCT = 3.0               # within this % below the breakout level = READY (with 3+ checks)
BREAKOUT_BARS = 2             # crossed the breakout level within this many candles = BREAKING OUT
CHECK_PASS = 0.6              # a part counts as a "check met" at or above this
MIN_SCORE = 45.0              # below this (and under 2 checks) the coin is QUIET and not listed
MIN_QUOTE_VOL = 1_000_000.0   # USD traded in 24 h
MAX_COINS = 300               # most coins checked per scan
WORKERS = 8
REFRESH_S = 15 * 60           # the in-app watcher rescans every 15 minutes

STATUS_ORDER = {"BREAKING OUT": 0, "READY": 1, "LOADING": 2, "QUIET": 7, "FAILED": 8, "MISSED": 9, "DOWNTREND": 9}
STATUS_TONE = {"BREAKING OUT": "buy", "READY": "buy", "LOADING": "wait", "QUIET": "", "FAILED": "sell",
               "MISSED": "", "DOWNTREND": "sell"}
SHOWN = ("BREAKING OUT", "READY", "LOADING")


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x))) if np.isfinite(x) else 0.0


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------
def prepare(bars: pd.DataFrame) -> pd.DataFrame:
    d = bars.copy().reset_index(drop=True)
    c, h, l, v = d.close.astype(float), d.high.astype(float), d.low.astype(float), d.volume.astype(float)
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["ema50"] = c.ewm(span=50, adjust=False).mean()
    d["ema200"] = c.ewm(span=200, adjust=False).mean()
    m20, sd = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    d["bb_up"], d["bb_lo"] = m20 + 2 * sd, m20 - 2 * sd
    d["kc_up"], d["kc_lo"] = d.ema20 + 1.5 * d.atr, d.ema20 - 1.5 * d.atr
    d["squeeze_on"] = (d.bb_up < d.kc_up) & (d.bb_lo > d.kc_lo)
    d["bw"] = (d.bb_up - d.bb_lo) / m20
    d["bw_pct"] = d.bw.rolling(300, min_periods=100).rank(pct=True)
    d["obv"] = (np.sign(c.diff()).fillna(0) * v).cumsum()
    rng = (h - l).replace(0, np.nan)
    mfv = ((c - l) - (h - c)) / rng * v
    d["cmf"] = mfv.fillna(0).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    return d


def _squeeze_run(on: pd.Series) -> int:
    n = 0
    for x in reversed(on.tolist()):
        if not x:
            break
        n += 1
    return n


# ---------------------------------------------------------------------------
# Score one coin
# ---------------------------------------------------------------------------
def evaluate(bars: pd.DataFrame, symbol: str = "", chg24: float | None = None, sentiment: dict | None = None) -> dict:
    """Score one coin from completed 1h candles. Returns a dict with status, score, parts, levels, reasons."""
    out = dict(symbol=symbol, status="QUIET", score=0.0, checks=0, price=np.nan, breakout=np.nan,
               invalid=np.nan, to_breakout_pct=np.nan, chg24=np.nan, rel_vol=np.nan, squeeze_bars=0,
               base_width=np.nan, cmf=np.nan, sent_points=0.0, sent_labels=[], why=[], warn=[],
               coil=0.0, accum=0.0, wake=0.0, base=0.0)
    if bars is None or len(bars) < MIN_BARS:
        out["warn"] = ["Too little 1h history"]
        return out
    d = prepare(bars)
    r = d.iloc[-1]
    c = float(r.close)
    out["price"] = c
    atr = float(r.atr) if np.isfinite(r.atr) and r.atr > 0 else c * 0.01

    # 24 h move (from the ticker when given, else from the candles)
    if chg24 is None or not np.isfinite(chg24):
        chg24 = (c / float(d.close.iloc[-25]) - 1) * 100 if len(d) > 25 else np.nan
    out["chg24"] = chg24

    # Base: the last BASE_BARS candles BEFORE the last WAKE_BARS (so a fresh push doesn't widen it)
    base = d.iloc[-(BASE_BARS + WAKE_BARS):-WAKE_BARS] if len(d) > BASE_BARS + WAKE_BARS else d.iloc[:-WAKE_BARS]
    b_hi, b_lo = float(base.high.max()), float(base.low.min())
    width = (b_hi / b_lo - 1) * 100 if b_lo > 0 else np.nan
    out["base_width"] = width
    breakout = b_hi
    recent_lo = float(d.low.iloc[-RECENT_BARS:].min())
    earlier_lo = float(d.low.iloc[-(BASE_BARS + WAKE_BARS):-RECENT_BARS].min())
    higher_low = recent_lo > earlier_lo
    invalid = min(recent_lo, b_lo + 0.25 * (b_hi - b_lo)) - 0.25 * atr
    out.update(breakout=breakout, invalid=invalid, to_breakout_pct=(breakout / c - 1) * 100)

    # Sentiment
    s = (sentiment or {}).get(symbol) or {}
    if s.get("warn"):
        out.update(status="FAILED", warn=["Binance notice: " + ", ".join(s.get("labels", []))])
        return out
    out["sent_points"], out["sent_labels"] = float(s.get("points", 0.0)), list(s.get("labels", []))

    # Rejections: already moved / downtrend
    if np.isfinite(chg24) and chg24 > MAX_24H_MOVE:
        out.update(status="MISSED", warn=[f"Already up {chg24:.1f}% in 24 h"])
        return out
    if c > breakout * (1 + CHASE_PCT / 100):
        out.update(status="MISSED", warn=[f"{(c / breakout - 1) * 100:.1f}% above the breakout level"])
        return out
    if c < r.ema200 and r.ema50 < d.ema50.iloc[-11]:
        out.update(status="DOWNTREND", warn=["1h downtrend (below EMA200, EMA50 falling)"])
        return out

    # 1) Coil
    sq = _squeeze_run(d.squeeze_on)
    out["squeeze_bars"] = sq
    bwp = float(r.bw_pct) if np.isfinite(r.bw_pct) else 0.5
    coil = 0.55 * (_clip01(sq / 12) if sq else 0.0) + 0.45 * _clip01((0.35 - bwp) / 0.30)
    # 2) Accumulation: OBV rise vs the volume traded, CMF, while price is flat
    w = 24
    vol_w = float(d.volume.iloc[-w:].sum())
    obv_rise = (float(d.obv.iloc[-1]) - float(d.obv.iloc[-w - 1])) / vol_w if vol_w > 0 else 0.0
    px_move = abs(c / float(d.close.iloc[-w - 1]) - 1) * 100
    cmf = float(r.cmf) if np.isfinite(r.cmf) else 0.0
    out["cmf"] = cmf
    accum = (0.5 * _clip01(obv_rise / 0.35) + 0.5 * _clip01(cmf / 0.20)) * (1.0 if px_move <= 5 else 0.5)
    # 3) Volume waking up while price has barely moved
    recent_v = float(d.volume.iloc[-WAKE_BARS:].mean())
    normal_v = float(d.volume.iloc[-(NORMAL_BARS + WAKE_BARS):-WAKE_BARS].median())
    rv = recent_v / normal_v if normal_v > 0 else np.nan
    out["rel_vol"] = rv
    wake_move = abs(c / float(d.close.iloc[-WAKE_BARS - 1]) - 1) * 100
    wake = _clip01((rv - 1.0) / 2.0) * (1.0 if wake_move <= 4 else 0.6)
    # 4) Base quality
    pos = (c - b_lo) / (b_hi - b_lo) if b_hi > b_lo else 0.5
    base_q = 0.5 * _clip01((MAX_BASE_WIDTH - width) / 10) + 0.3 * float(higher_low) + 0.2 * _clip01(pos / 0.5)
    if np.isfinite(width) and width > MAX_BASE_WIDTH:
        base_q *= 0.3

    parts = dict(coil=coil, accum=accum, wake=wake, base=base_q)
    out.update(parts)
    tech = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS)
    score = min(100.0, tech + out["sent_points"])
    checks = sum(v >= CHECK_PASS for v in parts.values())
    out.update(score=round(score, 1), checks=int(checks))

    # Reasons
    why = []
    if sq:
        why.append(f"squeeze {sq}h")
    elif bwp <= 0.15:
        why.append("bands at their tightest")
    if obv_rise > 0.1:
        why.append("OBV ↑ on flat price" if px_move <= 5 else "OBV ↑")
    if cmf > 0.05:
        why.append(f"CMF {cmf:+.2f}")
    if np.isfinite(rv) and rv >= 1.5:
        why.append(f"1h vol {rv:.1f}×")
    if higher_low:
        why.append("higher lows")
    if np.isfinite(width):
        why.append(f"base {width:.1f}% wide")
    out["why"] = out["sent_labels"] + why          # catalysts first: they are the most useful line on a phone
    if np.isfinite(width) and width > MAX_BASE_WIDTH:
        out["warn"].append("Wide, loose range")

    # Status
    if c < invalid:
        status = "FAILED"
    else:
        crossed = (d.close.iloc[-BREAKOUT_BARS:] > breakout).any() and \
                  not (d.close.iloc[-(BREAKOUT_BARS + 6):-BREAKOUT_BARS] > breakout).any()
        if c > breakout and crossed and (checks >= 2 or score >= 55):
            status = "BREAKING OUT"
        elif checks >= 3 and out["to_breakout_pct"] <= READY_PCT:
            status = "READY"
        elif checks >= 2 or score >= MIN_SCORE:
            status = "LOADING"
        else:
            status = "QUIET"
    out["status"] = status
    return out


# ---------------------------------------------------------------------------
# Scan many coins
# ---------------------------------------------------------------------------
def candidates_from_tickers(tickers: pd.DataFrame, allowed: list[str] | None = None,
                            min_quote_vol: float = MIN_QUOTE_VOL, max_coins: int = MAX_COINS) -> pd.DataFrame:
    """Prefilter with ONE ticker request: liquid enough, not already up more than MAX_24H_MOVE %.
    tickers: index = base asset, columns openPrice, lastPrice, quoteVolume (data.crypto_tickers_mini)."""
    t = tickers.copy()
    t["chg24"] = (t.lastPrice / t.openPrice.replace(0, np.nan) - 1) * 100
    if allowed is not None:
        t = t[t.index.isin(set(allowed))]
    t = t[(t.quoteVolume >= min_quote_vol) & (t.chg24 <= MAX_24H_MOVE)]
    return t.sort_values("quoteVolume", ascending=False).head(max_coins)


def scan(fetch_bars, symbols: list[str], chg24: dict | None = None, sentiment: dict | None = None,
         progress=None, workers: int = WORKERS) -> pd.DataFrame:
    """Evaluate every symbol (fetch_bars(sym) -> 1h candles). Returns all rows, best first."""
    chg24 = chg24 or {}
    rows = []

    def one(sym):
        return evaluate(fetch_bars(sym), sym, chg24.get(sym), sentiment)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, s): s for s in symbols}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception:
                pass
            if progress:
                progress(i, len(symbols), futs[f])
    return rank(pd.DataFrame(rows))


def rank(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    d["_o"] = d.status.map(STATUS_ORDER).fillna(9)
    return d.sort_values(["_o", "score"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def shown(df: pd.DataFrame, min_score: float = 0.0, k: int | None = None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df[df.status.isin(SHOWN) & (df.score >= min_score)]
    return d.head(k) if k else d


def alert_key(r) -> str:
    g = lambda k: r[k] if isinstance(r, dict) else getattr(r, k)       # noqa: E731
    return f"{g('symbol')}|{g('status')}|{float(g('breakout')):.6g}"


def alert_text(df: pd.DataFrame, k: int = 8) -> list[str]:
    """One line per READY / BREAKING OUT coin (phone message)."""
    lines = []
    for r in df[df.status.isin(["READY", "BREAKING OUT"])].head(k).itertuples():
        why = ", ".join(r.why[:4])
        lines.append(f"{r.symbol}/USDT {r.status} · Loading {r.score:.0f} · {why} · "
                     f"breakout above {r.breakout:.6g} · wrong below {r.invalid:.6g}")
    if lines:
        lines.append("Early watch, NOT a backtested signal. Small size; exit below the 'wrong' level.")
    return lines


# ---------------------------------------------------------------------------
# Background watcher for the app (no Streamlit inside)
# ---------------------------------------------------------------------------
@dataclass
class Watcher:
    tickers_fn: object                  # () -> DataFrame (data.crypto_tickers_mini)
    allowed_fn: object                  # () -> list[str] (data.binance_spot_usdt)
    bars_fn: object                     # (sym) -> DataFrame of 1h candles
    sentiment_fn: object = None         # () -> sentiment.Feed
    every: float = REFRESH_S
    on_new: object = None               # callback(list_of_new_rows_df) for alerts
    rows: pd.DataFrame = field(default_factory=pd.DataFrame)
    at: float = 0.0
    took: float = float("nan")
    running: bool = False
    progress: tuple = (0, 0)
    err: str = ""
    sent_errors: list = field(default_factory=list)
    scanned: int = 0
    seen: set = field(default_factory=set)

    def __post_init__(self):
        self.lock = threading.Lock()
        self._wake = threading.Event()
        self._thread = None
        self.last_seen_by = time.time()

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mizan-premove")
        self._thread.start()

    def poke(self):
        """Scan now (the 'Rescan' button)."""
        self._wake.set()

    def run_once(self):
        t0 = time.time()
        self.running, self.err = True, ""
        try:
            sent = {}
            self.sent_errors = []
            if self.sentiment_fn:
                import sentiment as _s
                f = self.sentiment_fn()
                sent, self.sent_errors = _s.combine(f.items), list(f.errors)
            tk = self.tickers_fn()
            try:
                allowed = self.allowed_fn()
            except Exception:
                allowed = None
            cand = candidates_from_tickers(tk, allowed)
            syms = cand.index.tolist()
            self.scanned = len(syms)
            df = scan(self.bars_fn, syms, cand.chg24.to_dict(), sent,
                      progress=lambda i, n, s: setattr(self, "progress", (i, n)))
            with self.lock:
                self.rows, self.at, self.took = df, time.time(), time.time() - t0
            if self.on_new is not None and not df.empty:
                hot = df[df.status.isin(["READY", "BREAKING OUT"])]
                keys = [alert_key(r) for r in hot.to_dict("records")]
                new = hot[[k not in self.seen for k in keys]]
                self.seen.update(keys)
                if len(new):
                    try:
                        self.on_new(new)
                    except Exception as e:
                        self.err = f"alert failed: {type(e).__name__}"
        except Exception as e:
            self.err = f"{type(e).__name__}: {str(e)[:120]}"
        finally:
            self.running = False

    def idle(self) -> bool:
        """Nobody has looked for 30 minutes and no phone alerts are wanted: stop rescanning."""
        return self.on_new is None and time.time() - self.last_seen_by > 1800

    def _loop(self):
        while True:
            self.run_once()
            self._wake.wait(None if self.idle() else self.every)
            self._wake.clear()


_W: Watcher | None = None
_WL = threading.Lock()


def watcher(**kw) -> Watcher:
    """One watcher per server process."""
    global _W
    with _WL:
        if _W is None:
            _W = Watcher(**kw)
            _W.start()
        elif not _W.running and time.time() - _W.at > _W.every:
            _W.poke()                   # was idle (or overdue): rescan now that someone is looking
        _W.last_seen_by = time.time()
        return _W
