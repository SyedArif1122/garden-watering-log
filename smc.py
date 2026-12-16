"""
smc.py: v4.15 Smart Money Concepts (SMC) desk. Market structure, change of character, fair value gaps,
liquidity sweeps, order blocks, and the trade that follows from them. Spot only: long setups, bearish reads
are warnings ("no new buys", "protect the trade"), never short signals.

What is read from the candles (every item is known at the close of its own candle, nothing looks ahead):

  Swings        a high (low) with `swing` lower highs (higher lows) on both sides. It only counts once the candles
                on its right have closed: a swing of 12 Dec with swing=3 is known on 15 Dec, not before.
  Structure     BOS    a close beyond the last swing in the direction of the trend (trend continues)
                CHoCH  a close beyond the last swing AGAINST the trend: the "change of character"
  Liquidity     resting stops above swing highs (buy-side) and under swing lows (sell-side). Two or more swings
                at about the same price (equal highs / equal lows) are a bigger pool.
  Sweep         a candle that trades through a swing low and closes back above it (stops taken, price rejected),
                or closes under it and is reclaimed by a close within 2 candles. Mirror for highs.
  FVG           fair value gap: 3 candles where the low of candle 3 is above the high of candle 1 (bullish), or
                the high of candle 3 is under the low of candle 1 (bearish). Tracked until touched / filled / broken.
  Order block   the last down candle before the move up that broke structure.
  Dealing range the 50-candle high-low. Under the middle = discount (where longs are bought), above = premium.

The setup (one per bullish break of structure):

  1. sell-side liquidity is swept           (optional but scored: 25 of 100)
  2. a close above the last swing high      CHoCH if the trend was down, BOS if it was already up
  3. the move left a bullish FVG behind     entry = a LIMIT at the top of that gap (order block when there is no gap)
  stop    under the swept low / the low of the leg, minus 0.25 ATR (spike-proof ATR)
  T1      the nearest buy-side liquidity 1R to 3R away, else 1.5R: sell half, stop to break-even
  T2      the next liquidity 2R to 8R away, else 3R: sell the rest
  The limit rests for `entry_valid` candles and is cancelled when price reaches T1 without it.

Simulator (matches the rest of Mizan): the limit fills at its price (at the open when the candle opens under it),
fees on both sides, slippage on stop and time exits, stop first when stop and target touch in one candle, on the
fill candle only the stop can trigger, half at T1 then the stop goes to break-even, the rest at T2 or out at the
next open after `hold` candles. One trade at a time per symbol.

CLI:
  python smc.py PORTAL ETH SOL                 # live Binance candles, daily
  python smc.py BTC --tf 4h                    # 4-hour structure
  python smc.py SOL --tf 15m                   # small trades (15-minute structure, 4-hour bias)
  python smc.py --list MAJOR --tf 4h           # scan a list, best setups first
  python smc.py --market psx LUCK              # PSX, daily
  python smc.py --csv tests/data/XAI_1d.csv    # offline, from a CSV
  python smc.py --study                        # back-test on the bundled real candles
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

import guards

FEE = {"crypto": 0.001, "psx": 0.0020}          # per side, as in strategylab.py
SLIP = {"crypto": 0.002, "psx": 0.002}
TF_LABEL = {"1d": "Daily", "4h": "4-hour", "1h": "1-hour", "15m": "15-minute", "5m": "5-minute"}
SMALL_TF = ("15m", "5m", "1h")                  # the "small trades" timeframes
BIAS_TF = {"15m": "4h", "5m": "1h", "1h": "4h", "4h": "1d"}   # the higher timeframe that gives the bias
MIN_BARS = 40
RANGE_BARS = 50                                 # dealing range look-back
FEE_COVER = 3.0                                 # T1 must pay at least this many times the round-trip cost


@dataclass(frozen=True)
class Params:
    swing: int = 3              # candles on each side of a swing
    sweep_look: int = 60        # a swing stays a liquidity level for this many candles
    reclaim: int = 2            # close under a low, reclaimed within this many candles = still a sweep
    setup_window: int = 12      # most candles between the sweep and the break of structure
    fvg_min_atr: float = 0.10   # smaller gaps are ignored
    eq_tol_atr: float = 0.15    # swings this close together are "equal" highs / lows
    entry_at: str = "top"       # limit at the "top" of the gap or at its "mid" (consequent encroachment)
    entry_valid: int = 10       # candles the limit rests
    stop_buf_atr: float = 0.25
    min_stop_atr: float = 0.5
    max_stop_pct: float = 15.0  # a wider stop = no trade
    hold: int = 20              # candles after the fill, then out at the next open
    t1_r: float = 1.5           # T1 when no liquidity sits 1R to 3R away
    t2_r: float = 3.0
    # quality filters (a setup that fails one is listed as "not taken", with the reason)
    min_score: int = 0          # skip setups scoring under this
    need_sweep: bool = False    # only setups that start with a liquidity sweep
    need_bias: bool = False     # only when the bigger picture is not down
    max_pos: float = 1.0        # skip entries above this share of the dealing range (0.62 = no deep premium)
    need_major: bool = False    # only when this timeframe's own swing structure (major_trend) is up
    bias_up: bool = False       # with need_bias: the bigger picture must be UP, flat is not enough
    t1_liquidity: bool = True   # False = T1 always at t1_r


PRESETS = {
    "1d": Params(),
    "4h": Params(max_stop_pct=10.0, hold=30),
    "1h": Params(swing=4, max_stop_pct=6.0, hold=36, entry_valid=12),
    "15m": Params(swing=5, max_stop_pct=4.0, hold=48, entry_valid=16, setup_window=16),
    "5m": Params(swing=5, max_stop_pct=2.5, hold=60, entry_valid=18, setup_window=18),
}


# v4.16 strict filter. On 356 real intraday trades (see EVIDENCE and BACKTEST.md) the plain v4.15 rules lost money
# and the score did not separate winners from losers. Two filters cut the loss per trade and the number of trades:
# the bigger picture must not be down, and the entry must not sit in the top 38% of the dealing range. They did
# NOT make the rules profitable in that test. STRICT = False gives the v4.15 behaviour back.
#
# v4.18 adds trend agreement to the strict filter: the bigger picture must be UP (flat is not enough) and this
# timeframe's own swing structure (major_trend) must be up. A long setup against either is a bounce in a downtrend:
# those were the buy signals that kept failing. Same test, same split: see EVIDENCE. It is still not a proven edge.
STRICT = True
STRICT_RULES = dict(need_bias=True, max_pos=0.62, bias_up=True, need_major=True)
DAILY_BIAS_SRC = "50-day trend"


def params_for(tf: str, market: str = "crypto", strict: bool | None = None) -> Params:
    p = PRESETS.get(tf, PRESETS["1d"])
    if market == "psx":
        p = replace(p, max_stop_pct=min(p.max_stop_pct, 10.0))
    if not (STRICT if strict is None else strict):
        return p
    p = replace(p, **STRICT_RULES)
    # Daily: the bigger picture is the 50-day trend, which reads "flat" through every base. A daily long is refused
    # when that trend is DOWN or the daily swing structure is not up, but flat is allowed (there is no daily
    # history bundled that is large enough to test the tighter rule; see BACKTEST.md).
    return replace(p, bias_up=False) if tf == "1d" else p


# ------------------------------------------------------------------------------------------------------
# Pieces
# ------------------------------------------------------------------------------------------------------
@dataclass
class Swing:
    i: int
    price: float
    kind: str                   # "H" or "L"
    known: int                  # candle at whose close the swing is confirmed
    label: str = ""             # HH / LH / HL / LL
    taken: int = -1             # candle that swept or broke it (-1 = still resting)
    how: str = ""               # "swept" or "broken"
    equal: int = 1              # swings at about this price (2+ = equal highs / lows)
    crossed: bool = False       # a close went beyond it (structure)


@dataclass
class Event:
    i: int
    kind: str                   # "BOS" or "CHoCH"
    dir: int                    # +1 up, -1 down
    level: float
    pivot: int                  # index of the swing that was broken


@dataclass
class FVG:
    i: int                      # third candle of the gap (the gap is known at its close)
    dir: int
    bottom: float
    top: float
    size_atr: float
    touched: int = -1           # first later candle that traded into it
    filled: int = -1            # first later candle that traded through all of it
    broken: int = -1            # first later candle that CLOSED beyond it


@dataclass
class Sweep:
    i: int                      # candle on which the sweep is known
    dir: int                    # +1 = sell-side liquidity taken (bullish), -1 = buy-side taken (bearish)
    level: float
    extreme: float              # the low (high) of the sweep
    pivot: int
    equal: int = 1
    reclaim: bool = False       # closed beyond first, reclaimed by a later close


@dataclass
class OrderBlock:
    i: int
    bottom: float
    top: float
    event: int                  # the break of structure it belongs to
    broken: int = -1


@dataclass
class Setup:
    model: str
    arm: int                    # candle at whose close the plan is complete
    event: Event
    sweep: Sweep | None
    zone_kind: str              # "FVG" or "Order block"
    zone_lo: float
    zone_hi: float
    entry: float
    stop: float
    t1: float
    t2: float
    t1_src: str
    t2_src: str
    risk_pct: float
    rr1: float
    rr2: float
    score: int = 0
    grade: str = "C"
    parts: list = field(default_factory=list)       # (name, points, out of, note)
    warnings: list = field(default_factory=list)
    blocked: str = ""                               # non-empty = no trade, with the reason
    expires: int = 0
    # filled in by follow():
    status: str = "PENDING"     # PENDING / ACTIVE / STOPPED / BREAK-EVEN / T2 / TIME / EXPIRED / RAN AWAY / SKIPPED
    fill_i: int = -1
    fill: float = np.nan
    out_i: int = -1
    half: bool = False
    live_stop: float = np.nan
    ret: float = np.nan
    r: float = np.nan


@dataclass
class Analysis:
    symbol: str
    tf: str
    market: str
    p: Params
    d: pd.DataFrame
    swings: list
    events: list
    fvgs: list
    sweeps: list
    obs: list
    setups: list
    trend: int = 0
    major: int = 0              # swing structure of this timeframe (major_trend): +1 / 0 / -1
    major_arr: np.ndarray | None = None
    protected: float = np.nan   # the level whose break (on a close) would turn the swing structure
    bias: int = 0               # higher-timeframe trend (+1 / 0 / -1), 0 when not given
    bias_arr: np.ndarray | None = None   # the same per candle (as known at each candle's close), for the replay
    bias_src: str = ""
    setup: Setup | None = None  # the live one (PENDING or ACTIVE), if any
    overruled: Setup | None = None   # v4.19: a live setup taken away by the daily trend (overrule())
    action: str = "NO TRADE"    # BUY ZONE / LIMIT ORDER / MANAGE / WATCH / WAIT / NO TRADE
    headline: str = ""
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    watch_level: float = np.nan     # a close above it would be the next bullish break
    watch_kind: str = ""            # "CHoCH" or "BOS"
    invalid_level: float = np.nan   # a close under it breaks the structure down
    range_lo: float = np.nan
    range_hi: float = np.nan
    range_pos: float = np.nan       # 0 = range low, 1 = range high
    breakout: dict = field(default_factory=dict)
    error: str = ""

    @property
    def last(self) -> float:
        return float(self.d.close.iloc[-1]) if len(self.d) else np.nan

    @property
    def zone(self) -> str:
        if not np.isfinite(self.range_pos):
            return ""
        return "Discount" if self.range_pos < 0.45 else ("Premium" if self.range_pos > 0.55 else "Equilibrium")


# ------------------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------------------
def px(x) -> str:
    """Price text for 60,000 and for 0.00001234 alike: four significant digits under 1."""
    if x is None or not np.isfinite(x):
        return "n/a"
    a = abs(x)
    if a >= 1000:
        return f"{x:,.2f}"
    if a >= 1:
        return f"{x:,.3f}".rstrip("0").rstrip(".")
    if a == 0:
        return "0"
    dec = min(12, 3 - int(np.floor(np.log10(a))))
    return f"{x:.{dec}f}".rstrip("0").rstrip(".")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    if "date" not in d:
        d = d.reset_index().rename(columns={"index": "date"})
    dt = pd.to_datetime(d["date"])
    d["date"] = dt.dt.tz_localize(None) if dt.dt.tz is not None else dt
    for c in ("open", "high", "low", "close"):
        d[c] = pd.to_numeric(d[c], errors="coerce").astype(float)
    d["volume"] = pd.to_numeric(d["volume"], errors="coerce").astype(float) if "volume" in d else np.nan
    d = d.dropna(subset=["open", "high", "low", "close"]).sort_values("date").drop_duplicates("date")
    return d[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def when(d: pd.DataFrame, i: int, tf: str = "1d") -> str:
    if i < 0 or i >= len(d):
        return ""
    t = pd.Timestamp(d.date.iat[i])
    return t.strftime("%d %b") if tf == "1d" else t.strftime("%d %b %H:%M")


def _ago(n: int, tf: str) -> str:
    unit = "day" if tf == "1d" else "candle"
    return "this candle" if n <= 0 else f"{n} {unit}{'s' if n != 1 else ''} ago"


# ------------------------------------------------------------------------------------------------------
# Swings, structure, liquidity (one causal pass)
# ------------------------------------------------------------------------------------------------------
def find_swings(h: np.ndarray, l: np.ndarray, k: int) -> list:
    """Fractal swings. A swing at candle i is known at candle i + k."""
    n, out = len(h), []
    for i in range(k, n - k):
        if h[i] > h[i - k:i].max() and h[i] >= h[i + 1:i + k + 1].max():
            out.append(Swing(i, float(h[i]), "H", i + k))
        if l[i] < l[i - k:i].min() and l[i] <= l[i + 1:i + k + 1].min():
            out.append(Swing(i, float(l[i]), "L", i + k))
    return out


def structure(d: pd.DataFrame, swings: list, atr: np.ndarray, p: Params):
    """Walk the candles once. Returns (events, sweeps, trend per candle). Mutates the swings (label, taken, equal)."""
    h, l, c = (d[x].to_numpy(float) for x in ("high", "low", "close"))
    n = len(d)
    by_known: dict[int, list] = {}
    for s in swings:
        by_known.setdefault(s.known, []).append(s)
    events, sweeps = [], []
    trend = np.zeros(n, int)
    top = bot = None
    last_h = last_l = None
    lows, highs = [], []                       # resting liquidity
    pend_l, pend_h = [], []                    # closed beyond, waiting for a reclaim: (swing, candle, extreme)
    state = 0
    for t in range(n):
        for s in by_known.get(t, ()):
            tol = p.eq_tol_atr * atr[t] if np.isfinite(atr[t]) else 0.0
            if s.kind == "H":
                s.label = "" if last_h is None else ("HH" if s.price > last_h.price else "LH")
                for o in highs:
                    if abs(o.price - s.price) <= tol:
                        o.equal = s.equal = max(o.equal, s.equal) + 1
                last_h = top = s
                highs.append(s)
            else:
                s.label = "" if last_l is None else ("HL" if s.price > last_l.price else "LL")
                for o in lows:
                    if abs(o.price - s.price) <= tol:
                        o.equal = s.equal = max(o.equal, s.equal) + 1
                last_l = bot = s
                lows.append(s)
        # --- sell-side liquidity (swing lows)
        hit = [s for s in lows if l[t] < s.price]
        if hit:
            swept = [s for s in hit if c[t] > s.price]
            for s in hit:
                s.taken, s.how = t, ("swept" if c[t] > s.price else "broken")
                if c[t] <= s.price:
                    pend_l.append((s, t))
            if swept:
                deep = min(swept, key=lambda s_: s_.price)
                sweeps.append(Sweep(t, +1, deep.price, float(l[t]), deep.i, max(s_.equal for s_ in swept)))
        keep = []
        for s, tb in pend_l:
            if 0 < t - tb <= p.reclaim and c[t] > s.price:
                s.how = "swept"
                if not (sweeps and sweeps[-1].i == t and sweeps[-1].dir == 1):
                    sweeps.append(Sweep(t, +1, s.price, float(l[tb:t + 1].min()), s.i, s.equal, True))
            elif t - tb < p.reclaim:
                keep.append((s, tb))
        pend_l = keep
        lows = [s for s in lows if s.taken < 0 and t - s.i <= p.sweep_look]
        # --- buy-side liquidity (swing highs)
        hit = [s for s in highs if h[t] > s.price]
        if hit:
            swept = [s for s in hit if c[t] < s.price]
            for s in hit:
                s.taken, s.how = t, ("swept" if c[t] < s.price else "broken")
                if c[t] >= s.price:
                    pend_h.append((s, t))
            if swept:
                far = max(swept, key=lambda s_: s_.price)
                sweeps.append(Sweep(t, -1, far.price, float(h[t]), far.i, max(s_.equal for s_ in swept)))
        keep = []
        for s, tb in pend_h:
            if 0 < t - tb <= p.reclaim and c[t] < s.price:
                s.how = "swept"
                if not (sweeps and sweeps[-1].i == t and sweeps[-1].dir == -1):
                    sweeps.append(Sweep(t, -1, s.price, float(h[tb:t + 1].max()), s.i, s.equal, True))
            elif t - tb < p.reclaim:
                keep.append((s, tb))
        pend_h = keep
        highs = [s for s in highs if s.taken < 0 and t - s.i <= p.sweep_look]
        # --- structure: closes beyond the last swing
        if top is not None and not top.crossed and c[t] > top.price:
            events.append(Event(t, "CHoCH" if state == -1 else "BOS", +1, top.price, top.i))
            top.crossed, state = True, 1
        if bot is not None and not bot.crossed and c[t] < bot.price:
            events.append(Event(t, "CHoCH" if state == 1 else "BOS", -1, bot.price, bot.i))
            bot.crossed, state = True, -1
        trend[t] = state
    return events, sweeps, trend


def major_trend(d: pd.DataFrame, swings: list) -> tuple[np.ndarray, np.ndarray]:
    """Swing ("major") structure per candle: +1 up, -1 down, 0 not set, and the protected level of that trend.

    structure() flips on a close beyond the LATEST small swing, so one deeper pull-back inside an uptrend reads
    as "bearish". Here an uptrend only ends when a candle CLOSES under the protected low: the lowest low of the
    leg that made the last break upward (mirror for a downtrend). Small swings inside the leg don't count.
    Causal: a swing is used from the candle it is confirmed on, like everywhere else in this module."""
    h, l, c = (d[x].to_numpy(float) for x in ("high", "low", "close"))
    n = len(d)
    by_known: dict[int, list] = {}
    for s in swings:
        by_known.setdefault(s.known, []).append(s)
    state = np.zeros(n, int)
    prot = np.full(n, np.nan)
    st, ref_h, ref_l = 0, None, None            # ref = latest confirmed swing not yet closed beyond: (index, price)
    p_lvl, p_i = np.nan, -1                     # protected level and the candle that made it
    for t in range(n):
        for s in by_known.get(t, ()):
            if s.kind == "H":
                ref_h = (s.i, s.price)
            else:
                ref_l = (s.i, s.price)
        if st >= 0 and ref_h is not None and c[t] > ref_h[1]:            # break up (starts or continues the uptrend)
            j = ref_h[0] + int(l[ref_h[0]:t + 1].argmin())
            st, ref_h, p_lvl, p_i = 1, None, float(l[j]), j
        elif st <= 0 and ref_l is not None and c[t] < ref_l[1]:          # break down (starts or continues it)
            j = ref_l[0] + int(h[ref_l[0]:t + 1].argmax())
            st, ref_l, p_lvl, p_i = -1, None, float(h[j]), j
        elif st == 1 and c[t] < p_lvl:                                   # close under the protected low: trend turns
            j = p_i + int(h[p_i:t + 1].argmax())
            st, p_lvl, p_i, ref_l = -1, float(h[j]), j, None
        elif st == -1 and c[t] > p_lvl:                                  # close over the protected high: trend turns
            j = p_i + int(l[p_i:t + 1].argmin())
            st, p_lvl, p_i, ref_h = 1, float(l[j]), j, None
        state[t], prot[t] = st, p_lvl
    return state, prot


def find_fvgs(d: pd.DataFrame, atr: np.ndarray, p: Params) -> list:
    h, l, c = (d[x].to_numpy(float) for x in ("high", "low", "close"))
    n, out = len(d), []
    for i in range(2, n):
        a = atr[i] if np.isfinite(atr[i]) and atr[i] > 0 else np.nan
        if l[i] > h[i - 2]:
            f = FVG(i, +1, float(h[i - 2]), float(l[i]), (l[i] - h[i - 2]) / a if a == a else np.nan)
        elif h[i] < l[i - 2]:
            f = FVG(i, -1, float(h[i]), float(l[i - 2]), (l[i - 2] - h[i]) / a if a == a else np.nan)
        else:
            continue
        if not (f.size_atr >= p.fvg_min_atr):
            continue
        if i + 1 < n:
            if f.dir == 1:
                tch, fil, brk = l[i + 1:] <= f.top, l[i + 1:] <= f.bottom, c[i + 1:] < f.bottom
            else:
                tch, fil, brk = h[i + 1:] >= f.bottom, h[i + 1:] >= f.top, c[i + 1:] > f.top
            f.touched = i + 1 + int(tch.argmax()) if tch.any() else -1
            f.filled = i + 1 + int(fil.argmax()) if fil.any() else -1
            f.broken = i + 1 + int(brk.argmax()) if brk.any() else -1
        out.append(f)
    return out


def find_order_blocks(d: pd.DataFrame, events: list) -> list:
    """Bullish order block: the last down candle at or before the low of the leg that broke structure upward."""
    o, l, h, c = (d[x].to_numpy(float) for x in ("open", "low", "high", "close"))
    out = []
    for e in events:
        if e.dir != 1 or e.i <= e.pivot:
            continue
        lo_i = e.pivot + int(l[e.pivot:e.i + 1].argmin())
        j = next((k for k in range(min(lo_i + 1, e.i - 1), max(lo_i - 5, 0) - 1, -1) if c[k] < o[k]), None)
        if j is None:
            continue
        ob = OrderBlock(j, float(l[j]), float(h[j]), e.i)
        brk = c[e.i + 1:] < ob.bottom
        ob.broken = e.i + 1 + int(brk.argmax()) if brk.any() else -1
        out.append(ob)
    return out


# ------------------------------------------------------------------------------------------------------
# Setups
# ------------------------------------------------------------------------------------------------------
def _leg_low(l: np.ndarray, e: Event) -> int:
    return e.pivot + int(l[e.pivot:e.i + 1].argmin())


def build_setups(an: Analysis, block: np.ndarray | None = None) -> list:
    d, p, tf = an.d, an.p, an.tf
    o, h, l, c, v = (d[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume"))
    atr, ema = d["atr"].to_numpy(float), d["ema50"].to_numpy(float)
    vavg = d["vavg"].to_numpy(float)
    n = len(d)
    out = []
    ob_by_event = {b.event: b for b in an.obs}
    for e in an.events:
        if e.dir != 1:
            continue
        leg = _leg_low(l, e)
        sw = None
        for s in reversed(an.sweeps):
            if s.dir == 1 and s.i <= e.i and e.i - s.i <= p.setup_window:
                if l[s.i + 1:e.i + 1].min(initial=np.inf) >= s.extreme:      # the swept low is still the low
                    sw = s
                break
        start = min(leg, sw.i) if sw else leg
        gaps = [f for f in an.fvgs if f.dir == 1 and start < f.i <= min(e.i + 1, n - 1)]
        gaps = [f for f in gaps if f.touched < 0 or f.touched > max(e.i, f.i)]
        zone = None
        if gaps:
            f = max(gaps, key=lambda g: g.i)
            arm, zone = max(e.i, f.i), ("FVG", f.bottom, f.top)
        elif e.i in ob_by_event:
            b = ob_by_event[e.i]
            if b.top < c[e.i] and l[b.i + 1:e.i + 1].min(initial=np.inf) > b.top:
                arm, zone = e.i, ("Order block", b.bottom, b.top)
        if zone is None:
            continue
        kind, z_lo, z_hi = zone
        a = atr[arm]
        if not (np.isfinite(a) and a > 0):
            continue
        entry = z_hi if p.entry_at == "top" else (z_lo + z_hi) / 2
        base = min(l[leg], z_lo, sw.extreme if sw else np.inf)
        stop = min(base - p.stop_buf_atr * a, entry - p.min_stop_atr * a)
        if stop <= 0 or entry <= stop:
            continue
        risk = entry - stop
        risk_pct = risk / entry * 100
        # targets: resting buy-side liquidity known at the arm candle
        liq = sorted({s.price for s in an.swings if s.kind == "H" and s.known <= arm and arm - s.i <= 250
                      and (s.taken < 0 or s.taken > arm) and s.price > entry})
        t1 = next((x for x in liq if 1.0 <= (x - entry) / risk <= 3.0), None) if p.t1_liquidity else None
        t1_src = "buy-side liquidity (swing high)" if t1 is not None else f"{p.t1_r:g}R"
        t1 = t1 if t1 is not None else entry + p.t1_r * risk
        t2 = next((x for x in liq if x > t1 and 2.0 <= (x - entry) / risk <= 8.0 and (x - t1) / risk >= 0.75), None)
        t2_src = "next buy-side liquidity" if t2 is not None else f"{max(p.t2_r, (t1 - entry) / risk + 1):g}R"
        t2 = t2 if t2 is not None else max(entry + p.t2_r * risk, t1 + risk)
        model = ("Sweep → CHoCH → " if sw and e.kind == "CHoCH" else "Sweep → BOS → " if sw
                 else "CHoCH → " if e.kind == "CHoCH" else "BOS → ") + ("FVG" if kind == "FVG" else "order block")
        st = Setup(model, arm, e, sw, kind, z_lo, z_hi, entry, stop, t1, t2, t1_src, t2_src, risk_pct,
                   (t1 - entry) / risk, (t2 - entry) / risk, expires=arm + p.entry_valid)
        # ---- score, from what is known at the arm candle
        parts = []
        if sw:
            parts.append(("Liquidity sweep", 25 if sw.equal < 2 else 30, 30,
                          f"{'equal lows' if sw.equal > 1 else 'swing low'} {px(sw.level)} swept on "
                          f"{when(d, sw.i, tf)}" + (" (reclaimed)" if sw.reclaim else "")))
        else:
            parts.append(("Liquidity sweep", 0, 30, "no sweep before the break"))
        parts.append(("Change of character", 20 if e.kind == "CHoCH" else 14, 20,
                      f"{e.kind}: close above {px(e.level)} on {when(d, e.i, tf)}"))
        rng = h[e.i] - l[e.i]
        clv = (c[e.i] - l[e.i]) / rng if rng > 0 else 0.5
        body = abs(c[e.i] - o[e.i]) / a
        rv = v[e.i] / vavg[e.i] if np.isfinite(vavg[e.i]) and vavg[e.i] > 0 and np.isfinite(v[e.i]) else np.nan
        disp = (4 if body >= 0.8 else 2 if body >= 0.5 else 0) + (3 if clv >= 0.7 else 0) + \
               (3 if rv == rv and rv >= 1.3 else 0)
        parts.append(("Displacement", disp, 10, f"break candle body {body:.1f} ATR, closed at {clv * 100:.0f}% of "
                      f"its range" + (f", volume {rv:.1f}×" if rv == rv else "")))
        parts.append(("Entry zone", 15 if kind == "FVG" else 8, 15,
                      f"{'fair value gap' if kind == 'FVG' else 'order block'} {px(z_lo)} – {px(z_hi)}"))
        lo_r, hi_r = l[max(0, arm - RANGE_BARS + 1):arm + 1].min(), h[max(0, arm - RANGE_BARS + 1):arm + 1].max()
        pos = (entry - lo_r) / (hi_r - lo_r) if hi_r > lo_r else 0.5
        parts.append(("Discount", 10 if pos <= 0.4 else 6 if pos <= 0.5 else 2 if pos <= 0.62 else 0, 10,
                      f"entry at {pos * 100:.0f}% of the {RANGE_BARS}-candle range "
                      f"({'discount' if pos < 0.5 else 'premium'})"))
        up = np.isfinite(ema[arm]) and c[arm] > ema[arm]
        bias = (int(an.bias_arr[arm]) if an.bias_arr is not None else an.bias) if an.bias_src else (1 if up else -1)
        src = an.bias_src or "50-candle average"
        parts.append(("Bigger picture", 10 if bias > 0 else 4 if bias == 0 else 0, 10,
                      f"{src}: {'up' if bias > 0 else 'flat' if bias == 0 else 'down'}"))
        parts.append(("Reward", 5 if st.rr1 >= 1.5 else 2, 5, f"T1 {st.rr1:.1f}R ({t1_src}), T2 {st.rr2:.1f}R"))
        st.parts = parts
        st.score = int(round(sum(x[1] for x in parts)))
        if block is not None and bool(block[arm]):
            st.warnings.append("pump guard: a spike in the last 20 candles has not been reclaimed (spikes usually fade)")
            st.score = max(0, st.score - 15)
        if risk_pct > p.max_stop_pct:
            st.blocked = f"stop {risk_pct:.1f}% away: wider than the {p.max_stop_pct:g}% limit for {TF_LABEL.get(tf, tf)}"
        cost = (2 * FEE[an.market] + SLIP[an.market]) * 100
        if (t1 - entry) / entry * 100 < FEE_COVER * cost and not st.blocked:
            st.blocked = (f"T1 is only {(t1 - entry) / entry * 100:.2f}% away: under {FEE_COVER:g}× the round-trip "
                          f"cost ({cost:.2f}%), fees would eat it")
        st.grade = "A" if st.score >= 75 else "B" if st.score >= 60 else "C"
        if not st.blocked:
            if p.need_sweep and sw is None:
                st.blocked = "filter: no liquidity sweep before the break"
            elif p.need_bias and an.bias_src and bias < 0:      # only with a real higher-timeframe read
                st.blocked = f"filter: {src} is down"
            elif p.need_bias and p.bias_up and an.bias_src and bias <= 0:
                st.blocked = f"filter: {src} is not up"
            elif p.need_major and an.major_arr is not None and an.major_arr[arm] < 1:
                st.blocked = (f"filter: the {TF_LABEL.get(tf, tf).lower()} swing structure is "
                              f"{'down' if an.major_arr[arm] < 0 else 'not set'} (a bounce, not a trend)")
            elif pos > p.max_pos:
                st.blocked = f"filter: entry at {pos * 100:.0f}% of the range (premium)"
            elif st.score < p.min_score:
                st.blocked = f"filter: score {st.score} is under {p.min_score}"
        out.append(st)
    return out


def follow(an: Analysis, st: Setup, start_after: int = -1) -> Setup:
    """Replay one setup on the candles after its arm candle: fill, stop, T1, T2, time. Sets status / r / ret."""
    d, p = an.d, an.p
    o, h, l, c = (d[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    n = len(d)
    fee, slip = FEE[an.market], SLIP[an.market]
    if st.blocked:
        st.status = "SKIPPED"
        return st
    fill_i = -1
    for m in range(max(st.arm + 1, start_after + 1), min(st.expires, n - 1) + 1):
        if o[m] <= st.stop:
            st.status, st.out_i = "SKIPPED", m                    # opened under the stop: the idea is dead
            return st
        if l[m] <= st.entry:
            fill_i, st.fill = m, float(min(o[m], st.entry))
            break
        if h[m] >= st.t1:
            st.status, st.out_i = "RAN AWAY", m                   # reached T1 without a retrace
            return st
    if fill_i < 0:
        if n - 1 >= st.expires or start_after >= st.expires:
            st.status, st.out_i = "EXPIRED", min(st.expires, n - 1)
        return st                                                 # else still PENDING
    st.fill_i = fill_i
    fill, stop, left, ret = st.fill, st.stop, 1.0, 0.0
    risk = fill - stop
    gain = lambda out: out / fill * (1 - fee) ** 2 - 1            # noqa: E731
    last_day = fill_i + p.hold - 1
    st.status = "ACTIVE"
    for m in range(fill_i, min(last_day, n - 1) + 1):
        if m > fill_i and o[m] <= stop:                           # gap through the stop
            ret += left * gain(o[m] * (1 - slip))
            st.status, st.out_i, left = ("BREAK-EVEN" if st.half else "STOPPED"), m, 0.0
            break
        if l[m] <= stop:                                          # stop first when both touch
            ret += left * gain(stop * (1 - slip))
            st.status, st.out_i, left = ("BREAK-EVEN" if st.half else "STOPPED"), m, 0.0
            break
        if m == fill_i and fill < o[m]:                           # filled inside the candle: its high may be earlier
            continue
        if not st.half and h[m] >= st.t1:
            ret += 0.5 * gain(st.t1)
            left, st.half = 0.5, True
            stop = max(stop, fill * (1 + 2 * fee))
        if st.half and h[m] >= st.t2:
            ret += left * gain(st.t2)
            st.status, st.out_i, left = "T2", m, 0.0
            break
    if left > 0 and n - 1 > last_day:                             # time limit: out at the next open
        ret += left * gain(o[last_day + 1] * (1 - slip))
        st.status, st.out_i, left = "TIME", last_day + 1, 0.0
    st.live_stop = stop
    if left == 0:
        st.ret = ret
        st.r = ret / (risk / fill)
    return st


# ------------------------------------------------------------------------------------------------------
# Analysis
# ------------------------------------------------------------------------------------------------------
def _frame(df: pd.DataFrame) -> pd.DataFrame:
    d = clean(df)
    d["atr"] = guards.robust_atr(d).to_numpy(float) if len(d) else np.nan
    d["ema50"] = d.close.ewm(span=50, adjust=False, min_periods=20).mean()
    d["vavg"] = d.volume.rolling(20, min_periods=5).mean().shift(1)
    return d


def trend_of(df: pd.DataFrame, tf: str = "1d", market: str = "crypto") -> int:
    """Structure trend (+1 / 0 / -1) of a frame: used as the higher-timeframe bias."""
    d = _frame(df)
    if len(d) < MIN_BARS:
        return 0
    p = params_for(tf, market)
    sw = find_swings(d.high.to_numpy(float), d.low.to_numpy(float), p.swing)
    _, _, tr = structure(d, sw, d.atr.to_numpy(float), p)
    return int(tr[-1])


def daily_bias(d: pd.DataFrame) -> np.ndarray:
    """Bigger picture for DAILY candles, per candle and causal: +1 when the close is above a rising 50-day average,
    -1 when it is under a falling one, 0 when the two disagree or there is too little history. Before v4.18 the
    daily chart had no bias at all, so the strict filter never applied to it and it offered longs in downtrends."""
    c = d["close"].to_numpy(float)
    ema = pd.Series(c).ewm(span=50, adjust=False, min_periods=20).mean()
    slope = (ema - ema.shift(10)).to_numpy(float)
    e = ema.to_numpy(float)
    out = np.zeros(len(c), int)
    out[(c > e) & (slope > 0)] = 1
    out[(c < e) & (slope < 0)] = -1
    return out


def bias_series(df: pd.DataFrame, hi: pd.DataFrame, hi_tf: str, market: str = "crypto") -> np.ndarray:
    """Higher-timeframe structure trend for every candle of `df`, using only higher-timeframe candles that had
    CLOSED by that candle's own close. This is what the replay scores with, so the past is not judged with
    today's bias."""
    d, h = clean(df), _frame(hi)
    if len(d) < 3 or len(h) < MIN_BARS:
        return np.zeros(len(d), int)
    p = params_for(hi_tf, market)
    sw = find_swings(h.high.to_numpy(float), h.low.to_numpy(float), p.swing)
    _, _, tr = structure(h, sw, h.atr.to_numpy(float), p)
    step_lo, step_hi = d.date.diff().median(), h.date.diff().median()
    hi_close = (h.date + step_hi).to_numpy("datetime64[ns]")
    lo_close = (d.date + step_lo).to_numpy("datetime64[ns]")
    j = np.searchsorted(hi_close, lo_close, side="right") - 1
    return np.where(j >= 0, tr[np.clip(j, 0, len(tr) - 1)], 0).astype(int)


def analyse(df: pd.DataFrame, symbol: str = "", market: str = "crypto", tf: str = "1d",
            params: Params | None = None, bias=None, bias_src: str = "",
            live: float | None = None) -> Analysis:
    """Full SMC read of completed candles. `bias` = higher-timeframe trend (+1 / 0 / -1); `live` = a live price,
    used only for the wording of the action (BUY ZONE vs LIMIT ORDER), never for the structure."""
    p = params or params_for(tf, market)
    d = _frame(df)
    an = Analysis(symbol.upper(), tf, market, p, d, [], [], [], [], [], [])
    n = len(d)
    if bias is not None:
        if np.ndim(bias) == 1 and len(bias) == n and n:
            an.bias_arr = np.sign(np.asarray(bias, float)).astype(int)
            bias = an.bias_arr[-1]
        elif np.ndim(bias) == 1:
            bias = np.asarray(bias).ravel()[-1] if len(bias) else 0
        an.bias, an.bias_src = int(np.sign(bias)), bias_src or f"{TF_LABEL.get(BIAS_TF.get(tf, ''), 'higher')} structure"
    if bias is None and tf == "1d" and n >= MIN_BARS:          # daily: its own 50-day trend is the bigger picture
        an.bias_arr = daily_bias(d)
        an.bias, an.bias_src = int(an.bias_arr[-1]), DAILY_BIAS_SRC
    if n < MIN_BARS:
        an.error = f"only {n} candles: {MIN_BARS} are needed to read structure"
        an.headline = "Not enough history"
        return an
    h, l, c = (d[x].to_numpy(float) for x in ("high", "low", "close"))
    atr = d.atr.to_numpy(float)
    an.swings = find_swings(h, l, p.swing)
    an.events, an.sweeps, trend = structure(d, an.swings, atr, p)
    d["trend"] = trend
    an.trend = int(trend[-1])
    an.major_arr, prot = major_trend(d, an.swings)
    d["major"] = an.major_arr
    an.major, an.protected = int(an.major_arr[-1]), float(prot[-1])
    an.fvgs = find_fvgs(d, atr, p)
    an.obs = find_order_blocks(d, an.events)
    try:
        block = guards.frame(d)["pump_block"].to_numpy(bool) if market == "crypto" and tf == "1d" else None
    except Exception:
        block = None
    an.setups = build_setups(an, block)
    busy = -1
    for st in an.setups:                                   # one trade at a time, in order
        follow(an, st, start_after=busy)
        if st.fill_i >= 0:
            busy = st.out_i if st.out_i >= 0 else n
    w = min(RANGE_BARS, n)
    an.range_lo, an.range_hi = float(l[-w:].min()), float(h[-w:].max())
    an.range_pos = (c[-1] - an.range_lo) / (an.range_hi - an.range_lo) if an.range_hi > an.range_lo else np.nan
    _read(an, live)
    return an


def open_fvgs(an: Analysis, direction: int | None = None) -> list:
    return [f for f in an.fvgs if f.filled < 0 and f.broken < 0 and (direction is None or f.dir == direction)]


def liquidity(an: Analysis) -> dict:
    """Resting liquidity now: buy-side levels above the last close, sell-side levels under it (nearest first)."""
    n, last = len(an.d), an.last
    live = [s for s in an.swings if s.taken < 0 and n - 1 - s.i <= 250 and s.known <= n - 1]
    return dict(above=sorted([s for s in live if s.kind == "H" and s.price > last], key=lambda s: s.price),
                below=sorted([s for s in live if s.kind == "L" and s.price < last], key=lambda s: -s.price))


def _breakout(an: Analysis) -> dict:
    """The last close above a swing high: is it holding? And the next level that would be a breakout."""
    d, tf = an.d, an.tf
    c, l = d.close.to_numpy(float), d.low.to_numpy(float)
    n = len(d)
    out: dict = {}
    ups = [e for e in an.events if e.dir == 1 and n - 1 - e.i <= 15]
    if ups:
        e = ups[-1]
        after = c[e.i + 1:]
        below = np.nonzero(after < e.level)[0]
        leg = float(l[e.pivot:e.i + 1].min())
        st = an.setup
        if st is not None and st.event is e and c[-1] > st.stop:
            status = "PULL-BACK" if len(below) else "HOLDING"
        elif len(below) and c[-1] >= e.level:
            status = "RECLAIMED"
        elif len(below):
            status = "FAILED" if below[0] < 3 else "LOST"
        else:
            status = "RETEST HELD" if len(after) and (l[e.i + 1:] <= e.level * 1.003).any() else "HOLDING"
        text = {"FAILED": f"closed back under {px(e.level)} within 3 candles and is still under it: a fake-out "
                          "(buy-side liquidity was taken above the high and price was rejected). No buy.",
                "LOST": f"held at first, then closed back under {px(e.level)}: the breakout lost its support.",
                "RECLAIMED": f"closed back under {px(e.level)}, and the last close is above it again: undecided. "
                             "Wait for the next close to hold above it.",
                "PULL-BACK": f"has pulled back under {px(e.level)} toward the entry zone. For this model that is the "
                             f"retrace it waits for; the idea is wrong only under the stop {px(st.stop) if st else ''}.",
                "RETEST HELD": f"came back to {px(e.level)} and closed above it: old resistance is acting as support.",
                "HOLDING": f"every close since stayed above {px(e.level)}. A close back under it in the first "
                           "3 candles would be the fake-out sign."}[status]
        out.update(status=status, level=e.level, kind=e.kind, when=when(d, e.i, tf), bars=n - 1 - e.i, text=text,
                   target=e.level + (e.level - leg), leg_low=leg)
    if np.isfinite(an.watch_level):
        lq = liquidity(an)["above"]
        beyond = [s.price for s in lq if s.price > an.watch_level * 1.002]
        lows = [s.price for s in an.swings if s.kind == "L" and s.known <= n - 1][-1:]
        base = lows[0] if lows and lows[0] < an.watch_level else an.range_lo
        out.update(next_level=an.watch_level, next_kind=an.watch_kind,
                   next_target=beyond[0] if beyond else np.nan, next_measured=an.watch_level + (an.watch_level - base))
    return out


def _read(an: Analysis, live: float | None) -> None:
    """The plain-language verdict."""
    d, tf, p = an.d, an.tf, an.p
    n, last = len(d), an.last
    price = float(live) if live is not None and np.isfinite(live) and live > 0 else last
    highs = [s for s in an.swings if s.kind == "H" and s.known <= n - 1]
    lows = [s for s in an.swings if s.kind == "L" and s.known <= n - 1]
    if highs and not highs[-1].crossed:
        an.watch_level, an.watch_kind = highs[-1].price, ("CHoCH" if an.trend == -1 else "BOS")
    if lows and not lows[-1].crossed:
        an.invalid_level = lows[-1].price
    ev = an.events[-1] if an.events else None
    tr = {1: "bullish", -1: "bearish", 0: "not set yet"}[an.trend]
    if ev:
        an.notes.append(f"Structure is {tr}: last break was a {ev.kind} {'up' if ev.dir == 1 else 'down'} through "
                        f"{px(ev.level)} on {when(d, ev.i, tf)} ({_ago(n - 1 - ev.i, tf)}).")
    else:
        an.notes.append("No break of structure in this window yet.")
    if an.major and np.isfinite(an.protected):
        if an.major == 1:
            an.notes.append(("Swing structure is UP" if an.trend != -1 else
                             "This is a PULL-BACK inside an uptrend: the swing structure is still up")
                            + f". It only turns down on a close under {px(an.protected)} "
                              f"({(an.protected / last - 1) * 100:+.1f}%).")
        else:
            an.notes.append(("Swing structure is DOWN" if an.trend != 1 else
                             "This is a BOUNCE inside a downtrend: the swing structure is still down")
                            + f". It only turns up on a close above {px(an.protected)} "
                              f"({(an.protected / last - 1) * 100:+.1f}%).")
    sw = an.sweeps[-1] if an.sweeps else None
    if sw and n - 1 - sw.i <= p.setup_window:
        an.notes.append(f"{'Sell-side' if sw.dir == 1 else 'Buy-side'} liquidity at {px(sw.level)} was swept on "
                        f"{when(d, sw.i, tf)} ({'low' if sw.dir == 1 else 'high'} {px(sw.extreme)}, closed back "
                        f"{'above' if sw.dir == 1 else 'under'} it).")
    lq = liquidity(an)
    if lq["above"]:
        s = lq["above"][0]
        an.notes.append(f"Nearest buy-side liquidity (target): {px(s.price)}"
                        f"{' (equal highs)' if s.equal > 1 else ''}, {(s.price / last - 1) * 100:+.1f}%.")
    if lq["below"]:
        s = lq["below"][0]
        an.notes.append(f"Nearest sell-side liquidity (sweep zone): {px(s.price)}"
                        f"{' (equal lows)' if s.equal > 1 else ''}, {(s.price / last - 1) * 100:+.1f}%.")
    gaps = sorted([f for f in open_fvgs(an, 1) if f.top <= last * 1.001], key=lambda f: -f.top)
    if gaps:
        an.notes.append(f"Open bullish FVG under price: {px(gaps[0].bottom)} – {px(gaps[0].top)} "
                        f"(from {when(d, gaps[0].i, tf)}).")
    caps = sorted([f for f in open_fvgs(an, -1) if f.bottom >= last * 0.999], key=lambda f: f.bottom)
    if caps:
        an.notes.append(f"Open bearish FVG above price: {px(caps[0].bottom)} – {px(caps[0].top)} "
                        f"(sellers' zone; a first target or a place to take profit).")
    if np.isfinite(an.range_pos):
        an.notes.append(f"Price is at {an.range_pos * 100:.0f}% of the {RANGE_BARS}-candle range "
                        f"({px(an.range_lo)} – {px(an.range_hi)}): {an.zone.lower()}.")
    # --- bearish warnings (spot: reasons not to buy / to protect)
    if ev and ev.dir == -1 and n - 1 - ev.i <= 5:
        an.warnings.append(f"Bearish {ev.kind} {_ago(n - 1 - ev.i, tf)}: a close under {px(ev.level)}. "
                           "No new buys until structure turns back up.")
    livest = [s for s in an.setups if s.status in ("PENDING", "ACTIVE")]
    st = next((s for s in livest if s.status == "ACTIVE"), livest[-1] if livest else None)   # a filled trade first
    an.setup = st
    if st is not None:                       # a new plan after a dead one is a NEW setup, not a moved entry
        gone = [s for s in an.setups if s is not st and s.arm < st.arm and not s.blocked
                and s.status in ("STOPPED", "BREAK-EVEN", "EXPIRED", "RAN AWAY", "TIME", "T2")
                and st.arm - s.arm <= 3 * p.sweep_look]
        if gone:
            g = gone[-1]
            did = {"STOPPED": f"was stopped out on {when(d, g.out_i, tf)} (a loss, closed)",
                   "BREAK-EVEN": f"closed at break-even on {when(d, g.out_i, tf)}",
                   "EXPIRED": "was never filled and expired", "RAN AWAY": "ran to target 1 without a fill",
                   "TIME": f"was closed by the time limit on {when(d, g.out_i, tf)}",
                   "T2": f"reached target 2 on {when(d, g.out_i, tf)}"}[g.status]
            an.notes.append(f"The earlier plan (entry {px(g.entry)}, stop {px(g.stop)}, from {when(d, g.arm, tf)}) "
                            f"{did}. The plan shown now comes from a NEW break on {when(d, st.arm, tf)}: "
                            "it is a different trade, not the old entry moved.")
    an.breakout = _breakout(an)
    if sw and sw.dir == -1 and n - 1 - sw.i <= 3 and not (st is not None and sw.i >= st.event.i):
        an.warnings.append(f"Buy-side liquidity at {px(sw.level)} was just swept and rejected: often a local top.")
    # --- the action
    if st is not None and st.status == "ACTIVE":
        t1_done = st.half
        cap = st.entry + 0.25 * (st.entry - st.stop)
        if not t1_done and st.stop < price <= cap:
            an.action = "BUY ZONE"
            an.headline = (f"{st.model}: price is at the entry zone ({px(price)}). Buy between {px(st.zone_lo)} and "
                           f"{px(st.entry)}, pay no more than {px(cap)}. Stop {px(st.stop)}, T1 {px(st.t1)}, "
                           f"T2 {px(st.t2)}.")
        else:
            an.action = "MANAGE"
            an.headline = (f"{st.model}: the limit at {px(st.entry)} filled on {when(d, st.fill_i, tf)}. "
                           + (f"T1 done, stop now at break-even {px(st.live_stop)}, rest at T2 {px(st.t2)}."
                              if t1_done else f"Price has moved on: don't chase. If you are in: stop {px(st.stop)}, "
                                              f"T1 {px(st.t1)}, T2 {px(st.t2)}."))
    elif st is not None:
        inside = price <= st.entry and price > st.stop
        an.action = "BUY ZONE" if inside else "LIMIT ORDER"
        an.headline = (f"{st.model}: " + ("price is in the entry zone now. " if inside else
                                          f"wait for the pull-back. Limit buy at {px(st.entry)} "
                                          f"({(st.entry / price - 1) * 100:+.1f}% from here). ")
                       + f"Stop {px(st.stop)}, T1 {px(st.t1)}, T2 {px(st.t2)}. "
                         f"Cancel after {when(d, min(st.expires, n - 1), tf) if st.expires <= n - 1 else f'{st.expires - (n - 1)} more candles'}"
                         f" or if price reaches T1 first.")
    else:
        recent = [s for s in an.sweeps if s.dir == 1 and n - 1 - s.i <= p.setup_window
                  and not any(e.dir == 1 and e.i >= s.i for e in an.events)
                  and d.low.to_numpy(float)[s.i + 1:].min(initial=np.inf) >= s.extreme]
        dead = [s for s in an.setups if n - 1 - s.arm <= p.entry_valid and s.status in ("SKIPPED", "RAN AWAY")]
        if recent and np.isfinite(an.watch_level):
            an.action = "WATCH"
            an.headline = (f"Liquidity swept at {px(recent[-1].level)}. Step 2 is missing: a close above "
                           f"{px(an.watch_level)} would be the {an.watch_kind}. Set an alert there; no buy before it.")
        elif dead:
            s = dead[-1]
            an.action = "NO TRADE"
            an.headline = (f"{s.model} formed on {when(d, s.arm, tf)} but is not tradable: "
                           + (s.blocked or ("price ran to T1 without a pull-back" if s.status == "RAN AWAY"
                                            else "price opened under the stop")) + ".")
        elif an.trend == 1 and an.major == -1 and np.isfinite(an.protected):
            an.action = "NO TRADE"
            an.headline = (f"Bounce inside a downtrend: no buy. The swing structure stays down until a candle closes "
                           f"above {px(an.protected)} ({(an.protected / last - 1) * 100:+.1f}%). Bounces under that "
                           "level are where long setups failed most often.")
        elif an.trend == 1 and gaps:
            an.action = "WAIT"
            running = np.isfinite(an.range_pos) and an.range_pos >= 0.8
            an.headline = (("Uptrend, and price is running without a pull-back. This desk only buys pull-backs, so "
                            "there is NO entry here: that is a missed move, not a sell signal, and not a reason to "
                            "chase. " if running else "Bullish structure, no fresh setup. ")
                           + f"A pull-back into the FVG {px(gaps[0].bottom)} – {px(gaps[0].top)} that holds, or a "
                             f"sweep of {px(lq['below'][0].price) if lq['below'] else 'the last low'}, would give the "
                             "next entry. If price never comes back, there is no SMC trade.")
        elif an.trend == -1 and an.major == 1 and np.isfinite(an.protected):
            an.action = "WAIT"
            an.headline = (f"Pull-back inside an uptrend, not a downtrend: the swing structure is up while price holds "
                           f"above {px(an.protected)} on a closing basis. No buy yet: "
                           + (f"the trigger is a close back above {px(an.watch_level)}. " if np.isfinite(an.watch_level)
                              else "the trigger is a close back above the last swing high. ")
                           + f"A close under {px(an.protected)} turns the trend down and cancels the idea.")
        elif an.trend == -1:
            an.action = "NO TRADE"
            an.headline = ("Bearish structure: no buy. " +
                           (f"First sign of a turn: a sweep of {px(lq['below'][0].price)} " if lq["below"] else
                            "First sign of a turn: a sweep of a swing low ")
                           + (f"and then a close above {px(an.watch_level)} (CHoCH)." if np.isfinite(an.watch_level)
                              else "and then a change of character."))
        else:
            an.action = "WAIT"
            an.headline = "No sweep, no fresh break, no open entry zone: nothing to do yet."
    if st is not None:
        an.warnings.extend(w for w in st.warnings if w not in an.warnings)
        if st.grade == "C":
            weak = ", ".join(x[0].lower() for x in st.parts if x[1] < 0.5 * x[2])
            an.warnings.append(f"Grade C ({st.score}/100): weak or missing: {weak}. Skip it or paper-trade it.")
        if an.bias_src and an.bias < 0:
            an.warnings.append(f"{an.bias_src} is down: this is a counter-trend trade. Half size, take T1.")
        if an.major_arr is not None and an.major_arr[st.arm] < 1:
            an.warnings.append("This setup formed against the swing structure (a bounce, not a trend): the weakest "
                               "kind in the back-test.")


def overrule(an: Analysis, why: str, turn: str = "") -> Analysis:
    """v4.19: the daily trend is the judge of direction (verdict.py). When it is DOWN, a buy plan on this timeframe is
    taken off the screen: action NO TRADE, the reason, and what would change it. A filled trade stays visible as
    MANAGE (you may be in it) with a warning. The replay / back-test is not touched."""
    st = an.setup
    if an.error or st is None and an.action not in ("WATCH",):
        if not an.error and why:
            an.warnings.insert(0, f"Daily trend is down ({why}): no buy on this timeframe whatever forms here.")
        return an
    tfl = TF_LABEL.get(an.tf, an.tf).lower()
    tail = f" This changes with {turn}." if turn else ""
    if st is not None and st.status == "ACTIVE":
        an.warnings.insert(0, f"Daily trend is down ({why}). If you are in this trade: keep the stop "
                              f"{px(st.live_stop if np.isfinite(st.live_stop) else st.stop)}, take target 1, add "
                              "nothing. No new entry.")
        an.action = "MANAGE"
        an.headline = (f"No new entry: the daily trend is down ({why}). The {tfl} order at {px(st.entry)} is already "
                       f"filled; manage it with the stop {px(st.stop)} and target 1 {px(st.t1)}." + tail)
        return an
    an.overruled, an.setup, an.action = st, None, "NO TRADE"
    an.headline = (f"NO TRADE: overruled by the daily trend, which is down ({why}). "
                   + (f"The {tfl} setup here (limit {px(st.entry)}, stop {px(st.stop)}) is a bounce inside a daily "
                      "downtrend: the dashboard says avoid, and this desk now says the same. " if st is not None else
                      f"A break up on the {tfl} chart would still be a bounce inside a daily downtrend. ")
                   + tail.strip())
    return an


# ------------------------------------------------------------------------------------------------------
# Sizing, rows, back-test
# ------------------------------------------------------------------------------------------------------
def size(st: Setup, account: float, risk_pct: float, max_pos_pct: float = 25.0, fractional: bool = True) -> dict:
    """Units so that a stop-out costs `risk_pct` of the account, never more than `max_pos_pct` of it in one trade."""
    risk_money = account * risk_pct / 100
    per_unit = st.entry - st.stop
    units = risk_money / per_unit if per_unit > 0 else 0.0
    units = min(units, account * max_pos_pct / 100 / st.entry)
    if not fractional:
        units = float(np.floor(units))
    cost = units * st.entry
    return dict(units=units, cost=cost, loss=units * per_unit, gain1=units * 0.5 * (st.t1 - st.entry),
                gain2=units * 0.5 * (st.t1 - st.entry) + units * 0.5 * (st.t2 - st.entry),
                capped=units * per_unit < risk_money * 0.98)


def money(entry: float, stop: float, t1: float, t2: float, account: float, risk_pct: float,
          max_pos_pct: float = 25.0, market: str = "crypto", fractional: bool = True) -> dict:
    """What one setup means in money for an account, AFTER fees (and slippage on the stop): units, cost, the loss
    at the stop, the profit when only T1 is reached (half sold, rest out at break-even) and when T2 is reached."""
    fee, slip = FEE[market], SLIP[market]
    per_unit = entry - stop
    if not (np.isfinite(per_unit) and per_unit > 0 and account > 0):
        return dict(units=0.0, cost=0.0, loss=0.0, gain1=0.0, gain2=0.0, rr=np.nan, capped=False, pct2=0.0, pct_loss=0.0)
    risk_money = account * risk_pct / 100
    units = min(risk_money / per_unit, account * max_pos_pct / 100 / entry)
    if not fractional:
        units = float(np.floor(units))
    buy = units * entry * (1 + fee)
    loss = buy - units * stop * (1 - slip) * (1 - fee)
    half1 = 0.5 * units * t1 * (1 - fee)
    gain1 = half1 + 0.5 * units * entry * (1 + 2 * fee) * (1 - fee) - buy      # rest stopped at break-even + fees
    gain2 = half1 + 0.5 * units * t2 * (1 - fee) - buy
    return dict(units=units, cost=units * entry, loss=loss, gain1=gain1, gain2=gain2,
                rr=gain2 / loss if loss > 0 else np.nan, capped=units * per_unit < risk_money * 0.98,
                pct2=gain2 / account * 100, pct_loss=loss / account * 100)


TRADABLE = ("BUY ZONE", "LIMIT ORDER")


def best_pick(rows: list) -> dict | None:
    """The best open setup among rows (dicts with action, score, gain2, loss): highest score first, then the
    larger profit at T2 per unit of loss. Only setups that can still be entered count."""
    ok = [r for r in rows if r.get("action") in TRADABLE and np.isfinite(r.get("entry", np.nan))
          and r.get("units", 0) > 0]
    return max(ok, key=lambda r: (r["score"], r.get("rr", 0))) if ok else None


ACTION_RANK = {"BUY ZONE": 0, "LIMIT ORDER": 1, "WATCH": 2, "MANAGE": 3, "WAIT": 4, "NO TRADE": 5}


def row(an: Analysis) -> dict:
    """One scanner row."""
    n, st, d = len(an.d), an.setup, an.d
    ev = an.events[-1] if an.events else None
    sw = an.sweeps[-1] if an.sweeps else None
    lq = liquidity(an) if not an.error else dict(above=[], below=[])
    bo = an.breakout or {}
    return dict(
        symbol=an.symbol, tf=an.tf, action=an.action, score=st.score if st else 0, grade=st.grade if st else "",
        model=st.model if st else "", price=an.last,
        structure=("Pull-back in uptrend" if an.trend == -1 and an.major == 1 else
                   "Bounce in downtrend" if an.trend == 1 and an.major == -1 else
                   {1: "Bullish", -1: "Bearish", 0: "Neutral"}[an.trend]),
        swing_trend={1: "Up", -1: "Down", 0: "Not set"}[an.major], protected=an.protected,
        last_break=f"{ev.kind} {'↑' if ev.dir == 1 else '↓'} {_ago(n - 1 - ev.i, an.tf)}" if ev else "",
        sweep=(f"{'SSL' if sw.dir == 1 else 'BSL'} {px(sw.level)} {_ago(n - 1 - sw.i, an.tf)}"
               if sw and n - 1 - sw.i <= an.p.setup_window else ""),
        zone=an.zone, entry=st.entry if st else np.nan, stop=st.stop if st else np.nan,
        t1=st.t1 if st else np.nan, t2=st.t2 if st else np.nan, risk_pct=st.risk_pct if st else np.nan,
        rr=st.rr2 if st else np.nan,
        to_entry_pct=(st.entry / an.last - 1) * 100 if st and an.last > 0 else np.nan,
        breakout=bo.get("status", ""), breakout_level=bo.get("level", np.nan),
        next_break=an.watch_level, next_break_pct=(an.watch_level / an.last - 1) * 100
        if np.isfinite(an.watch_level) and an.last > 0 else np.nan,
        liq_above=lq["above"][0].price if lq["above"] else np.nan,
        liq_below=lq["below"][0].price if lq["below"] else np.nan,
        headline=an.headline, as_of=when(d, n - 1, an.tf) if n else "", _rank=ACTION_RANK.get(an.action, 9))


def trades(an: Analysis) -> pd.DataFrame:
    """Closed trades of the replay (the back-test of this symbol on this timeframe)."""
    d, rows = an.d, []
    for s in an.setups:
        if s.fill_i < 0 or not np.isfinite(s.r):
            continue
        rows.append(dict(symbol=an.symbol, model=s.model, sweep=s.sweep is not None, kind=s.event.kind,
                         zone=s.zone_kind, grade=s.grade, score=s.score, arm=d.date.iat[s.arm],
                         filled=d.date.iat[s.fill_i], out=d.date.iat[s.out_i], entry=s.fill, stop=s.stop,
                         t1=s.t1, t2=s.t2, result=s.status + (" after T1" if s.half and s.status != "T2" else ""),
                         ret=s.ret * 100, r=s.r, arm_i=s.arm))
    return pd.DataFrame(rows)


def funnel(an: Analysis) -> dict:
    """What happened to every setup (so the fill rate is visible, not only the filled trades)."""
    out = dict(setups=len(an.setups))
    for k in ("SKIPPED", "EXPIRED", "RAN AWAY"):
        out[k.lower().replace(" ", "_")] = sum(s.status == k for s in an.setups)
    out["filled"] = sum(s.fill_i >= 0 for s in an.setups)
    return out


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return dict(n=0, win=np.nan, avg_r=np.nan, pf=np.nan, total_r=0.0, worst=np.nan)
    r = tr.r.to_numpy(float)
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return dict(n=len(r), win=float((r > 0).mean() * 100), avg_r=float(r.mean()),
                pf=float(gains / losses) if losses > 0 else np.inf, total_r=float(r.sum()), worst=float(r.min()))


# Measured with research(): 12 pairs of real 5-minute exchange candles (10 alt/BTC pairs, 10-30 Jan 2018; BTC/USDT and
# XRP/USDT, 24 Nov-4 Dec 2025; the open test data of the freqtrade project), resampled to 15m and 1h, fees 0.1% per
# side, 0.2% slippage on stops. "later 40%" = the last 40% of each series, never used to pick a rule.
# v4.15 / v4.16 rows: 15 Dec 2026. v4.18 row: 16 Dec 2026, same files, same split.
EVIDENCE = (
    # rules, part, trades, won %, avg R, profit factor
    ("v4.15 (every setup)", "first 60%", 215, 30.7, -0.38, 0.51),
    ("v4.15 (every setup)", "later 40%", 141, 32.6, -0.33, 0.55),
    ("v4.16 strict filter", "first 60%", 55, 34.5, -0.27, 0.61),
    ("v4.16 strict filter", "later 40%", 16, 37.5, -0.21, 0.68),
    ("v4.18 trend agreement", "first 60%", 17, 41.2, -0.01, 0.99),
    ("v4.18 trend agreement", "later 40%", 9, 44.4, -0.07, 0.86),
)
EVIDENCE_NOTE = ("Measured on real 5-minute, 15-minute and 1-hour candles of 12 pairs: these rules LOST money in every "
                 "version. Each filter loses less per trade mostly by trading less: v4.18 (trend agreement) is close "
                 "to break-even, on only 26 trades, which is far too few to call an edge. With no fees and no "
                 "slippage at all the v4.15 rules still averaged -0.16R and -0.05R.")


def _resample(d: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    if rule is None:
        return d.reset_index(drop=True)
    g = d.set_index("date").resample(rule, label="left", closed="left")
    o = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum")).dropna(subset=["close"])
    cnt = g.close.count()
    return o[cnt.reindex(o.index) >= cnt.max() * 0.99].reset_index()          # complete candles only


def research(folder: str, tfs=("5m", "15m", "1h")) -> pd.DataFrame:
    """Previous rules vs strict filter on every 5-minute candle file in `folder` (*.csv or *.feather with date,
    open, high, low, close, volume). Each series is split in time: first 60% / later 40%."""
    import glob
    import os
    rules = {"5m": None, "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
    rows = []
    for f in sorted(glob.glob(os.path.join(folder, "*-5m.feather")) + glob.glob(os.path.join(folder, "*5m*.csv"))):
        d5 = clean(pd.read_feather(f) if f.endswith(".feather") else pd.read_csv(f))
        sym = os.path.basename(f).split("-")[0].split(".")[0]
        for tf in tfs:
            lo, btf = _resample(d5, rules[tf]), BIAS_TF[tf]
            bias = bias_series(lo, _resample(d5, rules[btf]), btf)
            base = params_for(tf, strict=False)
            for name, prm in (("v4.15 (every setup)", base),
                              ("v4.16 strict filter", replace(base, need_bias=True, max_pos=0.62)),
                              ("v4.18 trend agreement", params_for(tf, strict=True))):
                an = analyse(lo, sym, "crypto", tf, prm, bias=bias, bias_src=f"{TF_LABEL[btf]} structure")
                t = trades(an)
                if len(t):
                    rows.append(t.assign(rules=name, tf=tf, oos=t.arm_i >= int(len(an.d) * IS_FRAC)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def research_table(tr: pd.DataFrame) -> pd.DataFrame:
    out = []
    if tr is None or tr.empty:
        return pd.DataFrame()
    for name in tr.rules.unique():
        for part, t in (("first 60%", tr[(tr.rules == name) & ~tr.oos]), ("later 40%", tr[(tr.rules == name) & tr.oos]),
                        ("all", tr[tr.rules == name])):
            s_ = stats(t)
            out.append(dict(rules=name, part=part, trades=s_["n"], won=s_["win"], avg_r=s_["avg_r"], pf=s_["pf"],
                            total_r=s_["total_r"]))
        for tf in tr.tf.unique():
            s_ = stats(tr[(tr.rules == name) & (tr.tf == tf)])
            out.append(dict(rules=name, part=f"all, {tf}", trades=s_["n"], won=s_["win"], avg_r=s_["avg_r"],
                            pf=s_["pf"], total_r=s_["total_r"]))
    return pd.DataFrame(out)


STUDY = (("PORTAL", "tests/data/PORTAL_long_1d.csv"), ("XAI", "tests/data/XAI_1d.csv"),
         ("PIXEL", "tests/data/PIXEL_1d.csv"))
IS_FRAC = 0.60


def study(root: str = ".", params: Params | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily back-test on the bundled real candles. Returns (trades, funnel per symbol)."""
    import os
    all_tr, fun = [], []
    for sym, path in STUDY:
        an = analyse(pd.read_csv(os.path.join(root, path)), sym, "crypto", "1d", params)
        tr = trades(an)
        if len(tr):
            tr["oos"] = tr.arm_i >= int(len(an.d) * IS_FRAC)
            all_tr.append(tr)
        fun.append(dict(symbol=sym, candles=len(an.d), **funnel(an)))
    return (pd.concat(all_tr, ignore_index=True) if all_tr else pd.DataFrame()), pd.DataFrame(fun)


def study_table(tr: pd.DataFrame) -> pd.DataFrame:
    if tr is None or tr.empty:
        return pd.DataFrame()
    groups = [("All setups", tr), ("With a liquidity sweep", tr[tr.sweep]), ("Without a sweep", tr[~tr.sweep]),
              ("CHoCH breaks", tr[tr.kind == "CHoCH"]), ("BOS breaks", tr[tr.kind == "BOS"]),
              ("FVG entries", tr[tr.zone == "FVG"]), ("Order-block entries", tr[tr.zone != "FVG"]),
              ("Grade A (75+)", tr[tr.grade == "A"]), ("Grade B (60-74)", tr[tr.grade == "B"]),
              ("Grade C (under 60)", tr[tr.grade == "C"])]
    out = []
    for name, t in groups:
        a, o_ = stats(t), stats(t[t.oos]) if "oos" in t else stats(None)
        per = t.groupby("symbol").r.mean() if len(t) else pd.Series(dtype=float)
        out.append(dict(setups=name, trades=a["n"], won=a["win"], avg_r=a["avg_r"], pf=a["pf"], total_r=a["total_r"],
                        oos_trades=o_["n"], oos_r=o_["avg_r"], coins_positive=f"{int((per > 0).sum())}/{per.size}"))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------
# Text report and CLI
# ------------------------------------------------------------------------------------------------------
def report(an: Analysis, cur: str = "$", account: float = 0.0, risk_pct: float = 1.0) -> str:
    if an.error:
        return f"{an.symbol} [{TF_LABEL.get(an.tf, an.tf)}]: {an.error}"
    d, n = an.d, len(an.d)
    L = [f"{an.symbol}  [{TF_LABEL.get(an.tf, an.tf)}]  close {px(an.last)} on {when(d, n - 1, an.tf)}",
         f"  ACTION: {an.action}" + (f"   score {an.setup.score}/100 (grade {an.setup.grade})" if an.setup else ""),
         f"  {an.headline}"]
    st = an.setup
    if st:
        L.append(f"  Entry {px(st.entry)} (zone {px(st.zone_lo)} – {px(st.zone_hi)}, {st.zone_kind})   "
                 f"Stop {px(st.stop)} (-{st.risk_pct:.1f}%)   T1 {px(st.t1)} ({st.rr1:.1f}R, {st.t1_src})   "
                 f"T2 {px(st.t2)} ({st.rr2:.1f}R, {st.t2_src})")
        if account > 0:
            z = size(st, account, risk_pct)
            L.append(f"  Size for {cur}{account:,.0f} at {risk_pct:g}% risk: {z['units']:,.4g} units = "
                     f"{cur}{z['cost']:,.2f}; stop-out loses {cur}{z['loss']:,.2f}")
        for name, pts, mx, note in st.parts:
            L.append(f"    {'✓' if pts >= mx * 0.6 else '·' if pts > 0 else '✗'} {name:<20} {pts:>2}/{mx:<2}  {note}")
    for x in an.warnings:
        L.append(f"  ! {x}")
    for x in an.notes:
        L.append(f"  - {x}")
    bo = an.breakout
    if bo.get("status"):
        L.append(f"  Breakout: {bo['kind']} above {px(bo['level'])} on {bo['when']}: {bo['status']}. {bo['text']} "
                 f"Measured target {px(bo['target'])}.")
    if np.isfinite(bo.get("next_level", np.nan)):
        L.append(f"  Next breakout level: a close above {px(bo['next_level'])} ({bo['next_kind']})"
                 + (f", first liquidity target {px(bo['next_target'])}" if np.isfinite(bo["next_target"]) else "")
                 + f", measured move {px(bo['next_measured'])}.")
    return "\n".join(L)


def _load(sym: str, market: str, tf: str):
    import data
    if market == "psx":
        return data.psx_history(sym, 2), None, ""
    if tf == "1d":
        return data.crypto_history(sym, 2), None, ""
    df = data.crypto_intraday(sym, tf, 600)
    b = BIAS_TF.get(tf)
    try:
        hi = data.crypto_history(sym, 1) if b == "1d" else data.crypto_intraday(sym, b, 400)
        return df, bias_series(df, hi, b), f"{TF_LABEL[b]} structure"
    except Exception:
        return df, None, ""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Smart Money Concepts: structure, CHoCH, FVG, liquidity sweeps, setups.")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--tf", default="1d", choices=list(PRESETS))
    ap.add_argument("--market", default="crypto", choices=["crypto", "psx"])
    ap.add_argument("--list", dest="lst", default="")
    ap.add_argument("--csv", default="")
    ap.add_argument("--account", type=float, default=0.0)
    ap.add_argument("--risk", type=float, default=1.0)
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--research", default="", metavar="FOLDER",
                    help="previous rules vs strict filter on every 5-minute candle file in FOLDER")
    ap.add_argument("--all-setups", action="store_true", help="v4.15 behaviour: no strict filter")
    ap.add_argument("--trades", action="store_true", help="also print this symbol's replayed trades")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    global STRICT
    if a.all_setups:
        STRICT = False
    if a.research:
        print(research_table(research(a.research)).round(2).to_string(index=False))
        return
    if a.study:
        tr, fun = study()
        print("SMC setups on the bundled real daily candles (PORTAL, XAI, PIXEL)\n")
        print(fun.to_string(index=False), "\n")
        print(study_table(tr).round(2).to_string(index=False))
        return
    cur = "$" if a.market == "crypto" else "Rs "
    if a.csv:
        an = analyse(pd.read_csv(a.csv), a.symbols[0] if a.symbols else a.csv.split("/")[-1].split("_")[0],
                     a.market, a.tf)
        print(report(an, cur, a.account, a.risk))
        if a.trades:
            print(trades(an).drop(columns=["arm_i"], errors="ignore").round(4).to_string(index=False))
        return
    syms = list(a.symbols)
    if a.lst:
        import data
        syms += data.crypto_universe(a.lst) if a.market == "crypto" else data.psx_universe(a.lst)
    if not syms:
        ap.error("give at least one symbol, --list, --csv or --study")
    res = []
    for s in dict.fromkeys(syms):
        try:
            df, bias, src = _load(s, a.market, a.tf)
            res.append(analyse(df, s, a.market, a.tf, bias=bias, bias_src=src))
        except Exception as e:
            print(f"{s}: no data ({type(e).__name__}: {str(e)[:80]})", file=sys.stderr)
    res.sort(key=lambda x: (ACTION_RANK.get(x.action, 9), -(x.setup.score if x.setup else 0)))
    for an in res:
        print(report(an, cur, a.account, a.risk), "\n")
        if a.trades and len(res) == 1:
            print(trades(an).drop(columns=["arm_i"], errors="ignore").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
