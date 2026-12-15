"""Chart patterns and support / resistance for Mizan.

1. Swing points (pivots): a zigzag that only counts a swing high once price has fallen at least
   1.5 ATR from it (and a swing low once price has risen 1.5 ATR). Each pivot records the bar
   where it was CONFIRMED, so nothing here uses prices that weren't known yet.
2. Support / resistance: swing highs and lows that cluster at the same price. More touches =
   stronger level.
3. Trendline patterns: lines fitted through the latest swing highs and lows, classified by their
   slopes (wedges, triangles, channels, rectangles, broadening).
4. Reversal patterns: double top / bottom, head and shoulders / inverse.
5. History: the same detector run through this symbol's past, then each breakout replayed to
   see how often the textbook direction and target actually happened here.

Patterns describe what traders usually do at these shapes. They fail often, which is why each
one comes with an invalidation level (where the idea is wrong) as well as a target.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PIVOT_ATR = 1.5        # swing size needed to confirm a pivot, in ATRs
EARLY_ATR = 0.6        # a smaller pullback that marks the latest swing as provisional
LOOKBACK = 150         # bars a trendline pattern may span
BREAK_ATR = 0.15       # a close this far beyond a line counts as a breakout
STALE_BARS = 15        # breakouts older than this are history, not a live pattern
FLAT_ATR = 0.8         # a line moving less than this (in ATRs) over the pattern is flat

# name: (bias, short meaning, what usually happens next, how to trade it)
INFO = {
    "Rising wedge": (-1, "Price makes higher highs and higher lows, but the lows rise faster, so the "
                     "range narrows. Buyers are losing strength on every push up.",
                     "Usually breaks DOWN through the lower line, often falling back to where the wedge began.",
                     "Don't buy inside it. If you hold, a close below the lower line is the exit signal."),
    "Falling wedge": (1, "Price makes lower highs and lower lows, but the lows fall more slowly, so the "
                      "range narrows. Sellers are running out of steam.",
                      "Usually breaks UP through the upper line, often climbing back to where the wedge began.",
                      "Buy on a close above the upper line, stop under the last swing low."),
    "Ascending triangle": (1, "A flat ceiling with rising lows. Buyers keep stepping in higher while sellers "
                           "defend one price.", "Usually breaks UP through the flat top.",
                           "Buy on a strong-volume close above the flat top; stop under the rising line."),
    "Descending triangle": (-1, "A flat floor with falling highs. Sellers keep pressing lower while buyers "
                            "defend one price.", "Usually breaks DOWN through the flat floor.",
                            "Avoid buying; a close below the floor is an exit signal."),
    "Symmetrical triangle": (0, "Lower highs and higher lows squeezing toward a point. The market is "
                             "undecided and coiling.", "Breaks either way, more often in the direction of "
                             "the trend before it.", "Wait for the break. Buy only a close above the "
                             "upper line, with a stop under the lower line."),
    "Rising channel": (1, "Two parallel rising lines: an orderly uptrend.",
                       "Price tends to keep bouncing between the lines; a close below the lower line ends the uptrend.",
                       "Buy near the lower line, take profit near the upper line; exit on a close below the channel."),
    "Falling channel": (-1, "Two parallel falling lines: an orderly downtrend.",
                        "Price tends to keep falling; a close above the upper line can start a turn up.",
                        "Don't buy inside it. A close above the upper line is the first sign of change."),
    "Rectangle": (0, "A flat top and flat bottom: a trading range where neither side is winning.",
                  "Breaks either way; the move often equals the range's height.",
                  "Buy near support or on a close above resistance; stop just beyond the other side."),
    "Broadening pattern": (0, "Highs getting higher and lows getting lower: swings are getting wilder.",
                           "Unpredictable; often seen near tops.", "Best avoided: stops get hit easily."),
    "Double top": (-1, "Two peaks at about the same price with a dip between. Buyers failed twice at the same level.",
                   "If price closes below the dip (the neckline), it usually falls about as far as the peak was above it.",
                   "Exit or avoid on a close below the neckline. Invalid above the peaks."),
    "Double bottom": (1, "Two lows at about the same price with a bounce between. Sellers failed twice at the same level.",
                      "If price closes above the bounce high (the neckline), it usually rises about as far as the low was below it.",
                      "Buy on a close above the neckline; stop under the lows."),
    "Head and shoulders": (-1, "Three peaks, the middle one highest, with a neckline under them. A classic top.",
                           "A close below the neckline usually leads to a fall about the size of head-to-neckline.",
                           "Exit or avoid on a close below the neckline. Invalid above the right shoulder."),
    "Inverse head and shoulders": (1, "Three lows, the middle one lowest, with a neckline over them. A classic bottom.",
                                   "A close above the neckline usually leads to a rise about the size of head-to-neckline.",
                                   "Buy on a close above the neckline; stop under the right shoulder."),
}
REVERSALS = {"Double top", "Double bottom", "Head and shoulders", "Inverse head and shoulders"}


@dataclass
class Pivot:
    i: int
    price: float
    kind: str          # "H" or "L"
    confirm: int       # bar where the swing was confirmed
    provisional: bool = False


@dataclass
class Pattern:
    name: str
    bias: int                      # textbook direction: 1 up, -1 down, 0 either
    start_i: int
    end_i: int                     # bar the lines are evaluated at (as-of bar)
    upper: tuple[float, float] | None = None     # (slope, intercept) on bar index
    lower: tuple[float, float] | None = None
    points: list[tuple[int, float]] = field(default_factory=list)   # key pivots for drawing
    neckline: tuple[float, float] | None = None
    status: str = "forming"        # forming | up | down
    break_i: int | None = None
    trigger_up: float = float("nan")
    trigger_down: float = float("nan")
    target: float = float("nan")
    invalid: float = float("nan")
    touches: int = 0
    early: bool = False            # uses the latest swing before it is fully confirmed

    def line(self, which: str, i: float) -> float:
        ab = {"upper": self.upper, "lower": self.lower, "neck": self.neckline}[which]
        return float(ab[0] * i + ab[1]) if ab else float("nan")


# ----------------------------------------------------------------------------
# Pivots
# ----------------------------------------------------------------------------
def _atr(d: pd.DataFrame) -> np.ndarray:
    a = d["atr"].to_numpy(float) if "atr" in d else np.full(len(d), np.nan)
    rng = (d["high"] - d["low"]).rolling(14, min_periods=1).mean().to_numpy(float)
    a = np.where(np.isfinite(a) & (a > 0), a, rng)
    return np.where(a > 0, a, np.nanmean(rng) if np.isfinite(np.nanmean(rng)) else 1.0)


def pivots(d: pd.DataFrame, k: float = PIVOT_ATR) -> list[Pivot]:
    h, l = d["high"].to_numpy(float), d["low"].to_numpy(float)
    a = _atr(d)
    out: list[Pivot] = []
    hi = lo = 0
    direction = 0                       # 1 = up-leg (seeking a high), -1 = down-leg (seeking a low)
    for t in range(1, len(d)):
        if direction >= 0 and h[t] >= h[hi]:
            hi = t
        if direction <= 0 and l[t] <= l[lo]:
            lo = t
        thr = k * a[t]
        if direction >= 0 and t > hi and h[hi] - l[t] >= thr:
            out.append(Pivot(hi, float(h[hi]), "H", t))
            direction, lo = -1, t
        elif direction <= 0 and t > lo and h[t] - l[lo] >= thr:
            out.append(Pivot(lo, float(l[lo]), "L", t))
            direction, hi = 1, t
    return out


# ----------------------------------------------------------------------------
# Support and resistance
# ----------------------------------------------------------------------------
@dataclass
class Level:
    price: float
    touches: int
    last_i: int
    kind: str          # "support" or "resistance" relative to the latest close


def levels(d: pd.DataFrame, piv: list[Pivot] | None = None, t: int | None = None,
           bars: int = 250, keep: int = 3) -> list[Level]:
    """Price levels where swing highs and lows cluster (at least 2 touches)."""
    t = len(d) - 1 if t is None else t
    piv = pivots(d) if piv is None else piv
    a = _atr(d)[t]
    close = float(d["close"].iloc[t])
    pts = sorted((p.price, p.i) for p in piv if p.confirm <= t and p.i >= t - bars)
    tol = max(0.5 * a, close * 0.006)
    clusters: list[list[tuple[float, int]]] = []
    for pr, i in pts:
        if clusters and pr - np.mean([x for x, _ in clusters[-1]]) <= tol:
            clusters[-1].append((pr, i))
        else:
            clusters.append([(pr, i)])
    out = [Level(float(np.mean([x for x, _ in c])), len(c), max(i for _, i in c), "")
           for c in clusters if len(c) >= 2]
    for lv in out:
        lv.kind = "support" if lv.price < close else "resistance"
    sup = sorted([x for x in out if x.kind == "support"], key=lambda x: -x.price)[:keep]
    res = sorted([x for x in out if x.kind == "resistance"], key=lambda x: x.price)[:keep]
    return sup + res


# ----------------------------------------------------------------------------
# Trendline patterns
# ----------------------------------------------------------------------------
def _fit(pts: list[Pivot]) -> tuple[float, float, float]:
    x = np.array([p.i for p in pts], float)
    y = np.array([p.price for p in pts], float)
    if len(pts) == 2:
        s = (y[1] - y[0]) / (x[1] - x[0]) if x[1] != x[0] else 0.0
        return s, y[0] - s * x[0], 0.0
    s, b = np.polyfit(x, y, 1)
    return float(s), float(b), float(np.max(np.abs(y - (s * x + b))))


def _classify(su: float, sl: float, span: int, a: float, w0: float, w1: float) -> str | None:
    cu, cl = su * span / a, sl * span / a               # movement over the pattern, in ATRs
    up_u, dn_u, flat_u = cu > FLAT_ATR, cu < -FLAT_ATR, abs(cu) <= FLAT_ATR
    up_l, dn_l, flat_l = cl > FLAT_ATR, cl < -FLAT_ATR, abs(cl) <= FLAT_ATR
    conv, div = w1 < 0.75 * w0, w1 > 1.35 * w0
    if div:
        return "Broadening pattern"
    if up_u and up_l:
        return "Rising wedge" if conv else "Rising channel"
    if dn_u and dn_l:
        return "Falling wedge" if conv else "Falling channel"
    if flat_u and up_l and conv:
        return "Ascending triangle"
    if dn_u and flat_l and conv:
        return "Descending triangle"
    if dn_u and up_l and conv:
        return "Symmetrical triangle"
    if flat_u and flat_l and not conv:
        return "Rectangle"
    return None


def _breakout(c: np.ndarray, a: np.ndarray, frm: int, t: int, up, dn) -> tuple[str, int | None]:
    for j in range(frm, t + 1):
        if np.isfinite(up(j)) and c[j] > up(j) + BREAK_ATR * a[j]:
            return "up", j
        if np.isfinite(dn(j)) and c[j] < dn(j) - BREAK_ATR * a[j]:
            return "down", j
    return "forming", None


def _trendline(d: pd.DataFrame, t: int, piv: list[Pivot], a: np.ndarray, c: np.ndarray) -> Pattern | None:
    P = [p for p in piv if p.confirm <= t and p.i >= t - LOOKBACK]
    H = [p for p in P if p.kind == "H"]
    L = [p for p in P if p.kind == "L"]
    if len(H) < 2 or len(L) < 2:
        return None
    at = a[t]
    combos = sorted({(mh, ml) for mh in (4, 3, 2) for ml in (4, 3, 2) if mh <= len(H) and ml <= len(L)},
                    key=lambda x: -(x[0] + x[1]))
    for mh, ml in combos:
        hs, ls = H[-mh:], L[-ml:]
        start = min(hs[0].i, ls[0].i)
        last_piv = max(hs[-1].i, ls[-1].i)
        if t - start < 15 or last_piv - start < 10:
            continue
        su, bu, eu = _fit(hs)
        sl, bl, el = _fit(ls)
        if max(eu, el) > 0.45 * at:
            continue
        w0 = (su * start + bu) - (sl * start + bl)
        w1 = (su * t + bu) - (sl * t + bl)
        if w0 < 1.0 * at or w1 < 0.25 * at:          # too thin, or the lines have met (apex passed)
            continue
        # bars inside the pattern must mostly respect the lines
        idx = np.arange(start, last_piv + 1)
        cc = c[idx]
        outside = ((cc > su * idx + bu + 0.5 * at) | (cc < sl * idx + bl - 0.5 * at)).mean()
        if outside > 0.08:
            continue
        name = _classify(su, sl, t - start, at, w0, w1)
        if name is None:
            continue
        p = Pattern(name, INFO[name][0], start, t, (su, bu), (sl, bl),
                    points=[(x.i, x.price) for x in sorted(hs + ls, key=lambda q: q.i)], touches=mh + ml)
        p.status, p.break_i = _breakout(c, a, last_piv + 1, t, lambda j: su * j + bu, lambda j: sl * j + bl)
        if p.break_i is not None and t - p.break_i > STALE_BARS:
            return None
        p.trigger_up, p.trigger_down = su * t + bu, sl * t + bl
        lo_p, hi_p = ls[-1].price, hs[-1].price
        if p.status == "up":
            base = su * p.break_i + bu
            p.target = (su * start + bu) if name == "Falling wedge" else base + w0
            p.invalid = lo_p - 0.25 * at
        elif p.status == "down":
            base = sl * p.break_i + bl
            p.target = (sl * start + bl) if name == "Rising wedge" else base - w0
            p.invalid = hi_p + 0.25 * at
        else:
            up_target = (su * start + bu) if name == "Falling wedge" else p.trigger_up + w0
            dn_target = (sl * start + bl) if name == "Rising wedge" else p.trigger_down - w0
            p.target = dn_target if p.bias < 0 else up_target
            p.invalid = (hi_p + 0.25 * at) if p.bias < 0 else (lo_p - 0.25 * at)
        return p
    return None


# ----------------------------------------------------------------------------
# Reversal patterns
# ----------------------------------------------------------------------------
def _reversals(d: pd.DataFrame, t: int, piv: list[Pivot], a: np.ndarray, c: np.ndarray) -> list[Pattern]:
    P = [p for p in piv if p.confirm <= t]
    at = a[t]
    out: list[Pattern] = []
    # Double top / bottom: last three pivots X-Y-X
    if len(P) >= 3:
        p1, mid, p2 = P[-3:]
        for kind, name, sgn in (("H", "Double top", -1), ("L", "Double bottom", 1)):
            if p1.kind != kind or p2.kind != kind or t - p2.i > 40 or p2.i - p1.i < 8:
                continue
            depth = (min(p1.price, p2.price) - mid.price) if kind == "H" else (mid.price - max(p1.price, p2.price))
            if abs(p1.price - p2.price) > 0.75 * at or depth < 2.0 * at:
                continue
            neck = mid.price
            extreme = max(p1.price, p2.price) if kind == "H" else min(p1.price, p2.price)
            after = c[p2.i + 1:t + 1]
            if (kind == "H" and (after > extreme + 0.3 * at).any()) or \
               (kind == "L" and (after < extreme - 0.3 * at).any()):
                continue                                  # broke the wrong way: pattern failed
            pat = Pattern(name, sgn, p1.i, t, neckline=(0.0, neck),
                          points=[(p1.i, p1.price), (mid.i, mid.price), (p2.i, p2.price)], touches=3)
            st, bi = _breakout(c, a, p2.i + 1, t,
                               (lambda j: neck) if kind == "L" else (lambda j: np.nan),
                               (lambda j: neck) if kind == "H" else (lambda j: np.nan))
            if bi is not None and t - bi > STALE_BARS:
                continue
            pat.status, pat.break_i = st, bi
            h = abs(extreme - neck)
            pat.target = neck - h if kind == "H" else neck + h
            pat.invalid = extreme + 0.25 * at if kind == "H" else extreme - 0.25 * at
            pat.trigger_down = neck if kind == "H" else float("nan")
            pat.trigger_up = neck if kind == "L" else float("nan")
            out.append(pat)
    # Head and shoulders / inverse: last five pivots S-N-H-N-S
    if len(P) >= 5:
        s1, n1, hd, n2, s2 = P[-5:]
        for kind, name, sgn in (("H", "Head and shoulders", -1), ("L", "Inverse head and shoulders", 1)):
            if s1.kind != kind or hd.kind != kind or s2.kind != kind or t - s2.i > 40:
                continue
            m = 1 if kind == "H" else -1
            if not (m * (hd.price - s1.price) > 0.5 * at and m * (hd.price - s2.price) > 0.5 * at):
                continue
            if abs(s1.price - s2.price) > 1.5 * at:
                continue
            ns = (n2.price - n1.price) / (n2.i - n1.i) if n2.i != n1.i else 0.0
            nb = n1.price - ns * n1.i
            after = c[s2.i + 1:t + 1]
            if (kind == "H" and (after > s2.price + 0.3 * at).any()) or \
               (kind == "L" and (after < s2.price - 0.3 * at).any()):
                continue
            pat = Pattern(name, sgn, s1.i, t, neckline=(ns, nb), touches=5,
                          points=[(x.i, x.price) for x in (s1, n1, hd, n2, s2)])
            neck_fn = lambda j: ns * j + nb
            st, bi = _breakout(c, a, s2.i + 1, t,
                               neck_fn if kind == "L" else (lambda j: np.nan),
                               neck_fn if kind == "H" else (lambda j: np.nan))
            if bi is not None and t - bi > STALE_BARS:
                continue
            pat.status, pat.break_i = st, bi
            h = abs(hd.price - neck_fn(hd.i))
            at_break = neck_fn(bi if bi is not None else t)
            pat.target = at_break - h if kind == "H" else at_break + h
            pat.invalid = s2.price + 0.25 * at if kind == "H" else s2.price - 0.25 * at
            if kind == "H":
                pat.trigger_down = neck_fn(t)
            else:
                pat.trigger_up = neck_fn(t)
            out.append(pat)
    return out


def provisional(d: pd.DataFrame, t: int, piv: list[Pivot], a: np.ndarray) -> Pivot | None:
    """The latest swing, before it is confirmed: the extreme since the last confirmed pivot,
    once price has pulled back EARLY_ATR from it. Uses only bars up to t."""
    conf = [p for p in piv if p.confirm <= t]
    if not conf:
        return None
    last = conf[-1]
    j0 = last.i + 1
    if t - j0 < 2:
        return None
    h, l = d["high"].to_numpy(float), d["low"].to_numpy(float)
    if last.kind == "H":                               # looking for the next low
        j = j0 + int(np.argmin(l[j0:t + 1]))
        if j < t and h[j:t + 1].max() - l[j] >= EARLY_ATR * a[t]:
            return Pivot(j, float(l[j]), "L", t, True)
    else:                                              # looking for the next high
        j = j0 + int(np.argmax(h[j0:t + 1]))
        if j < t and h[j] - l[j:t + 1].min() >= EARLY_ATR * a[t]:
            return Pivot(j, float(h[j]), "H", t, True)
    return None


def detect(d: pd.DataFrame, t: int | None = None, piv: list[Pivot] | None = None,
           early: bool = True) -> list[Pattern]:
    """Every live pattern as of bar t (default: the latest bar), most important first.

    With early=True the latest, not-yet-confirmed swing is included, so a pattern can be
    recognised while it is still forming instead of after the move."""
    t = len(d) - 1 if t is None else t
    if t < 30:
        return []
    piv = pivots(d) if piv is None else piv
    a, c = _atr(d), d["close"].to_numpy(float)
    conf = [p for p in piv if p.confirm <= t]
    sets = [(conf, False)]
    if early:
        pv = provisional(d, t, piv, a)
        if pv is not None:
            sets.insert(0, (conf + [pv], True))
    found, tl = [], None
    for pv_set, is_early in sets:
        for r in _reversals(d, t, pv_set, a, c):
            if all(r.name != f.name for f in found):
                r.early = is_early
                found.append(r)
        if tl is None:
            tl = _trendline(d, t, pv_set, a, c)
            if tl is not None:
                tl.early = is_early
    # A trendline fit across a reversal pattern's swings is the same move seen twice; keep the reversal.
    if tl is not None and not any(tl.start_i < r.points[-1][0] for r in found):
        found.append(tl)
    for p in found:
        p.target, p.invalid = float(p.target), float(p.invalid)
        p.trigger_up, p.trigger_down = float(p.trigger_up), float(p.trigger_down)
    rank = {"up": 0, "down": 0, "forming": 1}
    return sorted(found, key=lambda p: (rank[p.status], p.name not in REVERSALS, -p.start_i))


# ----------------------------------------------------------------------------
# Before the break: how close, how mature, and which way it leans
# ----------------------------------------------------------------------------
@dataclass
class Watch:
    dist_up_pct: float = float("nan")      # % rise needed to break the upper line / neckline
    dist_dn_pct: float = float("nan")      # % fall needed to break the lower line / neckline
    dist_up_atr: float = float("nan")
    dist_dn_atr: float = float("nan")
    near: str = ""                         # "up", "down" or "" (within half an ATR of a line)
    maturity: float = float("nan")         # % of the way from the start to where the lines meet
    position: float = float("nan")         # where the close sits inside the pattern, 0 low .. 100 high
    volume_ratio: float = float("nan")     # recent volume vs volume early in the pattern
    lean: int = 0                          # 1 up, -1 down, 0 undecided
    clues: list[tuple[str, int]] = field(default_factory=list)   # (plain clue, +1 / -1 / 0)


def watch(d: pd.DataFrame, p: Pattern, score: float | None = None, track: dict | None = None) -> Watch:
    """Early-warning read of a forming pattern."""
    w = Watch()
    t = p.end_i
    c = float(d["close"].iloc[t])
    a = _atr(d)[t]
    up, dn = p.trigger_up, p.trigger_down
    if np.isfinite(up):
        w.dist_up_pct, w.dist_up_atr = (up / c - 1) * 100, (up - c) / a
    if np.isfinite(dn):
        w.dist_dn_pct, w.dist_dn_atr = (dn / c - 1) * 100, (c - dn) / a
    if np.isfinite(w.dist_up_atr) and w.dist_up_atr <= 0.5:
        w.near = "up"
    if np.isfinite(w.dist_dn_atr) and w.dist_dn_atr <= 0.5 and \
            (not w.near or w.dist_dn_atr < w.dist_up_atr):
        w.near = "down"
    if p.upper and p.lower:
        if p.upper[0] != p.lower[0]:
            apex = (p.lower[1] - p.upper[1]) / (p.upper[0] - p.lower[0])
            if apex > t:
                w.maturity = (t - p.start_i) / (apex - p.start_i) * 100
        u, l = p.line("upper", t), p.line("lower", t)
        if u > l:
            w.position = float(np.clip((c - l) / (u - l) * 100, 0, 100))
    elif p.neckline is not None and p.points:
        ext = p.points[2][1] if p.name in ("Head and shoulders", "Inverse head and shoulders") else p.points[0][1]
        neck = p.line("neck", t)
        lo_, hi_ = sorted((ext, neck))
        if hi_ > lo_:
            w.position = float(np.clip((c - lo_) / (hi_ - lo_) * 100, 0, 100))
    v = d["volume"].to_numpy(float)[p.start_i:t + 1]
    if len(v) >= 9 and np.nansum(v) > 0:
        third = len(v) // 3
        early_v, late_v = np.nanmean(v[:third]), np.nanmean(v[-third:])
        if early_v > 0:
            w.volume_ratio = late_v / early_v

    clues: list[tuple[str, int]] = []
    if p.bias:
        clues.append((f"A {p.name.lower()} usually breaks {'up' if p.bias > 0 else 'down'}.", p.bias))
    if np.isfinite(w.position) and p.name not in REVERSALS:
        if w.position >= 70:
            clues.append(("Price is pressing against the upper side of the pattern.", 1))
        elif w.position <= 30:
            clues.append(("Price is sagging toward the lower side of the pattern.", -1))
        else:
            clues.append(("Price is in the middle of the pattern: no pressure either way yet.", 0))
    if score is not None and np.isfinite(score):
        if score >= 2:
            clues.append((f"The signal score is positive ({score:+.1f}): momentum favours buyers.", 1))
        elif score <= -2:
            clues.append((f"The signal score is negative ({score:+.1f}): momentum favours sellers.", -1))
    if np.isfinite(w.volume_ratio) and w.volume_ratio < 0.8:
        clues.append(("Volume has dried up inside the pattern, which often comes just before a breakout.", 0))
    if track and track.get("seen", 0) >= 5 and np.isfinite(track.get("expected_dir_pct", np.nan)) and p.bias:
        pct = track["expected_dir_pct"]
        if pct >= 60:
            clues.append((f"On this symbol it broke the textbook way {pct:.0f}% of {track['seen']} times.", p.bias))
        elif pct <= 40:
            clues.append((f"On this symbol it broke the textbook way only {pct:.0f}% of {track['seen']} times.", -p.bias))
    w.clues = clues
    total = sum(x for _, x in clues)
    w.lean = 1 if total >= 2 else -1 if total <= -2 else 0
    return w


# ----------------------------------------------------------------------------
# History: how did each pattern's breakouts work on this symbol?
# ----------------------------------------------------------------------------
def history(d: pd.DataFrame, step: int = 2, max_hold: int = 40, cost: float = 0.002,
            late: int = 5) -> pd.DataFrame:
    """Every past breakout found as it would have been seen at the time, then replayed:
    entry at the next open after it was seen, exit at the target, the invalidation level or after
    `max_hold` bars. Down-breaks are measured as 'was avoiding / exiting right?' (no shorting)."""
    n = len(d)
    if n < 80:
        return pd.DataFrame()
    piv = pivots(d)
    a = _atr(d)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    seen: set = set()
    rows = []
    for t in range(60, n - 1, step):
        for p in detect(d, t, piv):
            if p.status == "forming" or p.break_i is None or t - p.break_i > late:
                continue
            key = (p.name, p.start_i, p.status)
            if key in seen:
                continue
            seen.add(key)
            e = o[t + 1]
            if not (e > 0) or not np.isfinite(p.target) or not np.isfinite(p.invalid):
                continue
            up = p.status == "up"
            out, px, bars = "time", c[min(t + max_hold, n - 1)], min(max_hold, n - 1 - t)
            for k in range(t + 1, min(t + max_hold, n - 1) + 1):
                hit_t = h[k] >= p.target if up else l[k] <= p.target
                hit_s = l[k] <= p.invalid if up else h[k] >= p.invalid
                if hit_s:                          # same-bar ties count against the pattern
                    out, px, bars = "invalid", p.invalid, k - t
                    break
                if hit_t:
                    out, px, bars = "target", p.target, k - t
                    break
            move = (px / e - 1) * 100 * (1 if up else -1) - 2 * cost * 100
            rows.append(dict(date=d["date"].iloc[t], pattern=p.name, bias=p.bias, broke=p.status,
                             as_expected=(p.bias == 0) or (p.bias == (1 if up else -1)),
                             outcome=out, move_pct=move, bars=bars, open=(t + max_hold > n - 1 and out == "time")))
    return pd.DataFrame(rows)


def history_table(hist: pd.DataFrame) -> pd.DataFrame:
    cols = ["pattern", "seen", "expected_dir_pct", "target_first_pct", "avg_move"]
    if hist.empty:
        return pd.DataFrame(columns=cols)
    done = hist[~hist.open.astype(bool)].copy()
    if done.empty:
        return pd.DataFrame(columns=cols)
    done["hit"] = (done.outcome == "target").astype(float)
    done["exp"] = done.as_expected.astype(float)
    done["two_way"] = (done.bias == 0)
    g = done.groupby("pattern")
    t = pd.DataFrame({"seen": g.size(), "expected_dir_pct": g.exp.mean() * 100,
                      "target_first_pct": g.hit.mean() * 100, "avg_move": g.move_pct.mean(),
                      "two_way": g.two_way.all()}).reset_index()
    t.loc[t.two_way, "expected_dir_pct"] = np.nan          # no textbook direction to test
    return t[cols].sort_values("seen", ascending=False).reset_index(drop=True)


def readiness_check(pats: list[Pattern], plan_stop: float) -> list[tuple[str, str, str]]:
    """One line for Trade readiness from the most important live pattern."""
    if not pats:
        return []
    p = pats[0]
    if p.status == "up" and p.bias >= 0:
        return [("Chart pattern", "pass", f"{p.name} broke upward; textbook target {p.target:,.2f}.")]
    if p.status == "down":
        return [("Chart pattern", "fail", f"{p.name} broke downward. Sellers are in control until price "
                                          f"gets back above {p.invalid:,.2f}.")]
    if p.status == "up" and p.bias < 0:
        return [("Chart pattern", "warn", f"{p.name} broke up against its usual direction; treat with care.")]
    if p.bias < 0:
        return [("Chart pattern", "warn", f"A {p.name.lower()} is forming. It usually breaks down; a close "
                                          f"below {p.trigger_down:,.2f} would confirm it.")]
    if p.bias > 0:
        return [("Chart pattern", "pass", f"A {p.name.lower()} is forming. It usually breaks up; a close above "
                                          f"{p.trigger_up:,.2f} would confirm it.")]
    return [("Chart pattern", "warn", f"A {p.name.lower()} is forming: direction undecided until it breaks.")]


# ----------------------------------------------------------------------------
# Picture guide: simple drawings of each pattern and where it usually goes next
# ----------------------------------------------------------------------------
def _zig(upper, lower, n, first="L", x1=8.0):
    pts = []
    for k in range(n + 1):
        x = x1 * k / n
        f = x / x1
        hi = upper[0] + (upper[1] - upper[0]) * f
        lo = lower[0] + (lower[1] - lower[0]) * f
        pts.append((x, lo if (k % 2 == 0) == (first == "L") else hi))
    return pts


def _g(upper, lower, n, first, brk, direction):
    path = _zig(upper, lower, n, first)
    return dict(path=path, upper=((0, upper[0]), (8, upper[1])), lower=((0, lower[0]), (8, lower[1])),
                neck=None, brk=[path[-1], brk], dir=direction)


GUIDE = {
    "Rising wedge": _g((6, 9), (2, 8.4), 8, "L", (10.5, 4.0), -1),
    "Falling wedge": _g((9, 3.2), (6, 1.8), 8, "H", (10.5, 7.5), 1),
    "Ascending triangle": _g((8, 8), (2, 7.4), 8, "L", (10.5, 11), 1),
    "Descending triangle": _g((8, 2.6), (2, 2), 8, "H", (10.5, -1), -1),
    "Symmetrical triangle": _g((9, 5.6), (1, 4.6), 8, "H", (10.5, 8.5), 0),
    "Rising channel": _g((5, 10), (2, 7), 8, "L", (10.5, 11.5), 1),
    "Falling channel": _g((9, 4), (6, 1), 8, "H", (10.5, -0.5), -1),
    "Rectangle": _g((8, 8), (3, 3), 8, "L", (10.5, 10.5), 0),
    "Double top": dict(path=[(0, 2), (2.5, 8), (4.5, 5), (6.5, 8), (8, 5)], upper=None, lower=None,
                       neck=((2.5, 5), (10, 5)), brk=[(8, 5), (10.5, 2)], dir=-1),
    "Double bottom": dict(path=[(0, 8), (2.5, 2), (4.5, 5), (6.5, 2), (8, 5)], upper=None, lower=None,
                          neck=((2.5, 5), (10, 5)), brk=[(8, 5), (10.5, 8)], dir=1),
    "Head and shoulders": dict(path=[(0, 2), (1.5, 6), (3, 4), (4.5, 8.5), (6, 4), (7.2, 6), (8.2, 4)],
                               upper=None, lower=None, neck=((1.5, 4), (10, 4)), brk=[(8.2, 4), (10.5, 0.5)], dir=-1),
    "Inverse head and shoulders": dict(path=[(0, 8), (1.5, 4), (3, 6), (4.5, 1.5), (6, 6), (7.2, 4), (8.2, 6)],
                                       upper=None, lower=None, neck=((1.5, 6), (10, 6)), brk=[(8.2, 6), (10.5, 9.5)], dir=1),
}
