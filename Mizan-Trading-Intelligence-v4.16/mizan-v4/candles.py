"""Candlestick patterns for Mizan: what the candle says, what to watch on the
next candle, and what actually happened after the same pattern in the past.

Patterns are context, not votes: they do NOT change the signal score. On their
own they are weak evidence, so each one is shown next to its own track record
on the symbol you are looking at.

Every pattern uses only the current and earlier candles (no look-ahead).
Gaps are not required, so the same rules work for 24/7 crypto.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# key: (name, bias, candles used, what the candle is saying)
PATTERNS: dict[str, tuple[str, int, int, str]] = {
    "morning_star": ("Morning star", 1, 3,
        "A big red candle, then a small undecided candle, then a strong green candle. "
        "Sellers ran out of energy and buyers took over."),
    "evening_star": ("Evening star", -1, 3,
        "A big green candle, then a small undecided candle, then a strong red candle. "
        "Buyers ran out of energy and sellers took over."),
    "three_soldiers": ("Three white soldiers", 1, 3,
        "Three solid green candles in a row, each closing higher. Buyers are in steady control."),
    "three_crows": ("Three black crows", -1, 3,
        "Three solid red candles in a row, each closing lower. Sellers are in steady control."),
    "bull_engulfing": ("Bullish engulfing", 1, 2,
        "After a fall, a green candle completely covered the previous red candle. "
        "Buyers overpowered sellers in one session."),
    "bear_engulfing": ("Bearish engulfing", -1, 2,
        "After a rise, a red candle completely covered the previous green candle. "
        "Sellers overpowered buyers in one session."),
    "piercing": ("Piercing line", 1, 2,
        "After a fall, a green candle recovered more than half of the previous red candle. "
        "Buyers are fighting back."),
    "dark_cloud": ("Dark cloud cover", -1, 2,
        "After a rise, a red candle erased more than half of the previous green candle. "
        "Sellers are pushing back."),
    "bull_harami": ("Bullish harami", 1, 2,
        "After a fall, a small green candle sat inside the previous big red candle. "
        "Selling pressure is fading, but buyers haven't proved themselves yet."),
    "bear_harami": ("Bearish harami", -1, 2,
        "After a rise, a small red candle sat inside the previous big green candle. "
        "Buying pressure is fading, but sellers haven't proved themselves yet."),
    "hammer": ("Hammer", 1, 1,
        "After a fall, price dropped hard during the session but buyers pushed it back up "
        "to close near the high. Sellers were rejected at the lows."),
    "shooting_star": ("Shooting star", -1, 1,
        "After a rise, price jumped during the session but sellers pushed it back down "
        "to close near the low. Buyers were rejected at the highs."),
    "inverted_hammer": ("Inverted hammer", 1, 1,
        "After a fall, buyers tried to push up but couldn't hold it. It shows first signs of "
        "buying interest; it needs a green candle next to mean anything."),
    "hanging_man": ("Hanging man", -1, 1,
        "After a rise, sellers pushed price down sharply during the session. It closed back up, "
        "but the dip is a warning that buyers are losing grip."),
    "bull_marubozu": ("Bullish marubozu", 1, 1,
        "A big green candle with almost no wicks: buyers controlled the whole session from "
        "open to close."),
    "bear_marubozu": ("Bearish marubozu", -1, 1,
        "A big red candle with almost no wicks: sellers controlled the whole session from "
        "open to close."),
    "doji": ("Doji", 0, 1,
        "Open and close are almost the same. Buyers and sellers are evenly matched and the "
        "market is undecided. After a long move it can warn of a turn."),
    "inside_bar": ("Inside bar", 0, 1,
        "The whole candle sits inside the previous candle's range. The market is pausing and "
        "coiling; the break of the previous candle's high or low shows the next direction."),
}
ORDER = list(PATTERNS)                      # most significant first
COLS = [f"cdl_{k}" for k in ORDER]
BIAS_WORD = {1: "bullish", -1: "bearish", 0: "neutral"}


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def add_patterns(d: pd.DataFrame) -> pd.DataFrame:
    """Add one boolean column per pattern, plus cdl_name and cdl_bias."""
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    upper, lower = h - top, bot - l
    green, red = c > o, c < o
    avg = body.rolling(20, min_periods=5).mean().shift(1)
    long_ = body > 1.1 * avg
    small = body < 0.5 * avg

    def fell(k=1):   # the 5 candles before the pattern were falling
        return c.shift(k) < c.shift(k + 5)

    def rose(k=1):
        return c.shift(k) > c.shift(k + 5)

    o1, c1, o2, c2 = o.shift(1), c.shift(1), o.shift(2), c.shift(2)
    b1, b2 = body.shift(1), body.shift(2)
    g1, r1, g2, r2 = green.shift(1, fill_value=False), red.shift(1, fill_value=False), \
        green.shift(2, fill_value=False), red.shift(2, fill_value=False)

    p: dict[str, pd.Series] = {}
    p["doji"] = body <= 0.1 * rng
    pin_low = (lower >= 2 * body) & (upper <= 0.15 * rng) & (body <= 0.35 * rng) & (lower >= 0.55 * rng)
    pin_high = (upper >= 2 * body) & (lower <= 0.15 * rng) & (body <= 0.35 * rng) & (upper >= 0.55 * rng)
    p["hammer"] = pin_low & fell()
    p["hanging_man"] = pin_low & rose()
    p["shooting_star"] = pin_high & rose()
    p["inverted_hammer"] = pin_high & fell()
    p["bull_marubozu"] = green & (body >= 0.9 * rng) & long_
    p["bear_marubozu"] = red & (body >= 0.9 * rng) & long_
    p["inside_bar"] = (h < h.shift(1)) & (l > l.shift(1))

    p["bull_engulfing"] = r1 & green & (o <= c1) & (c >= o1) & (body > b1) & fell()
    p["bear_engulfing"] = g1 & red & (o >= c1) & (c <= o1) & (body > b1) & rose()
    mid1 = (o1 + c1) / 2
    p["piercing"] = (r1 & long_.shift(1, fill_value=False) & green & (o <= c1) & (c > mid1)
                     & (c < o1) & fell())
    p["dark_cloud"] = (g1 & long_.shift(1, fill_value=False) & red & (o >= c1) & (c < mid1)
                       & (c > o1) & rose())
    inside_body = (top <= np.maximum(o1, c1)) & (bot >= np.minimum(o1, c1)) & (body < 0.6 * b1)
    p["bull_harami"] = r1 & long_.shift(1, fill_value=False) & green & inside_body & fell()
    p["bear_harami"] = g1 & long_.shift(1, fill_value=False) & red & inside_body & rose()

    mid2 = (o2 + c2) / 2
    star = b1 < 0.5 * b2
    p["morning_star"] = (r2 & long_.shift(2, fill_value=False) & star & green & (c > mid2)
                         & (np.maximum(o1, c1) < mid2) & fell(2))
    p["evening_star"] = (g2 & long_.shift(2, fill_value=False) & star & red & (c < mid2)
                         & (np.minimum(o1, c1) > mid2) & rose(2))
    solid_g = green & (body > 0.6 * avg) & (upper <= 0.4 * body)
    solid_r = red & (body > 0.6 * avg) & (lower <= 0.4 * body)
    p["three_soldiers"] = (solid_g & solid_g.shift(1, fill_value=False) & solid_g.shift(2, fill_value=False)
                           & (c > c1) & (c1 > c2) & (o >= o1) & (o <= c1) & (o1 >= o2) & (o1 <= c2))
    p["three_crows"] = (solid_r & solid_r.shift(1, fill_value=False) & solid_r.shift(2, fill_value=False)
                        & (c < c1) & (c1 < c2) & (o <= o1) & (o >= c1) & (o1 <= o2) & (o1 >= c2))

    # An engulfing candle is not also a marubozu/doji for display: keep the bigger story first.
    out = pd.DataFrame({f"cdl_{k}": p[k].fillna(False).astype(bool) for k in ORDER}, index=d.index)
    names = np.full(len(d), "", dtype=object)
    bias = np.zeros(len(d))
    for k in reversed(ORDER):                       # most significant written last
        m = out[f"cdl_{k}"].to_numpy()
        names[m] = PATTERNS[k][0]
        bias[m] = PATTERNS[k][1]
    out["cdl_name"], out["cdl_bias"] = names, bias
    return pd.concat([d, out], axis=1)


# ----------------------------------------------------------------------------
# What happened next, historically, on this symbol
# ----------------------------------------------------------------------------
def pattern_stats(d: pd.DataFrame) -> pd.DataFrame:
    """For every pattern seen: how the NEXT candle and the next 5 candles closed.

    Returns are measured from the pattern candle's close. The first row is the
    baseline (any candle), which is what a pattern has to beat to be useful.
    """
    c = d["close"]
    nxt = (c.shift(-1) / c - 1) * 100
    f5 = (c.shift(-5) / c - 1) * 100

    def row(name, bias, mask):
        a, b = nxt[mask].dropna(), f5[mask].dropna()
        return dict(pattern=name, bias=BIAS_WORD.get(bias, ""), seen=int(mask.sum()),
                    next_up_pct=(a > 0).mean() * 100 if len(a) else np.nan,
                    next_avg=a.mean() if len(a) else np.nan,
                    five_up_pct=(b > 0).mean() * 100 if len(b) else np.nan,
                    five_avg=b.mean() if len(b) else np.nan)

    rows = [row("Any candle (baseline)", None, pd.Series(True, index=d.index))]
    for k in ORDER:
        m = d[f"cdl_{k}"]
        if m.any():
            rows.append(row(PATTERNS[k][0], PATTERNS[k][1], m))
    return pd.DataFrame(rows)


def recent_patterns(d: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    """The latest pattern candles and what the following candles actually did."""
    c = d["close"]
    hit = d[d["cdl_name"] != ""].tail(limit)
    idx = hit.index
    nxt = (c.shift(-1) / c - 1) * 100
    f5 = (c.shift(-5) / c - 1) * 100
    out = pd.DataFrame({
        "date": hit["date"].dt.date, "pattern": hit["cdl_name"],
        "bias": hit["cdl_bias"].map(BIAS_WORD), "close": hit["close"],
        "next_candle": nxt[idx], "after_5": f5[idx]})
    agree = np.sign(out["next_candle"]) == hit["cdl_bias"]
    out["result"] = np.where(out["next_candle"].isna(), "Waiting for next candle",
                    np.where(hit["cdl_bias"] == 0, "Neutral pattern",
                    np.where(agree, "Next candle agreed", "Next candle disagreed")))
    return out.iloc[::-1].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Reading the latest candle
# ----------------------------------------------------------------------------
@dataclass
class CandleView:
    date: str
    colour: str
    body_pct: float            # body as % of the whole candle
    upper_pct: float
    lower_pct: float
    close_pos: float           # where it closed inside its range, 0 = low, 100 = high
    plain: str                 # plain reading of the candle's shape
    patterns: list[dict] = field(default_factory=list)   # name, bias, meaning, watch, stats
    context: list[str] = field(default_factory=list)
    next_candle: list[str] = field(default_factory=list)


def _plain(colour, body_pct, upper_pct, lower_pct, close_pos, big) -> str:
    if body_pct <= 10:
        return "Tiny body: buyers and sellers finished level. The market is undecided."
    side = "Buyers" if colour == "green" else "Sellers"
    other = "sellers" if colour == "green" else "buyers"
    if body_pct >= 70:
        return (f"{'Big' if big else 'Solid'} {colour} body with small wicks: {side.lower()} were in "
                "control for most of the session.")
    if lower_pct >= 50:
        return ("Long lower wick: price was pushed down during the session but buyers bought the dip "
                "and lifted it back.")
    if upper_pct >= 50:
        return ("Long upper wick: price was pushed up during the session but sellers sold the rally "
                "and knocked it back.")
    return (f"{side} won the session, but {other} took back part of the move "
            f"(closed {close_pos:.0f}% of the way up its range).")


def candle_view(d: pd.DataFrame, fmt=lambda x: f"{x:,.2f}") -> CandleView:
    r = d.iloc[-1]
    rng = r.high - r.low
    body = abs(r.close - r.open)
    colour = "green" if r.close > r.open else "red" if r.close < r.open else "flat"
    if rng > 0:
        bp, up, lp = body / rng * 100, (r.high - max(r.open, r.close)) / rng * 100, \
            (min(r.open, r.close) - r.low) / rng * 100
        pos = (r.close - r.low) / rng * 100
    else:
        bp = up = lp = 0.0
        pos = 50.0
    avg_body = (d["close"] - d["open"]).abs().iloc[-21:-1].mean() if len(d) > 5 else body
    v = CandleView(str(r.date.date()), colour, bp, up, lp, pos,
                   _plain(colour, bp, up, lp, pos, bool(body > 1.5 * avg_body)))

    stats = pattern_stats(d).set_index("pattern")
    found = [k for k in ORDER if bool(r[f"cdl_{k}"])]
    lo = d["low"].iloc[-PATTERNS[found[0]][2]:].min() if found else r.low
    for k in found:
        name, bias, n, meaning = PATTERNS[k]
        hi, p_lo = d["high"].iloc[-n:].max(), d["low"].iloc[-n:].min()
        if bias > 0:
            watch = (f"Confirmed if the next candle closes above {fmt(hi)}. "
                     f"It has failed if a candle closes below {fmt(p_lo)}.")
        elif bias < 0:
            watch = (f"Confirmed if the next candle closes below {fmt(p_lo)}. "
                     f"It has failed if a candle closes above {fmt(hi)}.")
        else:
            watch = (f"A close above {fmt(r.high if k == 'doji' else d['high'].iloc[-2])} points up; "
                     f"a close below {fmt(r.low if k == 'doji' else d['low'].iloc[-2])} points down.")
        s = stats.loc[name] if name in stats.index else None
        v.patterns.append(dict(key=k, name=name, bias=bias, meaning=meaning, watch=watch,
                               seen=int(s.seen) if s is not None else 0,
                               next_up_pct=None if s is None or _nan(s.next_up_pct) else float(s.next_up_pct),
                               next_avg=None if s is None or _nan(s.next_avg) else float(s.next_avg),
                               five_avg=None if s is None or _nan(s.five_avg) else float(s.five_avg)))

    # Does the candle agree with the trend, the location and the volume?
    bias = int(r.cdl_bias)
    uptrend = None if _nan(r.trend_ref) else bool(r.close > r.trend_ref)
    rv = None if _nan(r.rel_vol) else float(r.rel_vol)
    if bias > 0 and uptrend is True:
        v.context.append("With the trend: a bullish candle inside a long-term uptrend is the "
                         "higher-odds kind (a pullback ending).")
    elif bias > 0 and uptrend is False:
        v.context.append("Against the trend: a bullish candle inside a long-term downtrend is often "
                         "only a short bounce. Treat it with caution.")
    elif bias < 0 and uptrend is True:
        v.context.append("Inside a long-term uptrend, a bearish candle usually means a pullback, not "
                         "the end of the trend. Holders: tighten stops rather than panic.")
    elif bias < 0 and uptrend is False:
        v.context.append("With the trend: a bearish candle inside a long-term downtrend suggests "
                         "the fall is continuing.")
    if bias != 0 and rv is not None:
        v.context.append(f"Volume was {rv:.1f}× average: "
                         + ("heavy volume makes the pattern more believable." if rv >= 1.5 else
                            "ordinary volume, so the pattern has less weight." if rv >= 0.8 else
                            "thin volume, so don't lean on this pattern."))
    if bias > 0 and not _nan(r.sup20) and r.low <= r.sup20 * 1.02:
        v.context.append("It formed right at 20-bar support, which is where bullish reversals matter most.")
    if bias < 0 and not _nan(r.res20) and r.high >= r.res20 * 0.98:
        v.context.append("It formed right at 20-bar resistance, which is where bearish reversals matter most.")
    if bias > 0 and not _nan(r.rsi) and r.rsi > 70:
        v.context.append(f"RSI is already {r.rsi:.0f}, so much of the move may be done.")

    # What to do on the next candle
    if not found:
        v.next_candle.append("No named pattern on this candle, so the candle alone gives no entry. "
                             "Follow the signal score and the entry plan instead.")
        v.next_candle.append(f"For the next candle: a close above {fmt(r.high)} shows buyers continuing; "
                             f"a close below {fmt(r.low)} shows sellers taking over.")
    else:
        v.next_candle.append(
            "Don't buy on the pattern candle itself. Let the NEXT candle confirm it, then enter; "
            "that one candle of patience filters out many false signals." if bias > 0 else
            "Don't react to the pattern candle alone. Let the NEXT candle confirm or cancel it first.")
        if bias > 0:
            v.next_candle.append(f"If you enter after confirmation, the pattern's low ({fmt(lo)}) is the "
                                 "natural place for the stop: below it, the pattern is wrong.")
        elif bias < 0:
            v.next_candle.append("Long-only: a bearish pattern is a reason to hold off buying, book "
                                 "some profit, or tighten your stop. It is never a reason to short.")
    return v


def trend_ladder(d: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(timeframe, 'up' / 'down' / 'flat', explanation) from short term to long term."""
    r = d.iloc[-1]
    out: list[tuple[str, str, str]] = []

    def side(label, ref, what):
        if _nan(ref):
            return
        out.append((label, "up" if r.close > ref else "down",
                    f"Price is {'above' if r.close > ref else 'below'} the {what}."))

    if len(d) >= 6:
        ch = (r.close / d["close"].iloc[-6] - 1) * 100
        greens = int((d["close"].tail(5) > d["open"].tail(5)).sum())
        out.append(("Last 5 candles", "up" if ch > 1 else "down" if ch < -1 else "flat",
                    f"{ch:+.1f}% with {greens} green and {5 - greens} red."))
    side("Short term", r.ema20, "20-bar EMA")
    side("Medium term", r.sma50, "50-bar average")
    side("Long term", r.sma200, "200-bar average")
    if not _nan(r.wk_trend):
        out.append(("Weekly", {1: "up", -1: "down"}.get(int(r.wk_trend), "flat"),
                    "From the last completed week against its 10-week EMA."))
    if len(d) >= 40:
        h1, h0 = d["high"].iloc[-20:].max(), d["high"].iloc[-40:-20].max()
        l1, l0 = d["low"].iloc[-20:].min(), d["low"].iloc[-40:-20].min()
        if h1 > h0 and l1 > l0:
            out.append(("Structure", "up", "Higher highs and higher lows over the last 40 bars."))
        elif h1 < h0 and l1 < l0:
            out.append(("Structure", "down", "Lower highs and lower lows over the last 40 bars."))
        else:
            out.append(("Structure", "flat", "Mixed highs and lows: a sideways range."))
    if not _nan(r.adx):
        out.append(("Trend strength", "flat" if r.adx < 20 else ("up" if r.pdi > r.mdi else "down"),
                    f"ADX {r.adx:.0f}: " + ("weak, choppy market." if r.adx < 20 else
                                            "a real trend." if r.adx < 40 else "a very strong trend.")))
    return out
