"""Synthetic prices that trace known chart patterns, for testing the detector."""
import numpy as np
import pandas as pd


def from_path(points, noise=0.15, seed=0, pre=60, start="2024-01-01"):
    """points: (bar, price) knots. Price follows straight legs between knots, with small candles."""
    rng = np.random.default_rng(seed)
    xs, ys = zip(*points)
    n = xs[-1] + 1
    path = np.interp(np.arange(n), xs, ys)
    lead = path[0] + np.cumsum(rng.normal(0, 0.3, pre))[::-1] * 0 + np.linspace(-3, 0, pre) * 0
    close = np.r_[np.full(pre, path[0]) + rng.normal(0, 0.3, pre), path + rng.normal(0, noise, n)]
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.25, len(close)))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.25, len(close)))
    return pd.DataFrame(dict(date=pd.bdate_range(start, periods=len(close)), open=open_, high=high,
                             low=low, close=close, volume=rng.lognormal(13, 0.3, len(close))))


def zigzag(upper, lower, n_swings, length, first="L"):
    """Alternate touches of two straight lines (each given as (y_start, y_end))."""
    pts = []
    for k in range(n_swings + 1):
        x = int(round(k * length / n_swings))
        f = x / length
        hi = upper[0] + (upper[1] - upper[0]) * f
        lo = lower[0] + (lower[1] - lower[0]) * f
        pts.append((x, lo if (k % 2 == 0) == (first == "L") else hi))
    return pts


SHAPES = {
    # rising wedge, then the break down (image 1)
    "Rising wedge": zigzag((110, 130), (96, 127), 8, 96) + [(104, 118), (112, 112)],
    # falling wedge, then the break up (image 2)
    "Falling wedge": zigzag((130, 106), (110, 103), 8, 96, first="H") + [(104, 114), (112, 120)],
    "Ascending triangle": zigzag((120, 120), (100, 117), 8, 96) + [(103, 125)],
    "Descending triangle": zigzag((120, 102), (100, 100), 8, 96, first="H") + [(103, 95)],
    "Double bottom": [(0, 120), (25, 100), (45, 112), (70, 100.3), (88, 116)],
    "Double top": [(0, 100), (25, 120), (45, 108), (70, 119.7), (88, 104)],
    "Head and shoulders": [(0, 100), (15, 115), (30, 106), (48, 124), (66, 106.5), (82, 115.5), (98, 100)],
}


# The same shapes cut off BEFORE the breakout: they must be recognised while still forming.
FORMING = {
    "Falling wedge": zigzag((130, 106), (110, 103), 8, 96, first="H") + [(99, 104.6)],
    "Rising wedge": zigzag((110, 130), (96, 127), 8, 96) + [(100, 128.5)],
    "Ascending triangle": zigzag((120, 120), (100, 117), 8, 96) + [(99, 118.6)],
    "Double bottom": [(0, 120), (25, 100), (45, 112), (70, 100.3), (75, 102.5)],
    "Double top": [(0, 100), (25, 120), (45, 108), (70, 119.7), (75, 117.6)],
    "Inverse head and shoulders": [(0, 124), (15, 109), (30, 118), (48, 100), (66, 117.5), (82, 108.5), (86, 110.5)],
}
