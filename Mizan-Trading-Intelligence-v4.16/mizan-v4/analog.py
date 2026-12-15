"""Analog day-trade engine: "what happened next day on the most similar past days?"

Each stock-day gets a fingerprint of 12 features (1-, 5- and 20-day return, close location, range
vs ATR, volume surge, distance from the 20-day high and the 50/200-day averages, RSI-2, ATR %, gap). For today's fingerprint, the K most similar
past days are found across EVERY scanned stock (a pooled k-nearest-neighbour search), and their
next-session results are counted for each small target: bought at the next open, target or stop
first (both touched = stop), else sold at the close, after costs. Days where the next session
opened locked at the upper limit are left out (no fill was possible).

`Pool.model_check` replays the method out of sample: the last HOLDOUT sessions are predicted using
only older days, and the realised result of the top-ranked fifth is compared with all days. That
"lift" says whether the engine is adding anything right now.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ("ret1", "ret5", "ret20", "close_pos", "rng_atr", "rel_vol", "from_high20", "dist50", "dist200",
            "rsi2", "atr_pct", "gap")
K = 150
MAX_DAYS = 750            # history per stock used as analogs
MAX_POOL = 200_000        # pooled analogs kept (random sample above this)
HOLDOUT = 60              # sessions held out in the model check
MAX_EVAL = 2_500          # held-out days evaluated (random sample above this)
TOP_SHARE = 0.2
MIN_LIFT = 1.10           # top picks must beat all days by 10% to call the engine useful
LIMIT_PCT = 10.0


def features(d: pd.DataFrame) -> pd.DataFrame:
    c, o, h, l = d.close.astype(float), d.open.astype(float), d.high.astype(float), d.low.astype(float)
    pc = c.shift(1)
    atr = d["atr"].astype(float) if "atr" in d else (h - l).rolling(14).mean()
    rng = (h - l)
    f = pd.DataFrame(index=d.index)
    f["ret1"] = c / pc - 1
    f["ret5"] = c / c.shift(5) - 1
    f["ret20"] = c / c.shift(20) - 1
    f["close_pos"] = ((c - l) / rng.where(rng > 0)).fillna(0.5)
    f["rng_atr"] = rng / atr.where(atr > 0)
    f["rel_vol"] = np.log((d["rel_vol"].astype(float) if "rel_vol" in d else
                           d.volume / d.volume.rolling(20).mean()).clip(lower=0.05))
    f["from_high20"] = c / h.rolling(20).max() - 1
    f["dist50"] = c / (d["sma50"].astype(float) if "sma50" in d else c.rolling(50).mean()) - 1
    f["dist200"] = c / (d["sma200"].astype(float) if "sma200" in d else c.rolling(200, min_periods=60).mean()) - 1
    f["rsi2"] = (d["rsi2"].astype(float) if "rsi2" in d else pd.Series(50.0, index=d.index)) / 100
    f["atr_pct"] = atr / c
    f["gap"] = o / pc - 1
    return f[list(FEATURES)]


def outcomes(d: pd.DataFrame, targets, sl_atr: float, cost_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ret %, target hit, stop hit) of buying at the NEXT open, one column per target."""
    c0 = d.close.astype(float).to_numpy()
    o1, h1, l1, c1 = (d[x].astype(float).shift(-1).to_numpy() for x in ("open", "high", "low", "close"))
    atr0 = (d["atr"].astype(float) if "atr" in d else (d.high - d.low).rolling(14).mean()).to_numpy()
    cost = np.array([cost_fn(x) for x in c0])
    locked = o1 >= c0 * (1 + LIMIT_PCT / 100) - 0.011
    bad = ~np.isfinite(o1) | ~np.isfinite(atr0) | (o1 <= 0) | locked
    sl = o1 - sl_atr * atr0
    R = np.full((len(d), len(targets)), np.nan)
    H = np.zeros_like(R, dtype=bool)
    S = np.zeros_like(R, dtype=bool)
    for j, x in enumerate(targets):
        tp = o1 * (1 + x / 100)
        s_hit = l1 <= sl
        t_hit = (h1 >= tp) & ~s_hit
        exitp = np.where(s_hit, sl, np.where(t_hit, tp, c1))
        r = (exitp / o1 * (1 - cost) ** 2 - 1) * 100
        r[bad] = np.nan
        R[:, j], H[:, j], S[:, j] = r, t_hit & ~bad, s_hit & ~bad
    return R, H, S


def samples(d: pd.DataFrame, symbol: str, targets, sl_atr: float, cost_fn) -> dict | None:
    """Fingerprints + next-day results of one stock's past, and today's fingerprint."""
    if d is None or len(d) < 80:
        return None
    F = features(d)
    R, H, S = outcomes(d, targets, sl_atr, cost_fn)
    X = F.to_numpy(float)
    ok = np.isfinite(X).all(1) & np.isfinite(R).all(1)
    ok[-1] = False
    idx = np.flatnonzero(ok)[-MAX_DAYS:]
    today = X[-1]
    if not np.isfinite(today).all():
        return None
    dates = pd.to_datetime(d.date).dt.tz_localize(None).to_numpy("datetime64[D]") if "date" in d else \
        np.arange(len(d)).astype("datetime64[D]")
    return dict(symbol=symbol, X=X[idx], R=R[idx], H=H[idx], S=S[idx], date=dates[idx], today=today)


class Pool:
    def __init__(self, parts: list[dict], targets, seed: int = 7):
        parts = [p for p in parts if p is not None and len(p["X"])]
        self.targets = tuple(targets)
        if not parts:
            self.X = np.zeros((0, len(FEATURES)))
            return
        X = np.vstack([p["X"] for p in parts])
        self.R = np.vstack([p["R"] for p in parts])
        self.H = np.vstack([p["H"] for p in parts])
        self.S = np.vstack([p["S"] for p in parts])
        self.date = np.concatenate([p["date"] for p in parts])
        if len(X) > MAX_POOL:
            keep = np.sort(np.random.default_rng(seed).choice(len(X), MAX_POOL, replace=False))
            X, self.R, self.H, self.S, self.date = X[keep], self.R[keep], self.H[keep], self.S[keep], self.date[keep]
        self.mu = np.median(X, 0)
        q75, q25 = np.percentile(X, [75, 25], 0)
        self.sd = np.where((q75 - q25) > 0, (q75 - q25) / 1.349, 1.0)
        self.Z = self._z(X)
        self.X = X

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mu) / self.sd, -4, 4)

    def __len__(self):
        return len(self.X)

    def _knn(self, Zq: np.ndarray, Zb: np.ndarray, k: int) -> np.ndarray:
        out = np.empty((len(Zq), min(k, len(Zb))), dtype=np.int64)
        bb = (Zb ** 2).sum(1)
        for i in range(0, len(Zq), 64):
            q = Zq[i:i + 64]
            dist = bb[None, :] - 2 * q @ Zb.T
            out[i:i + 64] = np.argpartition(dist, out.shape[1] - 1, axis=1)[:, :out.shape[1]]
        return out

    def predict(self, today: np.ndarray, k: int = K) -> dict:
        """Per target: share of analogs that hit the target first / were stopped, average result, count."""
        if len(self) < k:
            return {}
        nn = self._knn(self._z(today[None, :]), self.Z, k)[0]
        return {x: dict(p=float(self.H[nn, j].mean() * 100), ps=float(self.S[nn, j].mean() * 100),
                        avg=float(self.R[nn, j].mean()), n=int(len(nn))) for j, x in enumerate(self.targets)}

    def predict_many(self, todays: np.ndarray, k: int = K) -> list[dict]:
        if len(self) < k or not len(todays):
            return [{} for _ in range(len(todays))]
        nn = self._knn(self._z(todays), self.Z, k)
        return [{x: dict(p=float(self.H[r, j].mean() * 100), ps=float(self.S[r, j].mean() * 100),
                         avg=float(self.R[r, j].mean()), n=int(len(r))) for j, x in enumerate(self.targets)}
                for r in nn]

    def model_check(self, k: int = K, holdout: int = HOLDOUT, seed: int = 11) -> dict:
        """Out-of-sample: predict the last `holdout` sessions from older days only."""
        if len(self) < 5 * k:
            return {}
        days = np.unique(self.date)
        if len(days) <= holdout + 50:
            return {}
        cut = days[-holdout]
        tr, te = self.date < cut, np.flatnonzero(self.date >= cut)
        if tr.sum() < 5 * k or len(te) < 100:
            return {}
        if len(te) > MAX_EVAL:
            te = np.sort(np.random.default_rng(seed).choice(te, MAX_EVAL, replace=False))
        Ztr = self.Z[tr]
        nn = self._knn(self.Z[te], Ztr, k)
        tri = np.flatnonzero(tr)
        out = {}
        for j, x in enumerate(self.targets):
            pred = self.H[tri[nn], j].mean(1)
            top = pred >= np.quantile(pred, 1 - TOP_SHARE)
            base_hit = float(self.H[te, j].mean() * 100)
            top_hit = float(self.H[te[top], j].mean() * 100)
            out[x] = dict(base_hit=base_hit, top_hit=top_hit, base_avg=float(np.nanmean(self.R[te, j])),
                          top_avg=float(np.nanmean(self.R[te[top], j])),
                          lift=float(top_hit / base_hit) if base_hit > 0 else np.nan,
                          n_eval=int(len(te)), since=str(cut))
        return out
