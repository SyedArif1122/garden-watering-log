"""Offline tests for the pre-move watchlist and sentiment parsing (v4.2). No network.

    python -m pytest tests/test_premove.py -q
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import premove  # noqa: E402
import sentiment  # noqa: E402


def candles(close, vol=None, spread=0.004):
    close = np.asarray(close, dtype=float)
    vol = np.full(len(close), 1000.0) if vol is None else np.asarray(vol, dtype=float)
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) * (1 + spread)
    lo = np.minimum(op, close) * (1 - spread)
    return pd.DataFrame(dict(date=pd.date_range("2026-11-01", periods=len(close), freq="h"),
                             open=op, high=hi, low=lo, close=close, volume=vol))


def coiling(n=400, seed=1, wake=True, last=None):
    """Up-drift, then a 60 h tight base with quiet buying (up candles on more volume), volume waking up."""
    rng = np.random.default_rng(seed)
    a = 1.0 * np.cumprod(1 + rng.normal(0.0008, 0.012, n - 60))
    base_c = a[-1] * (1 + np.cumsum(rng.normal(0.00015, 0.0018, 60)))
    c = np.r_[a, base_c]
    v = np.r_[rng.uniform(800, 1200, n - 60), rng.uniform(500, 700, 60)]
    up = np.r_[False, np.diff(c) > 0]
    v[-60:] = np.where(up[-60:], v[-60:] * 1.8, v[-60:] * 0.6)        # buying on up candles
    if wake:
        v[-3:] = 2500
    if last is not None:
        c[-len(last):] = c[-len(last) - 1] * np.asarray(last)
    return candles(c, v, spread=0.0015)


def test_coiling_coin_is_listed_early():
    r = premove.evaluate(coiling(), "COIL", chg24=1.0)
    assert r["status"] in ("READY", "LOADING"), r
    assert r["score"] >= 55, r
    assert r["breakout"] > r["price"] > r["invalid"], r
    assert any("vol" in w for w in r["why"]), r["why"]


def test_breakout_is_flagged_on_the_cross():
    d = coiling()
    hi = float(d.high.iloc[-51:-3].max())
    d.loc[d.index[-1], ["close", "high"]] = [hi * 1.012, hi * 1.015]
    r = premove.evaluate(d, "BRK", chg24=3.0)
    assert r["status"] == "BREAKING OUT", r


def test_already_pumped_coin_is_rejected():
    d = coiling(last=[1.10, 1.35, 1.80])               # +80% in the last 3 hours
    r = premove.evaluate(d, "PUMP", chg24=85.0)
    assert r["status"] == "MISSED", r
    r2 = premove.evaluate(coiling(), "PUMP2", chg24=12.0)     # 24 h move over the limit
    assert r2["status"] == "MISSED", r2


def test_downtrend_is_rejected():
    c = 10 * np.cumprod(np.full(400, 0.997))
    r = premove.evaluate(candles(c), "DOWN", chg24=-5.0)
    assert r["status"] == "DOWNTREND", r


def test_loose_noisy_coin_scores_low():
    rng = np.random.default_rng(7)
    c = 5 * np.cumprod(1 + rng.normal(0.0005, 0.03, 400))
    r = premove.evaluate(candles(c, rng.uniform(500, 1500, 400), spread=0.02), "NOISE", chg24=2.0)
    assert r["status"] not in ("READY", "BREAKING OUT"), r
    assert r["score"] < premove.evaluate(coiling(), "COIL", chg24=1.0)["score"]


def test_short_history_is_quiet():
    r = premove.evaluate(coiling().tail(60), "NEW", chg24=0.0)
    assert r["status"] == "QUIET" and r["warn"], r


def test_sentiment_boost_and_delist_warning():
    base = premove.evaluate(coiling(seed=3, wake=False), "AT", chg24=0.5)
    s = sentiment.combine([sentiment.Item("AT", "pos", 15, "HODLer Airdrop"),
                           sentiment.Item("AT", "trend", 10, "Trending #2 on CoinGecko")])
    boosted = premove.evaluate(coiling(seed=3, wake=False), "AT", chg24=0.5, sentiment=s)
    assert boosted["score"] == min(100, base["score"] + 20), (base["score"], boosted["score"])
    assert "HODLer Airdrop" in boosted["why"]
    bad = sentiment.combine([sentiment.Item("AT", "warn", -100, "Delisting / monitoring notice")])
    assert premove.evaluate(coiling(), "AT", chg24=0.5, sentiment=bad)["status"] == "FAILED"


def test_parse_binance_announcements():
    now = time.time()
    js = {"data": {"catalogs": [{"catalogId": 48, "articles": [
        {"title": "Binance Will List APRO (AT) with Seed Tag Applied", "releaseDate": (now - 3600) * 1000},
        {"title": "Introducing XYZ (XYZ) on Binance HODLer Airdrops!", "releaseDate": (now - 7200) * 1000},
        {"title": "Binance Futures Will Launch USDⓈ-M FOO Perpetual Contract (FOO)", "releaseDate": now * 1000},
        {"title": "Binance Will Delist BAR (BAR), BAZ (BAZ) on 2026-12-20", "releaseDate": now * 1000},
        {"title": "Binance Will List OLD (OLD)", "releaseDate": (now - 10 * 86400) * 1000},        # too old
        {"title": "Binance Completed the Maintenance (USDT)", "releaseDate": now * 1000},
    ]}]}}
    items = sentiment.parse_announcements(js, now)
    got = {(i.symbol, i.kind) for i in items}
    assert ("AT", "pos") in got and ("XYZ", "pos") in got and ("FOO", "pos") in got
    assert ("BAR", "warn") in got and ("BAZ", "warn") in got
    assert not any(i.symbol in ("OLD", "USDT") for i in items)
    comb = sentiment.combine(items)
    assert comb["BAR"]["warn"] and comb["BAR"]["points"] == 0
    assert comb["XYZ"]["points"] == 15


def test_parse_trending_and_cap():
    js = {"coins": [{"item": {"symbol": s, "name": s}} for s in ["aaa", "bbb", "ccc", "d", "e", "f", "g", "h"]]}
    items = sentiment.parse_trending(js)
    assert items[0].symbol == "AAA" and items[0].points == sentiment.TRENDING_TOP7_POINTS
    assert items[7].points == sentiment.TRENDING_POINTS
    many = [sentiment.Item("Q", "pos", 15, f"r{i}") for i in range(4)]
    assert sentiment.combine(many)["Q"]["points"] == sentiment.MAX_POINTS


def test_prefilter_and_scan_end_to_end():
    tk = pd.DataFrame({"openPrice": [1, 1, 1, 1], "lastPrice": [1.01, 1.5, 1.0, 1.02],
                       "quoteVolume": [5e6, 9e6, 1e5, 3e6]}, index=["COIL", "PUMP", "THIN", "DOWN"])
    cand = premove.candidates_from_tickers(tk, allowed=["COIL", "PUMP", "THIN", "DOWN"])
    assert list(cand.index) == ["COIL", "DOWN"]                 # pumped and thin coins never fetched
    bars = {"COIL": coiling(), "DOWN": candles(10 * np.cumprod(np.full(400, 0.997)))}
    df = premove.scan(lambda s: bars[s], list(cand.index), cand.chg24.to_dict(), workers=2)
    assert df.iloc[0].symbol == "COIL"
    lst = premove.shown(df)
    assert list(lst.symbol) == ["COIL"]
    hot = df.assign(status=["READY", "DOWNTREND"])
    lines = premove.alert_text(hot)
    assert lines[0].startswith("COIL/USDT READY") and "NOT a backtested" in lines[-1]


def test_watcher_alerts_once():
    tk = pd.DataFrame({"openPrice": [1.0], "lastPrice": [1.01], "quoteVolume": [5e6]}, index=["COIL"])
    d = coiling()
    hi = float(d.high.iloc[-51:-3].max())
    d.loc[d.index[-1], ["close", "high"]] = [hi * 1.012, hi * 1.015]
    got = []
    w = premove.Watcher(lambda: tk, lambda: ["COIL"], lambda s: d, None, on_new=lambda df: got.append(list(df.symbol)))
    w.run_once()
    w.run_once()
    assert w.err == "" and got == [["COIL"]], (w.err, got)
    assert w.rows.iloc[0].status == "BREAKING OUT"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok:", k)
    print("ALL PRE-MOVE TESTS PASSED")
