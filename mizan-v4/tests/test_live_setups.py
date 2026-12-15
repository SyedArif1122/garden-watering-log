"""Offline checks for the Top setups live-price fix (v4.1.1).

    python tests/test_live_setups.py

Simulates the failures that left "Top setups now LIVE" without current prices:
  1. the PSX trading board (bulk feed) fails  -> setup symbols fall back to intraday ticks
  2. the board keeps serving a FROZEN copy     -> flagged stale, refreshed one by one
  3. a symbol missing from the board            -> fetched one by one
  4. crypto: Binance ticker list blocked        -> per-coin chain (Binance 1m / Coinbase)
"""
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402


def ok(msg):
    print("ok:", msg)


def ticks(prices, t0=None):
    t0 = t0 or time.time() - 600
    return pd.DataFrame(dict(time=[t0 + i * 60 for i in range(len(prices))], price=prices,
                             volume=[1000.0] * len(prices)))


orig = (data._bulk_live, data.psx_intraday, data.live_price)
# v4.12: under pytest, earlier test modules replace data.live_prices etc. and never put them back: reload first
import importlib  # noqa: E402
data = importlib.reload(data)
orig = (data._bulk_live, data.psx_intraday, data.live_price)
data.clear_cache()
try:
    # 1) bulk board fails: the fallback symbols still get today's prices from intraday ticks
    def boom(*a, **k):
        raise ConnectionError("board blocked")
    data._bulk_live = boom
    data.psx_intraday = lambda s: ticks([100, 102, 99, 101.5])
    data.live_price = lambda *a, **k: (_ for _ in ()).throw(ValueError("no"))
    out = data.live_prices("psx", ["AAA", "BBB", "CCC"], fallback=["AAA", "BBB"])
    assert set(out) == {"AAA", "BBB"}, out
    assert out["AAA"]["price"] == 101.5 and out["AAA"]["high"] == 102 and out["AAA"]["low"] == 99
    assert out["AAA"]["source"] == "PSX intraday" and out["AAA"]["stale"] is False
    try:
        data.live_prices("psx", ["AAA"])            # no fallback asked: the error still surfaces
        raise AssertionError("expected the bulk error")
    except ConnectionError:
        pass
    ok("board down: setup symbols priced from intraday ticks; nothing invented for the rest")

    # 2) frozen board: old prices are flagged stale and replaced when a fresh source answers
    old = time.time() - 600
    data._bulk_live = lambda mk, syms: {s: dict(price=50.0, high=50.0, low=50.0, open=np.nan, chg_pct=0.0,
                                                time=old, source="PSX trading board") for s in syms}
    out = data.live_prices("psx", ["AAA", "BBB"], fallback=["AAA"])
    assert out["AAA"]["price"] == 101.5 and not out["AAA"]["stale"]
    assert out["BBB"]["price"] == 50.0 and out["BBB"]["stale"] is True
    ok("frozen board: flagged STALE, setup symbols refreshed one by one")

    # 3) fresh board but a symbol missing from it
    now = time.time()
    data._bulk_live = lambda mk, syms: {s: dict(price=70.0, time=now, source="PSX trading board")
                                        for s in syms if s != "BBB"}
    data.psx_intraday = lambda s: pd.DataFrame(columns=["time", "price", "volume"])
    data.live_price = lambda mk, s, since=None: dict(price=33.0, high=33.0, low=33.0, time=now,
                                                     source="PSX screener (may lag)")
    out = data.live_prices("psx", ["AAA", "BBB"], fallback=["AAA", "BBB"])
    assert out["AAA"]["price"] == 70.0 and out["BBB"]["price"] == 33.0
    ok("symbol missing from the board: fetched alone (no ticks -> screener)")

    # 4) crypto: ticker list blocked, per-coin chain answers
    data._bulk_live = boom
    data.live_price = lambda mk, s, since=None: dict(price=2.5, high=2.6, low=2.4, time=now, source="Coinbase ticker")
    out = data.live_prices("crypto", ["SOL", "ADA"], fallback=["SOL"])
    assert list(out) == ["SOL"] and out["SOL"]["source"] == "Coinbase ticker"
    ok("crypto: Binance list blocked -> per-coin fallback")

    # 5) a slow source never holds the page longer than `wait`
    data.live_price = lambda mk, s, since=None: (time.sleep(3), dict(price=1.0, time=now, source="x"))[1]
    t = time.time()
    out = data.live_prices("crypto", ["SLOW"], fallback=["SLOW"], wait=0.5)
    assert time.time() - t < 1.5 and "SLOW" not in out
    ok("slow source: the page waits at most `wait` seconds")
finally:
    data._bulk_live, data.psx_intraday, data.live_price = orig

# 6) dashboard helpers: freshness badge and row filling
import dashboard as D  # noqa: E402

rows = pd.DataFrame(dict(symbol=["AAA", "BBB"], close=[100.0, 50.0], live_price=[np.nan, np.nan]))
txt, tone = D.live_freshness(rows)
assert tone == "unavailable" and txt.startswith("NO LIVE PRICES")
lv = {"AAA": dict(price=101.0, high=102.0, low=99.0, volume=5e5, chg_pct=np.nan, time=time.time(),
                  source="PSX intraday", stale=False)}
d = D._apply_live(rows.copy(), lv)
assert d.live_price.iloc[0] == 101.0 and np.isnan(d.live_price.iloc[1])
assert abs(d.live_chg.iloc[0] - 1.0) < 1e-9          # change worked out from the last close
txt, tone = D.live_freshness(d)
assert tone == "live" and "1/2 priced" in txt and "PSX intraday" in txt
d2 = D._apply_live(rows.copy(), {k: {**v, "stale": True, "time": time.time() - 900} for k, v in lv.items()})
assert D.live_freshness(d2)[1] == "delayed"
ok("dashboard: honest LIVE / STALE / NO LIVE PRICES badge and row filling")

print("\nALL LIVE TOP-SETUP TESTS PASSED")
