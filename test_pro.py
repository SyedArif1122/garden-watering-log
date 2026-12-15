"""Offline tests for v4: Pro analysis engine, the faster data cache, lazy tabs keeping widget values.

Run:  python tests/test_pro.py      (no network, made-up prices)
"""
import os
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

import numpy as np
import pandas as pd

import data
import engine
import pro
from test_engine import fake


def ok(what):
    print("ok:", what)


# ---------------------------------------------------------------- indicators agree with the engine
df = fake(n=600, seed=11)
p, e = pro.compute(df), engine.analyse(df, engine.PSX)
for a, b in [("rsi14", "rsi"), ("atr", "atr"), ("adx", "adx"), ("macd", "macd"), ("bb_up", "bb_up"), ("cmf", "cmf")]:
    assert np.nanmax(np.abs(p[a].to_numpy()[-300:] - e[b].to_numpy()[-300:])) < 1e-9, a
assert (np.sign(p.st_dir.to_numpy()[-300:]) == np.sign(e.st_dir.to_numpy()[-300:])).all()
up = p.psar_up.to_numpy()
assert (p.psar.to_numpy()[up] <= p.high.to_numpy()[up]).all()
ok("pro indicators match the engine (RSI, ATR, ADX, MACD, Bollinger, CMF, supertrend); SAR below price in uptrends")

# ---------------------------------------------------------------- pivots, fib, volume profile
pv = pro.pivots(110, 90, 100)
assert pv["Classic"]["P"] == 100 and pv["Classic"]["R1"] == 110 and pv["Classic"]["S1"] == 90
assert abs(pv["Fibonacci"]["R1"] - (100 + 0.382 * 20)) < 1e-9
vp = pro.volume_profile(p)
assert vp["val"] <= vp["poc"] <= vp["vah"]
fib = pro.fib_levels(p)
assert fib["low"] <= fib["retrace"]["0.5"] <= fib["high"]
ok("pivot points, Fibonacci levels, volume profile (VAL ≤ POC ≤ VAH)")

# ---------------------------------------------------------------- full report
for seed in (1, 7, 33):
    rep = pro.analyse(fake(n=750, seed=seed), "psx", 0.002)
    assert rep.ok and -1 <= rep.overall.value <= 1
    assert rep.verdict in {"STRONG BUY", "BUY", "HOLD", "WAIT", "AVOID", "SELL"}
    assert {t.name for t in rep.tfs} >= {"Daily", "Weekly"}
    assert len(rep.setups) == 8                                  # v4.5: + trend50
    for s in rep.setups:
        assert s.stop < s.entry < s.t1 <= s.t2 <= s.t3, s.name
        risk = s.entry - s.stop
        atr = float(rep.d.atr.iloc[-1])
        assert 0.99 * atr <= risk <= 3.01 * atr, (s.name, risk / atr)          # stops kept 1-3 ATR
        if s.stats.n < pro.MIN_CASES:
            assert s.stats.tone != "buy", "a setup with few cases must never be called validated"
    if rep.best is not None:
        assert rep.best.status in ("ACTIVE", "RECENT") and rep.best.stats.tone != "sell"
    if rep.stop_pick:
        assert rep.stop_pick["price"] < float(rep.d.close.iloc[-1])
assert pro.analyse(fake(n=30, seed=1)).ok is False
q = pro.quick(fake(n=500, seed=4))
assert "pro_rating" in q and "pro_verdict" in q
ok("pro report: rating, timeframes, 8 setups with stop < entry < T1 ≤ T2 ≤ T3, stops 1-3 ATR, honest labels")

# ---------------------------------------------------------------- replay has no look-ahead
d = pro.compute(fake(n=400, seed=5))
cond = pd.Series(False, index=d.index)
cond.iloc[-1] = True                              # a signal on the very last bar can't be traded yet
assert pro.replay(d, "momentum", cond, 0.002, 10).n == 0
cond[:] = True
s1 = pro.replay(d, "meanrev", cond, 0.002, 6)
s2 = pro.replay(d, "meanrev", cond, 0.0, 6)
assert s1.n > 0 and s1.avg_r < s2.avg_r          # costs reduce the result
ok("replay acts on the next bar only and pays costs")

# ---------------------------------------------------------------- data cache: single flight, error memory, stale
calls = [0]


def slow():
    calls[0] += 1
    time.sleep(0.2)
    return calls[0]


ts = [threading.Thread(target=lambda: data.cached("t_k", 60, slow)) for _ in range(6)]
[t.start() for t in ts]
[t.join() for t in ts]
assert calls[0] == 1
n = [0]


def bad():
    n[0] += 1
    raise ConnectionError("down")


for _ in range(3):
    try:
        data.cached("t_b", 60, bad)
    except ConnectionError:
        pass
assert n[0] == 1, "a failing source must not be retried on every call"
data._CACHE["t_s"] = (time.time() - 100, "old")
assert data.cached("t_s", 10, bad) == "old" and data.is_stale("t_s")
assert data.background("t_bg", 60, lambda: (time.sleep(0.3), 7)[1]) is None
data.wait_for("t_bg", 2)
assert data.background("t_bg", 60, lambda: 8) == 7
ok("data cache: one fetch for parallel callers, failures remembered, stale-if-error, background loading")

# ---------------------------------------------------------------- lazy tabs keep widget values
from streamlit.testing.v1 import AppTest  # noqa: E402

script = '''
import streamlit as st, ui_state
ui_state.keep_widget_state()
a, b = st.tabs(["A", "B"], key="nav", on_change="rerun")
if a.open:
    with a:
        st.number_input("n", key="n", value=1)
        st.selectbox("s", ["x", "y", "z"], key="s")
        st.button("go", key="go")
if b.open:
    with b:
        st.write("tab B")
'''
at = AppTest.from_string(script).run()
at.number_input(key="n").set_value(42).run()
at.selectbox(key="s").set_value("z").run()
at.session_state["nav"] = "B"
at.run()
at.session_state["nav"] = "A"
at.run()
assert at.number_input(key="n").value == 42 and at.selectbox(key="s").value == "z", "tab settings were lost"
at.button(key="go").click().run()
assert not at.exception
ok("lazy tabs: settings survive switching tabs; buttons still work")

print("\nALL PRO TESTS PASSED")
