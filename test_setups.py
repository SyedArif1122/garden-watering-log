"""Offline tests for the Top setups engine (setups.py).

Run:  python tests/test_setups.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import math

import numpy as np
import pandas as pd

import setups as S


def ok(what):
    print("ok:", what)


def row(sym, **kw):
    base = dict(symbol=sym, close=100.0, action="BUY", entry=100.0, zone_lo=98.0, zone_hi=100.5, buy_above=101.0,
                max_chase=103.0, stop=95.0, t1=110.0, t2=118.0, setup="Trend pullback", signal="Buy", score=6.0,
                rel_volume=1.6, traded_value=20_000_000.0, rsi=58.0, weekly_trend="up", dist_to_resistance_pct=12.0,
                market_up=True, pro_best="", pro_verdict="WAIT", pro_rating=0.3, day_tone="wait", atr=2.5,
                sma50=95.0, sma200=90.0, change_pct=1.0, live_price=np.nan)
    base.update(kw)
    return base


# ---------------------------------------------------------------- arithmetic
assert math.isclose(S.breakeven(100, 110, 95), 5 / 15 * 100)
assert S.breakeven(100, 99, 95) == 100.0 and np.isnan(S.breakeven(100, 110, 101))
assert math.isclose(S.rr_after_costs(100, 110, 95), 2.0)
assert S.rr_after_costs(100, 110, 95, 0.002) < 2.0
assert [S.grade_for(x) for x in (85, 72, 61, 55, 10)] == ["A+", "A", "B", "C", "D"]
ok("break-even, R:R after costs, grades")

# ---------------------------------------------------------------- session clock
k = pd.Timestamp("2026-12-10 12:30", tz="Asia/Karachi")            # Thursday, half way
assert math.isclose(S.session_fraction("psx", k), 0.5)
assert S.session_fraction("psx", pd.Timestamp("2026-12-10 08:00", tz="Asia/Karachi")) == 0.0
assert S.session_fraction("psx", pd.Timestamp("2026-12-12 12:00", tz="Asia/Karachi")) == 1.0   # Saturday
assert S.session_fraction("crypto") == 1.0
ok("PSX session fraction for volume pace")

# ---------------------------------------------------------------- live status
f = S.live_status
assert f(np.nan, 98, 100.5, 101, 103, 95, 110) == "NO LIVE PRICE"
assert f(94, 98, 100.5, 101, 103, 95, 110) == "STOP HIT"
assert f(111, 98, 100.5, 101, 103, 95, 110) == "AT TARGET 1"
assert f(104, 98, 100.5, 101, 103, 95, 110) == "EXTENDED"
assert f(101.5, 98, 100.5, 101, 103, 95, 110) == "ENTRY TRIGGERED"
assert f(99, 98, 100.5, 101, 103, 95, 110) == "IN BUY ZONE"
assert f(100.6, 98, 100.5, 101, 103, 95, 110) == "NEAR ENTRY"
assert f(96, 98, 100.5, 101, 103, 95, 110) == "WAITING"
ok("live status ladder")

# ---------------------------------------------------------------- candidates from three planners
radar = pd.DataFrame([
    row("AAA", pro_best="Breakout", pro_verdict="BUY", pro_best_entry=101.0, pro_best_stop=96.0, pro_best_t1=108.5,
        pro_best_t2=114.0, pro_best_win=62.0, pro_best_n=40, pro_best_avg_r=0.4,
        day_tone="buy", day_entry=100.0, day_stop=98.0, day_tp_pct=2.0, day_odds=58.0, day_n=80),
    row("BBB", action="WAIT"),                                        # no BUY anywhere: no candidate
    row("CCC", stop=101.0),                                           # stop above entry: dropped
    row("NNN", setup="No clean setup (levels shown for reference only)"),   # engine says no setup: dropped
    row("DDD", weekly_trend="down", score=3.0, rel_volume=0.7, traded_value=1_000_000.0),
])
c = S.candidates(radar, cost=0.002)
assert set(c.symbol) == {"AAA", "DDD"}, c.symbol.tolist()
assert sorted(c[c.symbol == "AAA"].source) == ["Day", "Pro", "Swing"]
assert (c[c.symbol == "AAA"].agree == 3).all() and (c[c.symbol == "DDD"].agree == 1).all()
day = c[(c.symbol == "AAA") & (c.source == "Day")].iloc[0]
assert math.isclose(day.p_t1, 102.0) and day.p_n == 80 and day.p_win == 58.0
assert (c.p_stop < c.p_entry).all() and (c.p_t1 > c.p_entry).all()
ok("candidates: swing + Pro + day plans, invalid plans dropped, agreement counted")

# ---------------------------------------------------------------- live layer + scoring
radar["live_price"] = [101.4, np.nan, np.nan, np.nan, 96.5]
radar["live_high"], radar["live_low"] = [102.0, np.nan, np.nan, np.nan, 97.0], [99.0, np.nan, np.nan, np.nan, 95.5]
radar["live_volume"] = [150_000.0, np.nan, np.nan, np.nan, 1000.0]
sc = S.build(radar, "psx", 0.002, frac=0.5)
a_sw = sc[(sc.symbol == "AAA") & (sc.source == "Swing")].iloc[0]
assert a_sw.status == "ENTRY TRIGGERED" and np.isfinite(a_sw.open_r)
assert math.isclose(a_sw.range_pos, (101.4 - 99) / 3)
# 20M / 100 = 200k shares a day; half a session → 100k expected; 150k traded = 1.5× pace
assert math.isclose(a_sw.vol_pace, 1.5)
assert np.isnan(a_sw.to_entry_pct)                     # already triggered: no "to entry" figure
d = sc[sc.symbol == "DDD"].iloc[0]
assert d.status == "WAITING" and d.to_entry_pct > 0 and any("Thin trading" in w for w in d.warnings)
assert a_sw.quality > d.quality + 20, (a_sw.quality, d.quality)
assert 0 <= sc.quality.min() and sc.quality.max() <= 100
assert all(0 <= sc[f"q_{k}"].min() and sc[f"q_{k}"].max() <= 1 for k in S.WEIGHTS)
assert sum(S.WEIGHTS.values()) == 100
ok("live layer (status, open R, range position, volume pace) and 0-100 quality")

# Un-replayed plan never gets an edge bonus; a tested plan below break-even is penalised
p0 = S.parts(dict(p_win=np.nan, p_needs=40, p_n=0))
assert p0.edge == 0.4
bad = dict(row("EEE"), p_win=30.0, p_needs=45.0, p_n=50, p_entry=100, p_t1=110, p_stop=95, status="WAITING")
assert any("needs" in t for t, _ in S.penalties(bad, "psx"))
few = S.parts(dict(p_win=80.0, p_needs=40.0, p_n=3)).edge
many = S.parts(dict(p_win=80.0, p_needs=40.0, p_n=200)).edge
assert 0.4 < few < many <= 1.0
ok("edge shrinks with few cases; below-break-even history penalised")

# PSX upper-lock warning
hot = dict(row("HOT"), live_chg=9.2)
assert any("upper lock" in t for t, _ in S.penalties(hot, "psx"))
assert not any("upper lock" in t for t, _ in S.penalties(hot, "crypto"))
ok("near +10% upper lock flagged on PSX only")

# ---------------------------------------------------------------- top list, sector cap, filters
many_rows = [row(f"S{i}", score=4 + i * 0.4, live_price=100.0) for i in range(6)]
sc2 = S.build(pd.DataFrame(many_rows), "psx", 0.002, frac=1.0)
secs = {f"S{i}": ("Cement" if i < 4 else "Banks") for i in range(6)}
t = S.top(sc2, k=10, per_sector=2, sectors=secs)
assert (t.sector == "Cement").sum() == 2 and (t.sector == "Banks").sum() == 2
assert t.symbol.is_unique
t_all = S.top(sc2, k=10, per_sector=0, sectors=secs)
assert len(t_all) == 6
assert list(t_all.quality) == sorted(t_all.quality, reverse=True)
assert S.top(sc, k=5, sources=("Pro",)).source.eq("Pro").all()
r_only = S.top(sc, k=5, ready_only=True)
assert set(r_only.status) <= {"ENTRY TRIGGERED", "IN BUY ZONE", "NEAR ENTRY"} and "DDD" not in set(r_only.symbol)
assert S.top(pd.DataFrame()).empty and S.candidates(pd.DataFrame()).empty
ok("top list: one row per symbol, ranked, sector cap, planner + ready filters, empty-safe")

# ---------------------------------------------------------------- breadth
b = S.breadth(pd.DataFrame([row("X", close=100, sma50=90, sma200=95, live_chg=1.0),
                            row("Y", close=80, sma50=90, sma200=95, live_chg=-1.0, action="WAIT"),
                            row("Z", close=100, sma50=90, sma200=120, live_chg=2.0)]))
assert b["adv"] == 2 and b["dec"] == 1 and b["buys"] == 2
assert math.isclose(b["above50"], 200 / 3) and math.isclose(b["above200"], 100 / 3)
assert b["mood"] in ("Strong", "Healthy", "Weak", "Risk-off")
ok("market breadth: advancers/decliners, above 50/200-day, mood")

print("\nALL TOP-SETUP TESTS PASSED")
