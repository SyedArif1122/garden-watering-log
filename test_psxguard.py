"""v4.14 PSX trap guards, replayed on the REAL ANL case (PSX daily candles 14 Sep - 15 Dec 2026,
tests/data/ANL_1d.csv) and on synthetic data.

Run:  python -m pytest tests/test_psxguard.py   (or python tests/test_psxguard.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

import engine
import pro
import psxguard
import setups

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def anl(end=None):
    d = pd.read_csv(os.path.join(DATA, "ANL_1d.csv"), parse_dates=["date"])
    return d if end is None else d[d.date <= end].reset_index(drop=True)


def calm(n=300, vol=0.012, seed=1, price=150.0, shares=400_000):
    """A normal, liquid PSX share: about 1.2% daily moves, steady volume, no spikes."""
    rng = np.random.default_rng(seed)
    c = price * np.exp(np.cumsum(rng.normal(0.0004, vol, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame(dict(date=pd.bdate_range("2025-01-01", periods=n), open=o, high=h, low=lo, close=c,
                             volume=shares * rng.lognormal(0, 0.25, n)))


def test_limit_is_ten_percent_or_one_rupee():
    assert psxguard.limit_pct(150.0) == 10.0
    assert psxguard.limit_pct(10.0) == 10.0
    assert abs(psxguard.limit_pct(9.05) - 11.0497) < 1e-3          # ANL 9 Dec: Rs 1 on 9.05
    assert psxguard.limit_pct(2.0) == 50.0                          # a Rs 2 share can move 50% a day
    assert psxguard.limit_prices(9.05) == (8.05, 10.05)
    assert psxguard.limit_prices(150.0) == (135.0, 165.0)
    assert psxguard.limit_prices(0.60)[0] == 0.01                   # never below one tick
    assert abs(psxguard.tick_pct(1.5) - 0.6667) < 1e-3


def test_anl_lock_days_and_spikes_found():
    d = anl()
    f = psxguard.frame(d)
    day = d.date.dt.strftime("%Y-%m-%d")
    assert list(day[f.lock_up]) == ["2026-10-19", "2026-12-09"]     # both closed exactly at prev close + Rs 1
    assert list(day[f.spike]) == ["2026-10-19", "2026-11-23", "2026-12-09"]
    r = f[day == "2026-12-09"].iloc[0]
    assert r.fades == 2 and r.spike_prone                           # the 19 Oct and 23 Nov spikes had both faded
    assert r.thin and r.typical_value < 2_500_000                    # a normal day: about Rs 2 million
    assert r.psx_trap
    assert f[day == "2026-11-23"].iloc[0].spike_hangover             # a non-lock spike day is blocked too
    why = " ".join(psxguard.why(r))
    assert "upper lock" in why and "2 spikes" in why and "normal day" in why


def test_anl_no_buy_from_any_planner():
    """The signal that lost: 9 Dec 'Strong buy' (Swing) and 'breakout ACTIVE, entry 10.05' (Pro). Now: no BUY on
    the lock day or after it, and the old signal returns with the switch off."""
    for end in ("2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15"):
        raw = anl(end)
        d = engine.analyse(raw, engine.PSX)
        assert d.score.iloc[-1] < engine.BUY, end
        assert engine.gate_notes(d), end
        assert engine.trade_plan(d, 200_000, 1.0, engine.PSX).grade == "No trade", end
        snap = engine.snapshot(d)
        assert snap["psx_trap"] and snap["psx_trap_block"] and snap["psx_trap_why"], end
        rep = pro.analyse(raw, "psx", 0.002)
        assert not [s for s in rep.setups if s.status != "OFF" and s.key not in pro.DIP_KEYS], end
    raw = anl("2026-12-09")
    old_e, old_p = engine.PSX_TRAPS, pro.PSX_TRAPS
    try:
        engine.PSX_TRAPS, pro.PSX_TRAPS = "off", False
        d = engine.analyse(raw, engine.PSX)
        assert d.score.iloc[-1] >= engine.BUY_STRONG                 # v4.13: "Strong buy" on the lock candle
        bo = [s for s in pro.analyse(raw, "psx", 0.002).setups if s.key == "breakout"][0]
        assert bo.status == "ACTIVE" and abs(bo.entry - 10.05) < 1e-9 and abs(bo.stop - 9.45) < 0.011
        engine.PSX_TRAPS = "warn"
        d = engine.analyse(raw, engine.PSX)
        assert d.score.iloc[-1] >= engine.BUY and any(n.startswith("warning:") for n in engine.gate_notes(d))
    finally:
        engine.PSX_TRAPS, pro.PSX_TRAPS = old_e, old_p


def test_anl_trade_would_have_lost():
    """What the old plan did with real candles: buy 10 Dec open 10.25, stop 9.45 hit on 11 Dec (low 9.42)."""
    d = anl()
    nxt = d[d.date > "2026-12-09"]
    assert nxt.open.iloc[0] == 10.25 and nxt.close.iloc[0] == 9.74
    assert (nxt.low <= 9.45).idxmax() == nxt.index[1]


def test_failed_breakout_flag_and_release():
    d = anl()
    failed, lvl = psxguard.failed_breakout(d)
    day = list(d.date.dt.strftime("%Y-%m-%d"))
    i9, i10 = day.index("2026-12-09"), day.index("2026-12-10")
    assert not failed[i9]                                            # on the breakout day itself nothing failed yet
    assert failed[i10] and abs(lvl[i10] - 9.88) < 1e-9              # closed 9.74, back under 9.88
    x = d.copy()
    x.loc[len(x)] = [x.date.iloc[-1] + pd.Timedelta(days=1), 9.6, 10.2, 9.5, 10.1, 900_000]
    assert not psxguard.failed_breakout(x)[0][-1]                    # a close back above the level clears it


def test_no_look_ahead():
    """Every flag on candle t is the same whether or not later candles exist."""
    d = anl()
    full = psxguard.frame(d)
    cols = ["lock_up", "spike", "spike_hangover", "fades", "spike_prone", "bo_failed", "thin", "psx_trap"]
    for cut in (27, 40, 49, 52, 60, 61, 63):
        part = psxguard.frame(d.iloc[:cut].reset_index(drop=True))
        assert (part[cols].iloc[-1].to_numpy() == full[cols].iloc[cut - 1].to_numpy()).all(), cut


def test_spike_high_reclaimed_ends_the_hangover():
    d = calm(120, seed=3)
    i = 80
    prev = d.close.iloc[i - 1]
    d.loc[i, ["open", "high", "low", "close", "volume"]] = [prev, prev * 1.09, prev * 0.995, prev * 1.085,
                                                            d.volume.iloc[i] * 9]
    for k, mult in ((1, 1.07), (2, 1.075), (3, 1.10), (4, 1.11)):          # day 3 closes above the spike's high
        p = prev * mult
        d.loc[i + k, ["open", "high", "low", "close"]] = [p, p * 1.003, p * 0.99, p]
    f = psxguard.frame(d)
    assert f.spike.iloc[i] and not f.lock_up.iloc[i]
    assert f.spike_hangover.iloc[i] and f.psx_trap.iloc[i]          # the spike candle itself is never a buy
    assert f.spike_hangover.iloc[i + 1] and f.spike_hangover.iloc[i + 2]
    assert not f.spike_hangover.iloc[i + 3] and not f.spike_hangover.iloc[i + 4]
    assert f.fades.iloc[i + 4] == 0                                 # it held: not a faded spike


def test_calm_liquid_share_is_not_blocked():
    """A normal KMI-30-type share: the new guards block (almost) nothing, and JVDC (the older real PSX case) is clean."""
    blocked = total = 0
    for seed in range(6):
        f = psxguard.frame(calm(300, seed=seed))
        blocked += int((f.lock_up | f.spike_hangover | f.spike_prone | f.thin).iloc[30:].sum())
        total += len(f) - 30
    assert blocked / total < 0.01
    j = pd.read_csv(os.path.join(DATA, "JVDC_1d.csv"), parse_dates=["date"])
    f = psxguard.frame(j)
    assert not f.psx_trap.any()


def test_thin_uses_the_median_not_the_pump_day():
    d = anl("2026-12-09")
    e = engine.analyse(d, engine.PSX)
    assert e.traded_value.iloc[-1] > 5_000_000                       # the 20-day AVERAGE, lifted by the pump itself
    assert psxguard.typical_value(d).iloc[-1] < 2_500_000            # a normal day
    assert psxguard.max_order_value(2_000_000) == 40_000


def test_top_setups_drop_a_trapped_row_and_fix_the_lock_warning():
    base = dict(symbol="ANL", action="BUY", setup="Breakout entry", entry=10.05, stop=9.45, t1=10.65, t2=11.25,
                zone_lo=9.88, zone_hi=10.05, buy_above=10.06, max_chase=10.45, close=10.05, atr=0.4,
                pro_best="20-day breakout", pro_best_status="ACTIVE", pro_best_entry=10.05, pro_best_stop=9.45,
                pro_best_t1=10.95, pro_best_t2=11.55)
    trapped = pd.DataFrame([dict(base, psx_trap=True, psx_trap_block=True, psx_trap_why="closed at the upper lock")])
    assert setups.candidates(trapped, 0.002, "psx").empty
    free = pd.DataFrame([dict(base, psx_trap=False, psx_trap_block=False)])
    assert set(setups.candidates(free, 0.002, "psx").source) == {"Swing", "Pro"}
    # +10.6% on a Rs 9 share is right under its Rs 1 lock (+11.05%); +8.6% is not (the old code said the opposite)
    pen = lambda chg, close: [t for t, _ in setups.penalties(dict(change_pct=chg, close=close), "psx")]  # noqa: E731
    assert any("upper lock" in t and "11.0%" in t for t in pen(10.6, 9.05 * 1.106))
    assert not any("upper lock" in t for t in pen(8.6, 9.05 * 1.086))
    assert any("upper lock" in t for t in pen(8.6, 150 * 1.086))          # above Rs 10 the limit is 10%, as before


def test_crypto_is_untouched():
    from test_guards import calm as coin
    d = engine.analyse(coin(300), engine.CRYPTO)
    assert not d.g_psx_trap.any() and not d.psx_trap.any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
