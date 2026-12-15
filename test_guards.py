"""v4.7 risk guards and signal lifecycle, replayed on the REAL PORTAL/USDT case (Binance daily candles,
14 Apr - 13 Dec 2026, tests/data/PORTAL_1d.csv) and on synthetic data.

Run:  python -m pytest tests/test_guards.py   (or python tests/test_guards.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

import daytrade
import engine
import guards
import lifecycle
import pro
import setups

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def portal():
    d = pd.read_csv(os.path.join(DATA, "PORTAL_1d.csv"), parse_dates=["date"])
    b = pd.read_csv(os.path.join(DATA, "BTC_close_1d.csv"), parse_dates=["date"])
    return d, b


def calm(n=600, vol=0.02, seed=1):
    """A normal, liquid coin: 2% daily moves, no spikes."""
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0005, vol, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame(dict(date=pd.date_range("2023-01-01", periods=n), open=o, high=h, low=lo, close=c,
                             volume=rng.lognormal(17, 0.3, n)))


def test_pump_days_found_on_portal():
    d, _ = portal()
    p = guards.pump_days(d)
    days = set(d.date[p].dt.strftime("%Y-%m-%d"))
    assert {"2026-11-27", "2026-11-28", "2026-12-08"} <= days


def test_calm_coin_is_almost_never_blocked():
    d = calm()
    g = guards.frame(d)
    assert g.pump.sum() == 0
    assert g.pump_block.mean() < 0.02


def test_robust_atr_ignores_one_spike():
    d, _ = portal()
    i = d.index[d.date == "2026-12-08"][0]
    atr = guards._wilder(guards._tr(d), 14)
    ra = guards.robust_atr(d)
    assert atr[i] / d.close[i] > 0.2                  # the normal ATR is ~27% of the price on 8 Dec
    assert ra[i] < 0.6 * atr[i]                        # the robust one is far smaller


def test_no_look_ahead():
    d, _ = portal()
    full = guards.frame(d)
    for cut in (120, 200, 226, 235):
        part = guards.frame(d.iloc[:cut].reset_index(drop=True))
        pd.testing.assert_frame_equal(part, full.iloc[:cut].reset_index(drop=True), check_names=False)


def _block_mode(on: bool):
    engine.GUARD_MODE = setups.GUARD_MODE = "block" if on else "warn"
    pro.PUMP_GUARD = on


def test_portal_8_to_12_dec_no_buy_anywhere():
    """v4.6 said Swing BUY (grade B, stop -65%, T1 +97%) on 8-12 Dec. Block mode (v4.7): no BUY from any planner."""
    _block_mode(True)
    try:
        _no_buy_portal()
    finally:
        _block_mode(False)


def test_warn_mode_keeps_coins_listed_with_a_sane_stop():
    """v4.9.1 default: the coin stays a BUY (no blocking) but the stop is spike-proof (about -20%, not -65%)."""
    d, b = portal()
    raw = d[d.date <= "2026-12-09"].reset_index(drop=True)
    dd = engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-09"])
    assert dd.iloc[-1].score >= engine.BUY and bool(dd.iloc[-1].g_market_block)
    plan = engine.trade_plan(dd, 1000, 1, engine.CRYPTO)
    assert plan.grade != "No trade" and (plan.entry - plan.stop) / plan.entry < 0.25
    assert any("small size" in w for w in plan.grade_why)


def test_btc_risk_off_does_not_hide_normal_coins():
    """The v4.7 market block hid every crypto BUY while BTC was falling (SHELL, JOE, INIT, EDEN ...). Not any more."""
    base = dict(symbol="JOE", close=100.0, action="BUY", entry=100.0, zone_lo=98.0, zone_hi=100.5, buy_above=101.0,
                max_chase=103.0, stop=95.0, t1=110.0, t2=118.0, setup="Trend pullback", score=6.0, market_up=False,
                market_block=True, pro_best="", day_tone="wait", atr=2.5)
    c = setups.build(pd.DataFrame([{**base, "live_price": 99.5}]), "crypto", 0.0015, frac=1.0)
    assert list(c.source) == ["Swing"] and any("half size" in w for w in c.warnings.iloc[0])
    assert len(setups.top(c)) == 1


def test_quick_only_in_its_own_tab():
    d, b = portal()
    raw = d[d.date <= "2026-12-13"].reset_index(drop=True)
    snap = engine.snapshot(engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-13"]))
    row = {**snap, "symbol": "PORTAL", "action": "WAIT", "pro_best": "", "day_tone": "wait", "atr": 0.004,
           "live_price": snap["q_buy"]}
    sc = setups.build(pd.DataFrame([row]), "crypto", 0.0015, frac=1.0)
    assert "Quick" in set(sc.source)
    assert setups.top(sc).empty                                   # "All" list: no Quick plans
    assert list(setups.top(sc, sources=("Quick",)).source) == ["Quick"]


def _no_buy_portal():
    d, b = portal()
    for end in pd.date_range("2026-12-08", "2026-12-12"):
        raw = d[d.date <= end].reset_index(drop=True)
        dd = engine.analyse(raw, engine.CRYPTO, b[b.date <= end])
        r = dd.iloc[-1]
        assert r.score < engine.BUY, end
        assert bool(r.g_pump) and bool(r.g_market_block)
        plan = engine.trade_plan(dd, 1000, 1, engine.CRYPTO)
        assert plan.grade == "No trade"
        assert (plan.entry - plan.stop) / plan.entry < 0.25          # no more -65% stops
        dp = daytrade.day_plan(daytrade.add_short_term(dd), 0.0015)
        assert dp.tone != "buy"
        sets = pro.setups(pro.compute(raw), "crypto", 0.0015)
        assert not [s for s in sets if s.status == "ACTIVE"], end


def test_v46_behaviour_kept_behind_switch():
    """With the guards off, the old BUY comes back: proves the guard (not something else) removed it."""
    d, b = portal()
    raw = d[d.date <= "2026-12-09"].reset_index(drop=True)
    engine.GUARDS = False
    try:
        dd = engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-09"])
        assert dd.iloc[-1].score >= engine.BUY
        assert engine.trade_plan(dd, 1000, 1, engine.CRYPTO).grade != "No trade"
    finally:
        engine.GUARDS = True


def test_stop_cap():
    assert guards.stop_too_wide(100, 80, "crypto")[0]
    assert not guards.stop_too_wide(100, 90, "crypto")[0]
    assert guards.stop_too_wide(100, 88, "psx")[0]
    assert guards.stop_too_wide(0.017, -0.0002, "crypto")[0]


def test_setups_blocked_rows_make_no_candidates():
    _block_mode(True)
    try:
        _blocked_rows()
    finally:
        _block_mode(False)


def _blocked_rows():
    base = dict(symbol="X", close=100.0, action="BUY", entry=100.0, zone_lo=98.0, zone_hi=100.5, buy_above=101.0,
                max_chase=103.0, stop=95.0, t1=110.0, t2=118.0, setup="Trend pullback", score=6.0, market_up=True,
                pro_best="", day_tone="wait", atr=2.5)
    ok = pd.DataFrame([base])
    assert len(setups.candidates(ok, 0.0015, "crypto")) == 1
    assert len(setups.candidates(pd.DataFrame([{**base, "pump_block": True}]), 0.0015, "crypto")) == 0
    assert len(setups.candidates(pd.DataFrame([{**base, "market_up": False}]), 0.0015, "crypto")) == 0
    assert len(setups.candidates(pd.DataFrame([{**base, "market_up": False}]), 0.002, "psx")) == 1
    assert len(setups.candidates(pd.DataFrame([{**base, "pump_block": np.nan}]), 0.0015, "crypto")) == 1


def test_lifecycle_says_why_a_signal_left(tmp_path):
    p = str(tmp_path / "mem.json")
    shown = pd.DataFrame([dict(symbol="PORTAL", source="Swing", setup="Pullback", p_entry=0.01705, p_stop=0.01356,
                               p_t1=0.02229, live_price=0.0178, status="IN BUY ZONE")])
    radar = pd.DataFrame([dict(symbol="PORTAL", close=0.0178, live_price=0.0178)])
    assert lifecycle.update(shown, radar, shown, "crypto", now=1000, path=p) == []
    # next refresh: score fell to Exit / avoid, not in the list any more, price 0.0142 (above the stop)
    radar2 = pd.DataFrame([dict(symbol="PORTAL", close=0.0142, live_price=0.0142, signal="Exit / avoid")])
    gone = lifecycle.update(pd.DataFrame(), radar2, pd.DataFrame(columns=["symbol", "source"]), "crypto",
                            now=2000, path=p)
    assert len(gone) == 1 and gone[0]["reason"] == "PLAN CANCELLED"
    assert "Exit / avoid" in lifecycle.line(gone[0]) and gone[0]["move_pct"] < -15
    # a stop hit is reported as such
    p2 = str(tmp_path / "mem2.json")
    lifecycle.update(shown, radar, shown, "crypto", now=1000, path=p2)
    radar3 = pd.DataFrame([dict(symbol="PORTAL", close=0.0130, live_price=0.0130)])
    gone = lifecycle.update(pd.DataFrame(), radar3, None, "crypto", now=2000, path=p2)
    assert gone[0]["reason"] == "STOP HIT"
    # forgotten after KEEP_DAYS
    gone = lifecycle.update(pd.DataFrame(), radar3, None, "crypto", now=2000 + 8 * 86400, path=p2)
    assert gone == []


# ---------------------------------------------------------------------------------------------------------------
# v4.7.1 quick-profit mode: pump coins are not dropped, they get small-$ targets + buy-again guidance
# ---------------------------------------------------------------------------------------------------------------
import quickprofit as Q


def test_quick_levels_pay_the_dollars():
    t1, t2, sl = Q.levels(0.017, 40, 5, 10, 5)
    assert abs(Q._usd(0.017, t1, 40) - 5) < 1e-9 and abs(Q._usd(0.017, t2, 40) - 10) < 1e-9
    assert abs(Q._usd(0.017, sl * (1 - Q.SLIP), 40) + 5) < 1e-9


def test_quick_plan_dip_rule_beats_buying_any_day_on_portal():
    d, _ = portal()
    p = Q.plan(d, "PORTAL", 40, 5, 10, 5, market_up=False)
    dip, old = p["table"].iloc[0], p["table"].iloc[1]
    assert dip["win"] > old["win"] + 10 and dip["avg"] > old["avg"]
    assert any("BTC" in w for w in p["warnings"])
    # buys only after a sharp dip and never the day after a +10% day
    x = Q.indicators(d)
    sig = Q.signal_mask(x)
    assert (x.rsi2[sig] < Q.RSI2_MAX).all() and not (x.chg[sig] > Q.NO_CHASE_PCT).any()


def test_dip_level_really_triggers():
    d, _ = portal()
    for cut in (150, 190, 230):
        part = d.iloc[:cut].reset_index(drop=True)
        trig = Q.dip_trigger(Q.indicators(part))
        if not np.isfinite(trig):
            continue
        for f, want in ((0.999, True), (1.02, False)):
            nxt = part.iloc[[-1]].copy()
            nxt["date"] += pd.Timedelta(days=1)
            nxt["open"] = nxt["high"] = nxt["low"] = nxt["close"] = trig * f
            x = Q.indicators(pd.concat([part, nxt], ignore_index=True))
            assert bool(x.rsi2.iloc[-1] < Q.RSI2_MAX) == want, (cut, f)


def test_quick_no_look_ahead():
    d, _ = portal()
    a = Q.replay(d.iloc[:200].reset_index(drop=True), 40, 5, 10, 5)
    b = Q.replay(d, 40, 5, 10, 5)
    b = b[b.date <= a.date.max()]
    pd.testing.assert_frame_equal(a.iloc[:-1].reset_index(drop=True), b.iloc[:len(a) - 1].reset_index(drop=True))


def test_quick_advice_sequence():
    d, _ = portal()
    p = Q.plan(d[d.date <= "2026-12-13"], "PORTAL", 40, 5, 10, 5)
    assert p["active"] and Q.advise(p, p["close"])[0] == "BUY NOW"
    e = 0.0142
    t1, t2, sl = Q.levels(e, 40, 5, 10, 5)
    p = {**p, "sma5": e * 1.5}                                  # far above: the bounce exit isn't due
    assert Q.advise(p, e * 1.01, e)[0] == "HOLD"
    assert Q.advise(p, t1 * 1.001, e)[0] == "SELL HALF"
    assert Q.advise(p, t2 * 1.001, e, half_sold=True)[0] == "SELL ALL"
    assert Q.advise(p, e * 0.999, e, half_sold=True)[0] == "EXIT"
    assert Q.advise(p, sl * 0.99, e)[0] == "EXIT"
    assert Q.advise(p, e * 1.01, e, days_held=3)[0] == "TIME EXIT"
    assert Q.advise({**p, "sma5": e * 1.02}, e * 1.04, e)[0] == "TAKE PROFIT"   # bounced above the 5-day average
    q = Q.plan(d[d.date <= "2026-12-11"], "PORTAL", 40, 5, 10, 5)
    assert not q["active"] and Q.advise(q, q["close"])[0] == "WAIT FOR DIP"


def test_pump_coin_gets_a_quick_setup_instead_of_nothing():
    d, b = portal()
    raw = d[d.date <= "2026-12-13"].reset_index(drop=True)                 # 13 Dec: a dip signal
    snap = engine.snapshot(engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-13"]))
    assert snap["pump_block"] and np.isfinite(snap["q_buy"]) and snap["q_market_buy"]
    row = {**snap, "symbol": "PORTAL", "action": "WAIT", "pro_best": "", "day_tone": "wait", "atr": 0.004}
    c = setups.candidates(pd.DataFrame([row]), 0.0015, "crypto")
    assert list(c.source) == ["Quick"] and c.p_stop.iloc[0] > 0
    sc = setups.build(pd.DataFrame([{**row, "live_price": snap["q_buy"] * 1.2}]), "crypto", 0.0015, frac=1.0)
    assert sc.status.iloc[0] == "WAITING"                        # ran away from the buy price: wait

def test_dip_rule_also_holds_on_an_unseen_coin():
    """XAI/USDT (Nov 2025 - Dec 2026) was never used to choose the rule: the dip rule must still beat buying any day."""
    d = pd.read_csv(os.path.join(DATA, "XAI_1d.csv"), parse_dates=["date"])
    dip = Q.stats(Q.replay(d, 40, 5, 10, 5, days=10000))
    old = Q.stats(Q.replay(d, 40, 5, 10, 5, days=10000, rule="every", sma5_exit=False))
    assert dip["win"] > old["win"] + 8 and dip["avg"] > old["avg"] and dip["avg"] > -0.1


def test_grade_a_dips_beat_grade_b_on_three_coins():
    """v4.9: dips taken while BTC is above its 20-day average (grade A) made money on PORTAL, XAI and PIXEL (PIXEL was
    never used to choose anything); grade-B dips lost on two of the three."""
    b = pd.read_csv(os.path.join(DATA, "BTC_close_1d.csv"), parse_dates=["date"])
    a_tot, b_tot, a_pos = 0.0, 0.0, 0
    for f in ("PORTAL_long_1d.csv", "XAI_1d.csv", "PIXEL_1d.csv"):
        d = pd.read_csv(os.path.join(DATA, f), parse_dates=["date"])
        d = d[d.date < "2026-12-14"].reset_index(drop=True)
        tr = Q.replay(d, 40, 5, 10, 5, days=10000, bench=b)
        a, bb = tr[tr.grade == "A"], tr[tr.grade == "B"]
        assert len(a) >= 4 and len(bb) >= 10
        a_tot += a.usd.sum(); b_tot += bb.usd.sum(); a_pos += a.usd.sum() > 0
        assert (a.usd > 0.05).mean() > (bb.usd > 0.05).mean()
    assert a_pos == 3 and a_tot > 25 and a_tot / 3 > b_tot / 3


def test_grade_b_advice_is_half_size():
    d, _ = portal()
    b = pd.read_csv(os.path.join(DATA, "BTC_close_1d.csv"), parse_dates=["date"])
    p = Q.plan(d[d.date <= "2026-12-13"], "PORTAL", 40, 5, 10, 5, bench=b[b.date <= "2026-12-13"])
    assert p["grade"] == "B" and p["size_now"] == 20
    act, txt = Q.advise(p, p["close"])
    assert act == "BUY SMALL" and "$20" in txt
    up = Q.btc_up(pd.Series(pd.to_datetime(["2026-08-20", "2026-12-04"])), b)
    assert list(up) == [1.0, 0.0]


def _row(sym, **kw):
    base = dict(symbol=sym, close=100.0, action="BUY", entry=100.0, zone_lo=98.0, zone_hi=100.5, buy_above=101.0,
                max_chase=103.0, stop=95.0, t1=110.0, t2=118.0, setup="Trend pullback", score=6.0, market_up=True,
                pro_best="", day_tone="wait", atr=2.5, live_price=99.5)
    base.update(kw)
    return base


def test_already_moved_signals_go_to_the_bottom_not_away():
    """v4.10: a BUY that started 9 days ago at 80 and is now 100 (+25%, 8 ATR) is ALREADY MOVED: still listed, but
    last; a BUY that started today is NEW and comes first."""
    rows = [_row("OLD", buy_age=9, buy_start_close=80.0, score=7.0),
            _row("NEW", buy_age=0, buy_start_close=99.0, score=5.0)]
    sc = setups.build(pd.DataFrame(rows), "crypto", 0.0015, frac=1.0)
    st_ = dict(zip(sc.symbol, sc.status))
    assert st_["OLD"] == "ALREADY MOVED" and st_["NEW"] != "ALREADY MOVED"
    t = setups.top(sc)
    assert list(t.symbol) == ["NEW", "OLD"] and list(t.tier) == [0, 2]
    assert list(setups.top(sc, new_only=True).symbol) == ["NEW"]
    assert list(setups.top(sc, include_late=False).symbol) == ["NEW"]
    old = sc[sc.symbol == "OLD"].iloc[0]
    assert any("late entry" in w for w in old.warnings) and old.moved_pct > 20
    assert any("NEW signal" in w for w in sc[sc.symbol == "NEW"].iloc[0].why)


def test_buy_run_age_and_move():
    d, b = portal()
    raw = d[d.date <= "2026-12-11"].reset_index(drop=True)
    dd = engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-11"])
    r = engine.buy_run(dd)
    assert r["buy_age"] is not None and r["buy_age"] >= 1          # BUY since 8 Dec
    assert abs(r["run_pct"] - (dd.close.iloc[-1] / r["buy_start_close"] - 1) * 100) < 1e-9


def test_older_valid_buy_keeps_its_place():
    """The JVDC case: an older in-zone BUY is not removed. Order: NEW, then older valid, then already moved; the
    dashboard shows up to 5 cards in EACH group, so the older one stays visible."""
    rows = [_row("JVDC", buy_age=10, buy_start_close=99.0, score=7.0),
            _row("NEWX", buy_age=0, buy_start_close=99.0, score=2.5, rel_volume=0.9, weekly_trend="flat"),
            _row("RAN", buy_age=6, buy_start_close=85.0, score=8.0)]
    sc = setups.build(pd.DataFrame(rows), "psx", 0.002, frac=1.0)
    t = setups.top(sc, k=30)
    assert list(t.symbol) == ["NEWX", "JVDC", "RAN"] and list(t.tier) == [0, 1, 2]
    assert list(setups.top(sc, fresh_first=False, include_late=False).symbol)[0] == "JVDC"   # v4.6 order still there

def test_swing_targets_and_btc_grade():
    """v4.11: swing T1 = 1R, T2 = 2R (closer targets won 52% vs 38%), crypto BUYs graded by BTC's 20-day average."""
    d, b = portal()
    raw = d[d.date <= "2026-12-09"].reset_index(drop=True)
    dd = engine.analyse(raw, engine.CRYPTO, b[b.date <= "2026-12-09"])
    p = engine.trade_plan(dd, 1000, 1, engine.CRYPTO)
    risk = p.entry - p.stop
    assert abs(p.target1 - (p.entry + engine.SWING_T1_R * risk)) < 1e-9 and engine.SWING_T1_R == 1.0
    assert abs(p.target2 - (p.entry + engine.SWING_T2_R * risk)) < 1e-9
    assert engine.snapshot(dd)["btc_grade"] == "B"                       # BTC under its 20-day average on 9 Dec
    row = _row("X", btc_grade="B")
    sc = setups.build(pd.DataFrame([row, {**_row("Y", btc_grade="A")}]), "crypto", 0.0015, frac=1.0)
    assert any("Grade B" in w for w in sc[sc.symbol == "X"].iloc[0].warnings)
    assert list(setups.top(sc).symbol)[0] == "Y"


def test_jvdc_buy_still_listed():
    """The JVDC (PSX) BUY of 10-14 Dec 2026 is listed by v4.11 exactly as by the original version."""
    d = pd.read_csv(os.path.join(DATA, "JVDC_1d.csv"), parse_dates=["date"])
    for end in ("2026-12-10", "2026-12-11", "2026-12-14"):
        dd = engine.analyse(d[d.date <= end].reset_index(drop=True), engine.PSX, None)
        lab, tone = engine.label_for(dd.score.iloc[-1])
        assert tone == "buy" and engine.trade_plan(dd, 1e6, 1, engine.PSX).grade != "No trade"


if __name__ == "__main__":
    import tempfile
    import pathlib
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            if "tmp_path" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
                fn(pathlib.Path(tempfile.mkdtemp()))
            else:
                fn()
            print("ok:", name)
