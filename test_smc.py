"""Tests for the Smart Money Concepts engine (smc.py). Offline.

    python -m pytest tests/test_smc.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import smc  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")


@pytest.fixture(autouse=True)
def plain_rules():
    """The mechanics are tested without the v4.16 strict filter; test_strict_filter covers the filter itself."""
    old, smc.STRICT = smc.STRICT, False
    yield
    smc.STRICT = old


def leg(rows, end, n, vol=1e6):
    """Add n candles moving in a straight line from the last close to `end`."""
    start = rows[-1][3]
    for k in range(1, n + 1):
        o, c = start + (end - start) * (k - 1) / n, start + (end - start) * k / n
        rows.append((o, max(o, c) + 0.1, min(o, c) - 0.1, c, vol))


def frame(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"]).assign(
        date=pd.date_range("2026-01-01", periods=len(rows)))


def model():
    """Downtrend (lower high 95.1 → low 84.9 → lower high 89.1), a sweep of 84.9, then a move up that closes
    above 89.1 (change of character) and leaves a gap between 88.2 and 90.5."""
    rows = [(110.0, 110.1, 109.9, 110.0, 1e6)]
    leg(rows, 100, 30)
    leg(rows, 90, 8)
    leg(rows, 95, 5)
    leg(rows, 85, 8)
    leg(rows, 89, 5)
    leg(rows, 86, 4)
    rows += [(86.0, 86.6, 84.0, 86.5, 2e6),       # sweep: under 84.9, close back above
             (86.5, 88.2, 86.4, 88.0, 2e6),
             (88.0, 91.2, 87.9, 91.0, 3e6),       # close above 89.1 = CHoCH
             (91.0, 92.5, 90.5, 92.0, 2e6)]       # low 90.5 > high 88.2 two candles back = FVG
    return rows


def test_sweep_choch_fvg_is_found_and_planned():
    an = smc.analyse(frame(model()), "TEST")
    n = len(an.d)
    sw = [s for s in an.sweeps if s.dir == 1][-1]
    assert sw.i == n - 4 and sw.level == pytest.approx(84.9) and sw.extreme == 84.0
    ev = an.events[-1]
    assert (ev.kind, ev.dir, ev.i) == ("CHoCH", 1, n - 2) and ev.level == pytest.approx(89.1)
    gap = [f for f in an.fvgs if f.dir == 1][-1]
    assert (gap.i, gap.bottom, gap.top) == (n - 1, 88.2, 90.5) and gap.touched < 0
    st = an.setup
    assert st is not None and st.model == "Sweep → CHoCH → FVG" and st.status == "PENDING"
    assert st.entry == 90.5 and st.stop < 84.0 and st.t1 > st.entry and st.t2 > st.t1
    assert st.rr1 == pytest.approx(1.5) and st.rr2 == pytest.approx(3.0)       # no liquidity 1R-3R away
    assert an.action == "LIMIT ORDER" and "Limit buy at 90.5" in an.headline
    assert st.score >= 75 and st.grade == "A"
    assert [p[0] for p in st.parts][:2] == ["Liquidity sweep", "Change of character"]
    assert an.breakout["status"] == "HOLDING" and an.trend == 1
    z = smc.size(st, 1000, 1.0)
    assert z["loss"] == pytest.approx(10.0) and z["cost"] <= 250.0 + 1e-9


def test_fill_then_buy_zone_then_stop():
    rows = model() + [(92.0, 92.2, 90.0, 91.0, 1e6)]                 # trades back into the gap
    an = smc.analyse(frame(rows), "TEST")
    assert an.setup.status == "ACTIVE" and an.setup.fill == 90.5 and an.action == "BUY ZONE"
    an = smc.analyse(frame(rows + [(91.0, 91.2, 80.0, 81.0, 1e6)]), "TEST")
    st = an.setups[-1]
    assert st.status == "STOPPED" and -1.15 < st.r < -1.0            # 1R plus fees and slippage
    assert an.setup is None and an.action in ("NO TRADE", "WAIT", "WATCH")


def test_targets_half_then_rest():
    rows = model() + [(92.0, 92.2, 90.0, 91.0, 1e6)]
    st0 = smc.analyse(frame(rows), "TEST").setup
    rows += [(91.0, st0.t1 + 0.5, 90.9, st0.t1, 1e6)]
    an = smc.analyse(frame(rows), "TEST")
    assert an.setup.half and an.setup.status == "ACTIVE" and an.action == "MANAGE"
    assert an.setup.live_stop > an.setup.fill                         # stop moved to break-even plus fees
    rows += [(st0.t1, st0.t2 + 0.5, st0.t1 - 0.5, st0.t2, 1e6)]
    st = smc.analyse(frame(rows), "TEST").setups[-1]
    assert st.status == "T2" and 2.0 < st.r < 2.25                    # 0.5 × 1.5R + 0.5 × 3R minus costs


def test_fill_candle_cannot_also_take_profit():
    """Filled inside a candle: that candle's high may have printed before the fill, so it never counts as T1."""
    rows = model()
    st0 = smc.analyse(frame(rows), "TEST").setup
    rows += [(92.0, st0.t1 - 0.2, 90.0, 91.0, 1e6)]
    an = smc.analyse(frame(rows), "TEST")
    assert an.setup.status == "ACTIVE" and not an.setup.half


def test_ran_away_without_pullback():
    rows = model()
    st0 = smc.analyse(frame(rows), "TEST").setup
    an = smc.analyse(frame(rows + [(92.0, st0.t1 + 1, 91.5, st0.t1, 1e6)]), "TEST")
    assert an.setups[-1].status == "RAN AWAY" and an.setup is None
    assert "ran to T1 without a pull-back" in an.headline


def test_stop_too_wide_is_no_trade():
    an = smc.analyse(frame(model()), "TEST", params=smc.Params(max_stop_pct=3.0))
    assert an.setup is None and an.action == "NO TRADE" and "wider than the 3% limit" in an.headline


def test_watch_before_the_break():
    an = smc.analyse(frame(model()[:-3]), "TEST")                     # the sweep candle is the last one
    assert an.action == "WATCH" and an.watch_kind == "CHoCH" and an.watch_level == pytest.approx(89.1)
    assert "close above 89.1" in an.headline


def test_bearish_structure_is_no_buy():
    rows = [(110.0, 110.1, 109.9, 110.0, 1e6)]
    leg(rows, 100, 30); leg(rows, 90, 8); leg(rows, 95, 5); leg(rows, 85, 8); leg(rows, 88, 4); leg(rows, 80, 6)
    an = smc.analyse(frame(rows), "TEST")
    assert an.trend == -1 and an.action == "NO TRADE" and an.setup is None and "Bearish structure" in an.headline
    assert any("No new buys" in w for w in an.warnings)


@pytest.mark.parametrize("name", ["XAI_1d.csv", "PIXEL_1d.csv", "PORTAL_long_1d.csv"])
def test_no_look_ahead_on_real_candles(name):
    """Everything known at candle t must be identical when the later candles are cut off."""
    df = pd.read_csv(os.path.join(DATA, name))
    full = smc.analyse(df, "X")
    key = lambda s: (s.arm, s.model, round(s.entry, 12), round(s.stop, 12), round(s.t1, 12), round(s.t2, 12),  # noqa: E731
                     s.score, s.blocked)
    for t in (120, 200, 260, 320, len(df) - 30, len(df) - 3):
        part = smc.analyse(df.iloc[:t], "X")
        assert [(e.i, e.kind, e.dir, e.level) for e in part.events] == \
               [(e.i, e.kind, e.dir, e.level) for e in full.events if e.i < t]
        assert [(s.i, s.dir, s.level, s.extreme) for s in part.sweeps] == \
               [(s.i, s.dir, s.level, s.extreme) for s in full.sweeps if s.i < t]
        assert [(f.i, f.dir, f.bottom, f.top) for f in part.fvgs] == \
               [(f.i, f.dir, f.bottom, f.top) for f in full.fvgs if f.i < t]
        assert [key(s) for s in part.setups] == [key(s) for s in full.setups if s.arm < t]
        done = {s.arm: s for s in full.setups if 0 <= s.out_i < t and np.isfinite(s.r)}
        for s in part.setups:                                         # a closed trade never changes afterwards
            if s.arm in done:
                assert s.status == done[s.arm].status and s.r == pytest.approx(done[s.arm].r)


def test_fair_value_gap_lifecycle():
    rows = [(10.0, 10.1, 9.9, 10.0, 1e6)] * 45
    rows += [(10.0, 10.2, 9.9, 10.1, 1e6), (10.1, 11.2, 10.1, 11.1, 1e6), (11.1, 11.6, 10.8, 11.5, 1e6),
             (11.5, 11.6, 10.6, 11.0, 1e6),       # trades into the gap (10.2 – 10.8)
             (11.0, 11.1, 10.1, 10.9, 1e6),       # trades through all of it
             (10.9, 11.0, 10.0, 10.05, 1e6)]      # closes under it
    an = smc.analyse(frame(rows), "T")
    f = [g for g in an.fvgs if g.dir == 1][0]
    n = len(rows)
    assert (f.bottom, f.top, f.touched, f.filled, f.broken) == (10.2, 10.8, n - 3, n - 2, n - 1)
    assert not smc.open_fvgs(an, 1)


def test_small_trade_needs_to_cover_fees():
    rows = [(r[0] / 1, r[1], r[2], r[3], r[4]) for r in model()]
    df = frame(rows)
    tight = df.assign(**{c: 100 + (df[c] - 100) * 0.002 for c in ("open", "high", "low", "close")})   # tiny moves
    an = smc.analyse(tight, "T", tf="15m", params=smc.Params())
    assert an.setup is None and any("fees would eat it" in s.blocked for s in an.setups)


def test_price_text():
    assert smc.px(0.00654458) == "0.006545" and smc.px(0.0074) == "0.0074" and smc.px(64123.456) == "64,123.46"
    assert smc.px(1.5) == "1.5" and smc.px(float("nan")) == "n/a" and smc.px(0.000012345) == "0.00001234"


def test_bundled_study_and_rows():
    tr, fun = smc.study(ROOT)
    assert set(fun.symbol) == {"PORTAL", "XAI", "PIXEL"} and (fun.setups >= fun.filled).all()
    assert len(tr) <= int(fun.filled.sum())                           # closed trades only
    tb = smc.study_table(tr)
    assert tb.iloc[0].trades == len(tr) and {"won", "avg_r", "oos_r"} <= set(tb.columns)
    an = smc.analyse(pd.read_csv(os.path.join(DATA, "XAI_1d.csv")), "XAI")
    r = smc.row(an)
    assert r["symbol"] == "XAI" and r["action"] in smc.ACTION_RANK and r["structure"] in ("Bullish", "Bearish", "Neutral", "Pull-back in uptrend", "Bounce in downtrend")
    assert "ACTION:" in smc.report(an, account=1000)
    short = smc.analyse(pd.read_csv(os.path.join(DATA, "XAI_1d.csv")).head(20), "XAI")
    assert short.error and smc.row(short)["action"] == "NO TRADE"


def test_higher_timeframe_bias_scores_and_warns():
    up = smc.analyse(frame(model()), "T", bias=1, bias_src="4-hour structure").setup
    dn_an = smc.analyse(frame(model()), "T", bias=-1, bias_src="4-hour structure")
    assert up.score - dn_an.setup.score == 10
    assert any("counter-trend" in w for w in dn_an.warnings)
    assert smc.trend_of(frame(model())) == 1


def test_chart_and_cards_build():
    pytest.importorskip("plotly")
    pytest.importorskip("streamlit")
    import smcdesk
    T = dict(NAVY="#0A111C", PAGE="#070B12", INK="#0E141F", PANEL="#151D2B", LINE="#1F2A3B", GRID="#162030",
             TEXT="#E6EDF7", MUTED="#8A97AB", GOLD="#E8B931", BUY="#16C784", SELL="#EA3943", WAIT="#F5A524",
             UP_BG="#0D2A1F", DN_BG="#2C1216", C1="#338ced", C2="#e76624", C3="#9887ef", C4="#e24d8b")
    for an in (smc.analyse(frame(model()), "TEST"),
               smc.analyse(pd.read_csv(os.path.join(DATA, "PIXEL_1d.csv")), "PIXEL")):
        fig = smcdesk.figure(an, T, filled=True)
        assert len(fig.data) >= 2 and len(fig.layout.shapes) >= 1
        html = smcdesk.hero(an, "USDT")
        assert html.count("<li") == 4 and an.symbol in html
        r = smc.row(an); r["closes"] = an.d.close.tail(48).to_list()
        assert an.symbol in smcdesk.coin_card(pd.Series(r), T, "USDT")
    assert "Entry" in smcdesk.ladder(smc.analyse(frame(model()), "TEST"), 92.0, "USDT")

    sc = smcdesk.Scan("t", lambda s: frame(model()), "crypto", "1d", workers=2)
    sc.set_items(["AAA", "BBB"])
    sc.run_once()
    assert list(sc.table.symbol) == ["AAA", "BBB"] and (sc.table.action == "LIMIT ORDER").all() and not sc.failed


def test_money_after_fees_and_best_pick():
    m = smc.money(100.0, 95.0, 110.0, 120.0, 1000.0, 1.0, 100.0)
    assert m["units"] == pytest.approx(2.0) and m["cost"] == pytest.approx(200.0)
    assert 10.0 < m["loss"] < 11.2                                   # 1% of capital plus fees and slippage
    assert 0 < m["gain1"] < 10.0 and 28.0 < m["gain2"] < 30.0        # +10 and +20 on one unit each, minus fees
    cap = smc.money(100.0, 99.0, 103.0, 106.0, 1000.0, 1.0, 25.0)
    assert cap["capped"] and cap["cost"] == pytest.approx(250.0)
    whole = smc.money(100.0, 95.0, 110.0, 120.0, 1000.0, 1.0, 100.0, "psx", fractional=False)
    assert whole["units"] == 2.0
    assert smc.money(np.nan, np.nan, np.nan, np.nan, 1000.0, 1.0)["units"] == 0
    rows = [dict(tf="1d", action="LIMIT ORDER", score=62, entry=1.0, units=5, rr=2.0),
            dict(tf="4h", action="BUY ZONE", score=80, entry=1.0, units=5, rr=1.5),
            dict(tf="1h", action="MANAGE", score=95, entry=1.0, units=5, rr=3.0),
            dict(tf="15m", action="WAIT", score=0, entry=np.nan, units=0)]
    assert smc.best_pick(rows)["tf"] == "4h" and smc.best_pick(rows[2:]) is None


def test_live_price_strip_and_chart_line():
    pytest.importorskip("streamlit")
    import time
    import smcdesk
    an = smc.analyse(frame(model()), "TEST")
    html = smcdesk.live_strip(an, dict(price=91.0, time=time.time() - 3, source="Binance"), "USDT")
    assert "Live price, USDT" in html and ">91<" in html and "Entry" in html and "Binance, 3s ago" in html
    assert "-0.55%" in html                                        # entry 90.5 is 0.55% under the live 91.0
    off = smcdesk.live_strip(an, {}, "USDT")
    assert "n/a" in off and "no live feed" in off and "Not available right now" in off
    T = dict(INK="#0E141F", PANEL="#151D2B", LINE="#1F2A3B", GRID="#162030", TEXT="#E6EDF7", MUTED="#8A97AB",
             GOLD="#E8B931", BUY="#16C784", SELL="#EA3943", C1="#338ced", C3="#9887ef")
    a, b = smcdesk.figure(an, T), smcdesk.figure(an, T, live=91.0)
    assert len(b.layout.shapes) == len(a.layout.shapes) + 1
    assert any("Live 91" in x.text for x in b.layout.annotations)
    r = smc.row(an); r["closes"] = an.d.close.tail(48).to_list()
    T.update(WAIT="#F5A524", UP_BG="#0D2A1F", DN_BG="#2C1216")
    assert "Live 91 (-0.5% to entry)" in smcdesk.coin_card(pd.Series(r), T, "USDT", 91.0)
    assert "Last close" in smcdesk.coin_card(pd.Series(r), T, "USDT")


def up_model():
    """Uptrend (100 → 122 → 112 → 140), a deep pull-back that stays above the leg low 111.9, a sweep of the
    pull-back low 115.9, then a close above 120.1 that leaves a gap between 119.2 and 121.5."""
    rows = [(100.0, 100.1, 99.9, 100.0, 1e6)]
    leg(rows, 101, 14); leg(rows, 122, 8); leg(rows, 112, 5); leg(rows, 140, 8)
    leg(rows, 116, 7); leg(rows, 120, 4); leg(rows, 117, 3)
    rows += [(117.0, 117.6, 115.0, 117.5, 2e6),      # sweep under 115.9, close back above
             (117.5, 119.2, 117.4, 119.0, 2e6),
             (119.0, 122.2, 118.9, 122.0, 3e6),      # close above the pull-back's swing high 120.1
             (122.0, 123.5, 121.5, 123.0, 2e6)]      # low 121.5 > high 119.2 two candles back = FVG
    return rows


def test_strict_filter():
    smc.STRICT = True
    p15, p1d = smc.params_for("15m"), smc.params_for("1d")
    assert p15.need_bias and p15.max_pos == 0.62 and p15.need_major and p15.bias_up
    assert p1d.need_major and not p1d.bias_up                          # daily: flat is allowed, down is not
    # with the trend: an uptrend, a pull-back, a sweep, a break back up -> a tradable plan
    up = smc.analyse(frame(up_model()), "T")
    assert up.major == 1 and up.bias == 1 and up.bias_src == smc.DAILY_BIAS_SRC
    assert up.setup is not None and up.action == "LIMIT ORDER" and up.setup.entry == pytest.approx(121.5)
    assert up.setup.stop < 115.0 < up.protected + 1e-9                 # stop under the swept low
    # against the trend: the same shape at the bottom of a downtrend is refused, with the reason
    df = frame(model())
    dn = smc.analyse(df, "T")
    assert dn.setup is None and dn.action == "NO TRADE" and "50-day trend is down" in dn.headline
    assert dn.major == -1 and any("BOUNCE inside a downtrend" in x for x in dn.notes)
    assert smc.row(dn)["structure"] == "Bounce in downtrend" and smc.row(dn)["swing_trend"] == "Down"
    # a rising bigger picture is not enough when this timeframe's own swing structure is down
    b = smc.analyse(df, "T", bias=1, bias_src="4-hour structure")
    assert b.setup is None and "swing structure is down" in b.headline
    flat = smc.analyse(frame(up_model()), "T", tf="15m", bias=0, bias_src="4-hour structure",
                       params=smc.replace(smc.params_for("15m"), swing=3, max_stop_pct=15.0))
    assert flat.setup is None and "4-hour structure is not up" in flat.headline
    hi = smc.analyse(frame(up_model()), "T", params=smc.replace(smc.params_for("1d"), max_pos=0.1))
    assert hi.setup is None and "premium" in hi.headline
    assert smc.analyse(df, "T", params=smc.params_for("1d", strict=False), bias=-1, bias_src="x").setup is not None
    assert len(smc.EVIDENCE) == 6 and all(r[4] < 0 for r in smc.EVIDENCE)     # the honest number: it lost in the test


def test_pullback_in_an_uptrend_is_not_called_bearish():
    """v4.18: one deeper pull-back used to flip the whole read to 'Bearish structure'. The swing structure only
    turns when a candle CLOSES under the low of the leg that made the last break up."""
    smc.STRICT = True
    rows = [(100.0, 100.1, 99.9, 100.0, 1e6)]
    leg(rows, 104, 12); leg(rows, 120, 10); leg(rows, 114, 5); leg(rows, 132, 8); leg(rows, 126, 5); leg(rows, 140, 7)
    leg(rows, 131, 6); leg(rows, 134, 4); leg(rows, 129, 4)
    an = smc.analyse(frame(rows), "T")
    assert an.trend == -1 and an.major == 1                            # short-term down, swing structure up
    assert an.action == "WAIT" and "Pull-back inside an uptrend" in an.headline and "Bearish structure" not in an.headline
    assert smc.row(an)["structure"] == "Pull-back in uptrend"
    assert an.protected == pytest.approx(125.9)
    leg(rows, 122, 4)                                                  # now it closes under the protected low
    an = smc.analyse(frame(rows), "T")
    assert an.major == -1 and an.trend == -1 and "Bearish structure" in an.headline


def test_major_trend_is_causal():
    df = pd.read_csv(os.path.join(DATA, "XAI_1d.csv"), parse_dates=["date"])
    d = smc._frame(df)
    full, _ = smc.major_trend(d, smc.find_swings(d.high.to_numpy(float), d.low.to_numpy(float), 3))
    for cut in (120, 250, 333):
        dc = smc._frame(df.iloc[:cut])
        part, _ = smc.major_trend(dc, smc.find_swings(dc.high.to_numpy(float), dc.low.to_numpy(float), 3))
        assert (part == full[:cut]).all()
    assert set(np.unique(full)) <= {-1, 0, 1}
    b = smc.daily_bias(d)
    assert (smc.daily_bias(d.iloc[:200]) == b[:200]).all() and set(np.unique(b)) <= {-1, 0, 1}


def test_a_new_setup_after_a_stopped_one_is_named_as_new():
    """The complaint behind v4.18: 'the entry was 0.23, the coin fell, now the entry is 0.12'. A lower plan after a
    stop-out is a different trade, and the read has to say what became of the first one."""
    found = 0
    for name in ("XAI_1d.csv", "PIXEL_1d.csv", "PORTAL_long_1d.csv"):
        df = pd.read_csv(os.path.join(DATA, name), parse_dates=["date"])
        for cut in range(80, len(df) + 1):
            an = smc.analyse(df.iloc[:cut], "T", params=smc.params_for("1d", strict=False))
            if an.setup is None:
                continue
            dead = [s for s in an.setups if s.arm < an.setup.arm and not s.blocked and s.status == "STOPPED"
                    and an.setup.arm - s.arm <= 3 * an.p.sweep_look]
            if dead and dead[-1] is [s for s in an.setups if s is not an.setup and s.arm < an.setup.arm and not s.blocked
                                     and s.status in ("STOPPED", "BREAK-EVEN", "EXPIRED", "RAN AWAY", "TIME", "T2")][-1]:
                assert any("was stopped out" in x and "not the old entry moved" in x for x in an.notes)
                found += 1
    assert found > 0


def test_bias_series_is_causal():
    lo = pd.read_csv(os.path.join(DATA, "XAI_1d.csv"), parse_dates=["date"])
    wk = smc._resample(smc.clean(lo), "5D")
    full = smc.bias_series(lo, wk, "1d")
    cut = 300
    part = smc.bias_series(lo.iloc[:cut], smc._resample(smc.clean(lo.iloc[:cut]), "5D"), "1d")
    assert len(full) == len(lo) and set(np.unique(full)) <= {-1, 0, 1}
    assert (part[:cut - 5] == full[:cut - 5]).all()
