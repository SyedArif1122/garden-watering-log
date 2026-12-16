"""Tests for verdict.py (v4.19): one answer per coin, the dashboard and the Smart money desk never contradict.

    python -m pytest tests/test_verdict.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import engine  # noqa: E402
import smc  # noqa: E402
import verdict  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
COINS = (("PORTAL_long_1d.csv", engine.CRYPTO), ("XAI_1d.csv", engine.CRYPTO), ("PIXEL_1d.csv", engine.CRYPTO))


def walk(name, market, step=1):
    df = pd.read_csv(os.path.join(DATA, name), parse_dates=["date"])
    d = engine.analyse(df, market)
    for k in range(80, len(df) + 1, step):
        sub = d.iloc[:k]
        plan = engine.trade_plan(sub, 1000, 1, market)
        an = smc.analyse(df.iloc[:k], "T", market.key, "1d")
        before = an.action
        tr = verdict.trend(sub)
        if tr.state < 0:
            smc.overrule(an, tr.why, tr.turn)
        yield sub, plan, an, before, tr, verdict.final(sub, plan, an, tr)


@pytest.mark.parametrize("name,market", COINS)
def test_the_two_desks_never_contradict(name, market):
    """The complaint: 'SMC says buy but the dashboard says avoid'. Walk every day of the real candles."""
    seen = set()
    for sub, plan, an, before, tr, v in walk(name, market):
        tone = engine.label_for(sub.score.iloc[-1])[1]
        seen.add(v.action)
        assert v.action in ("BUY", "BUY PULL-BACK", "MANAGE", "WAIT", "AVOID")
        if tone == "sell" or bool(sub.g_downtrend.iloc[-1]):
            assert tr.state == -1 and v.action == "AVOID"              # dashboard says avoid -> everyone says avoid
            assert an.action not in smc.TRADABLE and "daily trend" in v.headline
        if tr.state < 0:
            assert v.action == "AVOID" and not v.has_levels and tr.why and an.action not in smc.TRADABLE
            if before in smc.TRADABLE and an.setup is None:            # a resting SMC order is named, and overruled
                assert an.overruled is not None and "overruled by the daily trend" in an.headline
                assert any("OVERRULED" in x for x in v.notes)
            elif before in smc.TRADABLE:                               # already filled: stays visible, to manage
                assert an.setup.status == "ACTIVE" and an.action == "MANAGE" and "No new entry" in an.headline
        if v.action in ("BUY", "BUY PULL-BACK"):
            assert tr.state >= 0 and v.has_levels and v.stop < v.entry < v.t1 < v.t2
            assert v.half == (tr.state == 0)
            rows = dict(verdict.figures(v, 1000, 1.0))
            assert verdict.px(v.entry) in rows["Entry"] and verdict.px(v.stop) in rows["Stop-loss"]
            assert "R)" in rows["Target 1 (sell half, stop to entry)"] and "Loss if stopped" in rows
        if v.action == "BUY":
            assert v.stop < v.entry_lo <= v.entry <= v.entry_hi            # the buy zone never reaches under the stop
            assert plan.locked and plan.status in ("NEW", "OPEN") and v.entry == plan.entry and v.stop == plan.stop
        if v.action == "BUY PULL-BACK":
            assert v.limit and an.setup is not None and v.entry == an.setup.entry
            assert any("not a conflict" in x for x in v.notes)         # why the dashboard shows Wait meanwhile
        text = verdict.markdown(v, 1000, 1.0)
        assert text.startswith(f"**One answer: {v.action}**") and "Swing structure" in text and "Dashboard score" in text
        assert verdict.one_line(v).startswith(v.action)
    assert "AVOID" in seen


def test_trend_reads_the_candle_structure_and_is_causal():
    df = pd.read_csv(os.path.join(DATA, "XAI_1d.csv"), parse_dates=["date"])
    d = engine.analyse(df, engine.CRYPTO)
    full = [verdict.trend(d.iloc[:k]).state for k in (150, 250, 333)]
    again = [verdict.trend(engine.analyse(df.iloc[:k], engine.CRYPTO)).state for k in (150, 250, 333)]
    assert full == again                                               # later candles never change an earlier read
    t = verdict.trend(d)
    names = [c[0] for c in t.checks]
    assert names[:4] == ["Swing structure", "50-day trend", "Trend line", "Dashboard score"]
    assert "Last two swing highs" in t.checks[0][2] and t.candle and t.as_of == str(d.date.iloc[-1].date())
    assert (t.state == -1) == any(s < 0 for _, s, _ in t.checks[:4])
    if t.state < 0:
        assert t.turn
    assert verdict.trend(d.iloc[:20]).state == 0                       # too little history: no read, no buy bias


def test_overrule_keeps_a_filled_trade_visible():
    """A trade you may already be in is never hidden: it becomes MANAGE with the reason, not NO TRADE."""
    hit = 0
    for name, market in COINS:
        df = pd.read_csv(os.path.join(DATA, name), parse_dates=["date"])
        for k in range(80, len(df) + 1):
            an = smc.analyse(df.iloc[:k], "T", market.key, "1d", params=smc.params_for("1d", strict=False))
            if an.setup is not None and an.setup.status == "ACTIVE":
                st = an.setup
                smc.overrule(an, "swing structure down", "a daily close above 1")
                assert an.setup is st and an.action == "MANAGE" and "No new entry" in an.headline
                assert any("keep the stop" in w for w in an.warnings)
                hit += 1
    assert hit > 0


def test_top_setups_drop_every_planner_in_a_downtrend():
    import setups
    row = dict(symbol="X", action="BUY", entry=10.0, stop=9.0, t1=11.0, t2=12.0, setup="Pullback entry", zone_lo=9.9,
               zone_hi=10.1, buy_above=10.2, max_chase=10.5, close=10.0, pro_best="EMA pullback", pro_verdict="BUY",
               pro_best_status="ACTIVE", pro_best_entry=10.0, pro_best_stop=9.0, pro_best_t1=11.0, atr=0.5)
    up = setups.candidates(pd.DataFrame([dict(row, trend_state=1)]))
    assert set(up.source) >= {"Swing", "Pro"}
    assert setups.candidates(pd.DataFrame([dict(row, trend_state=-1)])).empty
    assert len(setups.candidates(pd.DataFrame([row]))) == len(up)      # rows without the field behave as before
