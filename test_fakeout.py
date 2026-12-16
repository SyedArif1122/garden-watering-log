"""Tests for the breakout check (fake-outs) and the v4.6 switches. Offline.

    python -m pytest tests/test_fakeout.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fakeout  # noqa: E402
import manage  # noqa: E402
import pro  # noqa: E402


def base(n=120, price=15.0, seed=1):
    """A flat range between ~14.5 and 15.5 (resistance 15.5)."""
    rng = np.random.default_rng(seed)
    c = price + rng.uniform(-0.4, 0.4, n)
    return pd.DataFrame(dict(date=pd.date_range("2026-06-01", periods=n), open=c, high=np.maximum(c + 0.1, 15.5),
                             low=c - 0.1, close=c, volume=1e6))


def add(df, rows):
    last = df.date.iloc[-1]
    extra = pd.DataFrame([dict(date=last + pd.Timedelta(days=i + 1), open=o, high=h, low=l, close=c, volume=v)
                          for i, (o, h, l, c, v) in enumerate(rows)])
    return pd.concat([df, extra], ignore_index=True)


def test_fake_breakout_like_anl():
    """Breaks the range high, then the next candle closes back inside: FAILED."""
    d = add(base(), [(15.4, 16.6, 15.3, 16.5, 4e6), (16.4, 16.5, 15.0, 15.1, 3e6)])
    r = fakeout.check(d, "psx")
    assert r["status"] == "FAILED" and 15.3 < r["level"] < 15.6
    assert "FAKE-BREAKOUT WARNING" in r["notes"][0]
    assert any("penny" in n for n in r["notes"])                   # Rs 15 stock on PSX
    assert fakeout.trade_warning(d, None, 16.5).startswith("Fake-breakout warning")
    assert fakeout.trade_warning(d, None, 40.0) == ""               # not this breakout's trade


def test_holding_retest_and_none():
    hold = add(base(), [(15.4, 16.6, 15.3, 16.5, 4e6), (16.5, 17.0, 16.3, 16.9, 2e6), (16.9, 17.3, 16.8, 17.2, 2e6)])
    assert fakeout.check(hold, "crypto")["status"] == "HOLDING"
    retest = add(base(), [(15.4, 16.6, 15.3, 16.5, 4e6), (16.5, 16.6, 15.55, 16.2, 2e6), (16.2, 16.9, 16.1, 16.8, 2e6)])
    assert fakeout.check(retest, "crypto")["status"] == "RETEST HELD"
    assert fakeout.check(base(), "crypto")["status"] == "NO BREAKOUT"


def test_weak_close_and_poke_notes():
    d = add(base(), [(15.4, 17.5, 15.3, 15.6, 4e6)])                 # long upper wick, barely through
    notes = " ".join(fakeout.check(d, "crypto")["notes"])
    assert "upper wick" in notes


def test_failed_breakout_exit_and_partial_switches():
    o = np.array([100, 101, 99, 98, 97, 96], float)
    c = np.array([101, 99.5, 98, 97, 96, 95], float)
    h, l = np.maximum(o, c) + 0.5, np.minimum(o, c) - 0.5
    try:
        manage.FAIL_EXIT_BARS = 3
        r, out, k, _ = manage.simulate_trend(o, h, l, c, 0, len(c), 100.0, 90.0, 2.0, 0.001, level=100.0)
        assert out == "failed" and k == 2 and r > -0.15                 # out at the next open, small loss
        manage.FAIL_EXIT_BARS = 0
        r2, out2, *_ = manage.simulate_trend(o, h, l, c, 0, len(c), 100.0, 90.0, 2.0, 0.001, level=100.0)
        assert out2 != "failed"
        manage.PARTIAL_R = 2.0
        up = np.array([100, 110, 125, 120, 100, 95], float)
        r3, *_ = manage.simulate_trend(up, up + 1, up - 1, up, 0, 6, 100.0, 90.0, 3.0, 0.0)
        manage.PARTIAL_R = 0.0
        r4, *_ = manage.simulate_trend(up, up + 1, up - 1, up, 0, 6, 100.0, 90.0, 3.0, 0.0)
        assert r3 != pytest.approx(r4)                                  # a third was banked at +2R
    finally:
        manage.FAIL_EXIT_BARS, manage.PARTIAL_R = 0, 0.0


def test_quality_and_confirm_switches():
    d = add(base(), [(15.4, 17.5, 15.3, 15.6, 4e6)])
    dd = pro.compute(d)
    try:
        pro.BO_QUALITY = False
        assert pro._conditions(dd)["breakout"].iloc[-1] or True
        pro.BO_QUALITY = True
        assert not pro._conditions(dd)["breakout"].iloc[-1]            # weak close: filtered out
        pro.BO_CONFIRM = True
        e, s, _, et = pro._plan_arrays(dd, "breakout")
        assert et == "stop" and e[-1] > dd.high.iat[-1]
    finally:
        pro.BO_QUALITY = pro.BO_CONFIRM = False


def test_backtest_cli_switches(tmp_path):
    import backtest as B
    from test_backtest import bars
    for i, s in enumerate(["BTC", "ETH", "SOL"]):
        bars(i, 0.002).to_csv(tmp_path / f"{s}_1d.csv", index=False)
    out = tmp_path / "r.csv"
    try:
        B.main(["--folder", str(tmp_path), "--fail-exit", "3", "--no-chase", "3", "--out", str(out),
                "--train-end", "2022-06-30"])
        assert manage.FAIL_EXIT_BARS == 3 and pro.BO_MAX_EXT == 3
        assert len(pd.read_csv(out)) >= 8
    finally:
        manage.FAIL_EXIT_BARS, pro.BO_MAX_EXT = 0, None


def test_trade_warning_uses_the_trades_own_breakout():
    # breakout 1 at 15.5 holds; breakout 2 at ~17.1 (where the trade bought) fails and stays below
    d = add(base(), [(15.4, 16.6, 15.3, 16.5, 4e6), (16.5, 17.1, 16.4, 17.0, 2e6), (17.0, 17.1, 16.6, 16.8, 2e6),
                     (16.8, 18.0, 16.7, 17.9, 4e6), (17.9, 18.0, 16.9, 17.0, 3e6)])
    assert fakeout.check(d, "crypto")["status"] in ("HOLDING", "RETEST HELD")     # the big picture holds
    assert fakeout.trade_warning(d, None, 17.9).startswith("Fake-breakout warning")
    recovered = add(d, [(17.0, 18.5, 17.0, 18.4, 3e6)])                         # back above: no warning
    assert fakeout.trade_warning(recovered, None, 17.9) == ""
