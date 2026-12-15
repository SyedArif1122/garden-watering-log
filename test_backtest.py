"""Tests for the realistic walk-forward back-test (v4.5) and the trend-ride exit. Offline.

    python -m pytest tests/test_backtest.py -q
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import backtest as B  # noqa: E402
import manage  # noqa: E402


def bars(seed=0, drift=0.0015, n=700, vol=0.03, start="2021-01-01"):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(drift, vol, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, .01, n)))
    lo = np.minimum(o, c) * (1 - abs(rng.normal(0, .01, n)))
    return pd.DataFrame(dict(date=pd.date_range(start, periods=n), open=o, high=h, low=lo, close=c,
                             volume=rng.lognormal(16, .3, n)))


def universe(change_after=None):
    uni = {}
    for i, s in enumerate(["BTC", "ETH", "SOL", "ADA", "XRP"]):
        d = bars(i, 0.002 if i % 2 == 0 else 0.0005)
        if change_after is not None:                       # scramble everything AFTER the cut-off
            m = d.date > pd.Timestamp(change_after)
            rng = np.random.default_rng(99 + i)
            f = np.cumprod(1 + rng.normal(-0.003, 0.05, m.sum()))
            for c in ("open", "high", "low", "close"):
                d.loc[m, c] = d.loc[m, c].to_numpy() * f
            d.loc[m, "high"] = d.loc[m, ["open", "high", "low", "close"]].max(axis=1)
            d.loc[m, "low"] = d.loc[m, ["open", "high", "low", "close"]].min(axis=1)
        uni[s] = dict(daily=d, hourly=None)
    return uni


@pytest.fixture(scope="module")
def prepared():
    return B.prepare(universe(), "BTC", "crypto", "trail")


def test_no_look_ahead(prepared):
    """Decisions before a date must not change when prices AFTER it change."""
    cut = "2022-06-30"
    a, _ = prepared
    b, _ = B.prepare(universe(change_after=cut), "BTC", "crypto", "trail")
    key = ["sym", "key", "sig_date"]
    # only trades that also FINISHED before the cut-off can be compared outcome-for-outcome
    a1 = a[(a.sig_date <= pd.Timestamp(cut)) & (a.exit_date <= pd.Timestamp(cut))].set_index(key).sort_index()
    b1 = b.set_index(key).reindex(a1.index)
    assert len(a1) > 10
    assert (a1.verdict == b1.verdict).all()
    assert np.allclose(a1.conviction, b1.conviction)
    assert np.allclose(a1.r_stat, b1.r_stat)
    # and every signal decided before the cut-off has the same verdict, even if its trade ran past it
    a2 = a[a.sig_date <= pd.Timestamp(cut) - pd.Timedelta(days=1)].set_index(key).sort_index()
    b2 = b.set_index(key).reindex(a2.index)
    assert (a2.verdict == b2.verdict).all()


def test_portfolio_rules(prepared):
    scored, closes = prepared
    res = B.portfolio(scored, closes, B.Policy("t", ("ANY",), "trail", max_open=2))
    e = res["equity"]
    assert e.equity.iloc[0] == pytest.approx(B.START_EQUITY, rel=0.02)
    assert e.open.max() <= 2 and (e.equity > 0).all()
    m = res["metrics"]
    assert m["trades"] > 0 and m["max_dd_pct"] <= 0 and np.isfinite(m["sharpe"])


def test_hourly_decides_stop_or_target():
    """Daily candle touches both: the hourly path knows the target came first."""
    o, h, l, c = (np.array([100.0, 100.0]) for _ in range(4))
    h = np.array([100.5, 112.0])
    l = np.array([99.5, 93.0])
    c = np.array([100.0, 101.0])
    days = pd.to_datetime(["2024-01-01", "2024-01-02"]).to_numpy()
    hours = {days[1]: np.array([[100, 101, 99.5, 100.5], [100.5, 112, 100, 111], [111, 111, 93, 101]], float)}
    hourly = B.path(o, h, l, c, days, hours, 0, 100.0, 95.0, 110.0, 5, 3.0, 0.001, 0.0, False)
    daily = B.path(o, h, l, c, days, {}, 0, 100.0, 95.0, 110.0, 5, 3.0, 0.001, 0.0, False)
    assert hourly["outcome"] == "target" and hourly["r"] > 1.9
    assert daily["outcome"] == "stop" and daily["r"] < -0.9


def test_trend_ride_exit():
    # up 3R on closes, then falls: stop trails up and the trade keeps most of the gain
    c = np.array([100, 104, 108, 115, 112, 104, 96], float)
    o = np.r_[100, c[:-1]]
    h, l = c + 1, c - 1
    l[-2] = 103
    r, out, k, mfe = manage.simulate_trend(o, h, l, c, 0, len(c), 100.0, 95.0, 2.0, 0.001)
    assert out == "target" and r > 1.5 and k < len(c) - 1          # 115 - 3*2 = 109 trail, exits ~109
    r2, out2, *_ = manage.simulate_trend(o, h, np.minimum(l, 94), c, 0, len(c), 100.0, 95.0, 2.0, 0.001)
    assert out2 == "stop" and r2 < -0.9
    a = manage.advise(100, 95, 107.5, pd.DataFrame(dict(open=c[:4], high=h[:4], low=l[:4], close=c[:4])),
                      atr=2.0, mode="trend")
    assert a["new_stop"] == pytest.approx(109.0) and a["urgency"] == "update"


def test_slippage_and_costs_lower_results():
    d = bars(3)
    import edge
    import pro
    dd = pro.compute(d)
    cond = pro._conditions(dd)["trend50"]
    with_slip = edge.trades(dd, "trend50", cond, 0.001, 15, exit_mode="trend")
    no_slip = edge.trades(dd, "trend50", cond, 0.0, 15, exit_mode="trend", slip=False)
    assert len(with_slip) and with_slip.r.mean() < no_slip.r.mean()


def test_folder_loader(tmp_path):
    bars(1).to_csv(tmp_path / "AAA_1d.csv", index=False)
    bars(2).to_parquet(tmp_path / "BBB_1d.parquet")
    u = B.load_folder(str(tmp_path))
    assert set(u) == {"AAA", "BBB"} and u["AAA"]["hourly"] is None


def test_each_setup_keeps_its_own_stop_rule():
    """Regression (v4.6 bug caught in testing): switches must not change other setups' stops."""
    import pro
    d = pro.compute(bars(5))
    stops = {k: pro._plan_arrays(d, k)[1][-50:] for k in pro._conditions(d)}
    e, s_, _, et = pro._plan_arrays(d, "trend50")
    assert et == "close" and np.allclose((e - s_)[-50:], 2.5 * d.atr.to_numpy()[-50:])
    rev = stops.pop("reversal")
    assert all(not np.allclose(v, rev, equal_nan=True) for v in stops.values())
    for flag in ("BO_QUALITY", "BO_CONFIRM"):
        old = getattr(pro, flag)
        setattr(pro, flag, True)
        try:
            for k in ("pullback", "squeeze", "momentum", "ichimoku", "meanrev", "reversal"):
                assert np.allclose(pro._plan_arrays(d, k)[1][-50:], (stops | {"reversal": rev})[k], equal_nan=True)
        finally:
            setattr(pro, flag, old)
