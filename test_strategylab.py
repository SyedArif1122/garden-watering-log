"""v4.12 Strategy Lab tests.   python -m pytest -q tests/test_strategylab.py   (or run this file directly)

* no look-ahead: signals and finished trades don't change when future candles are removed
* the simulator: stop first when stop and T1 touch in one candle, a gap through the stop fills at the open,
  strategy exits are taken at the NEXT open, costs are paid
* random walks give no edge after costs
* quarter-Kelly sizing: zero for a losing record, capped at the user's risk
* the bundled real-data study still says what README / BACKTEST.md say
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import strategylab as L  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")


def _csv(name):
    return pd.read_csv(os.path.join(DATA, name))


def _walk(n=400, seed=0, vol=0.04):
    rng = np.random.default_rng(seed)
    c = 10 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    o = c * np.exp(rng.normal(0, vol / 3, n))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame(dict(date=pd.date_range("2024-01-01", periods=n), open=o, high=h, low=lo, close=c,
                             volume=1e6))


def test_no_lookahead_signals_and_trades():
    df, bench = _csv("PORTAL_long_1d.csv"), _csv("BTC_close_1d.csv")
    full = L.indicators(df, bench)
    cut = 330
    part = L.indicators(df.iloc[:cut], bench)
    mf, mp = L._masks(full, list(L.STRATEGIES)), L._masks(part, list(L.STRATEGIES))
    for k in L.STRATEGIES:
        assert (mf[k][:cut] == mp[k]).all(), k
    assert (full.regime.to_numpy()[:cut] == part.regime.to_numpy()).all()
    checked = 0
    for k in L.STRATEGIES:
        a = L.simulate(full, [k], "crypto")
        b = L.simulate(part, [k], "crypto")
        done = a[a.sig_i + 1 + a.bars < cut - 1]
        checked += len(done)
        pd.testing.assert_frame_equal(done.reset_index(drop=True), b.iloc[:len(done)].reset_index(drop=True),
                                      check_dtype=False)
    assert checked > 30


def _frame(rows):
    """Hand-made candles after a long flat warm-up; the last-but-k bar is forced to give a donchian signal."""
    n = 80
    base = pd.DataFrame(dict(date=pd.date_range("2025-01-01", periods=n), open=100.0, high=101.0, low=99.0,
                             close=100.0, volume=1e6))
    base.loc[n - 1 - len(rows):, ["open", "high", "low", "close"]] = np.nan
    for i, r in enumerate(rows):
        base.loc[n - len(rows) + i, ["open", "high", "low", "close"]] = r
    sig = n - len(rows) - 1
    base.loc[sig, ["open", "high", "low", "close"]] = (100.0, 103.0, 100.0, 102.5)
    return base, sig


def _one(rows, key="donchian"):
    df, sig = _frame(rows)
    x = L.indicators(df)
    masks = {k: np.zeros(len(x), bool) for k in L.STRATEGIES}
    masks[key][sig] = True
    return x, L.simulate(x, [key], "crypto", masks)


def test_stop_first_when_both_touch():
    # fill ~102.7; donchian stop 2 ATR below; next candle touches far below the stop AND far above T1
    x, tr = _one([(102.5, 140.0, 50.0, 100.0), (100, 101, 99, 100)])
    assert len(tr) == 1 and tr.exit.iat[0] == "stop" and tr.r.iat[0] < -0.9


def test_gap_through_stop_fills_at_open():
    x, tr = _one([(102.5, 103.0, 101.0, 102.0), (60.0, 61.0, 59.0, 60.0), (60, 61, 59, 60)])
    fill = tr.fill.iat[0]
    expect = 60.0 * (1 - L.SLIP["crypto"]) / fill * (1 - L.FEE["crypto"]) ** 2 - 1
    assert tr.exit.iat[0] == "stop" and abs(tr.ret.iat[0] / 100 - expect) < 1e-9


def test_strategy_exit_at_next_open_and_costs():
    # the zscore strategy exits on a close above the 20-day mean: the price used must be the NEXT candle's open
    x, tr = _one([(102.5, 103.0, 102.0, 102.8), (102.9, 103.0, 102.0, 102.5), (90.0, 120.0, 89.0, 95.0)],
                 key="zscore")
    assert tr.exit.iat[0] == "strategy exit"
    j = x.index[x.date == tr.date.iat[0]][0]
    o = x.open.iat[j + tr.bars.iat[0] - 1]
    expect = o * (1 - L.SLIP["crypto"]) / tr.fill.iat[0] * (1 - L.FEE["crypto"]) ** 2 - 1
    assert abs(tr.ret.iat[0] / 100 - expect) < 1e-9
    # a flat round trip loses the costs
    assert L._ret(100.0, 100.0, L.FEE["crypto"]) < 0


def test_random_walks_have_no_edge():
    rs = []
    for seed in range(25):
        x = L.indicators(_walk(seed=seed))
        tr = L.simulate(x, list(dict.fromkeys(sum(L.ROUTE.values(), []))), "crypto", L.routed_masks(x))
        if len(tr):
            rs.extend(tr.r.tolist())
    assert len(rs) > 300
    assert np.mean(rs) < 0.05, np.mean(rs)


def test_kelly():
    lose = pd.DataFrame(dict(r=[-1, -1, 0.5, -1, 0.4, -1] * 3))
    assert L.kelly_risk(lose, 1.0)[0] == 0.0
    win = pd.DataFrame(dict(r=[2, -1, 2, -1, 2, 2, -1, 2] * 5))
    risk, why = L.kelly_risk(win, 1.0)
    assert risk == 1.0 and "Kelly" in why
    assert L.kelly_risk(win.head(2), 1.0)[0] == 0.0          # too few
    small = L.kelly_risk(win.head(4), 5.0)[0]
    assert 0 < small < L.kelly_risk(win, 5.0)[0]             # few cases shrink the size


def test_lab_on_real_data():
    lab = L.run(_csv("PORTAL_long_1d.csv"), "PORTAL", "crypto", _csv("BTC_close_1d.csv"), 1000, 1.0)
    keys = set(lab.table.key)
    assert set(L.STRATEGIES) | {L.ADAPTIVE, L.ADAPTIVE_A} == keys
    assert lab.regime in ("TREND UP", "RANGE", "TREND DOWN") and lab.grade in "AB"
    assert {"state", "entry", "stop", "risk_pct", "fits_regime", "exit"} <= set(lab.now.columns)
    assert (lab.now.stop < lab.now.entry).all()
    assert (lab.now.risk_pct <= 1.0 + 1e-9).all()
    c = L.consensus(lab)
    assert c["edge_buy"] <= c["buy"]
    assert "Strategy Lab" in L.report(lab)
    # too short: a clear note, no crash
    short = L.run(_csv("JVDC_1d.csv"), "JVDC", "psx")
    assert short.table.empty and short.notes


def test_documented_study_result():
    """README / BACKTEST.md v4.12: the regime router on grade A days won on all 3 coins; grade B days did not."""
    t = L.study_table(L.study(ROOT)).set_index("strategy")
    a = t.loc[L.NAMES[L.ADAPTIVE_A]]
    assert a.trades >= 35 and a.avg_r > 0.1 and a.coins_positive == "3/3" and a.oos_r > 0
    assert t.loc[L.NAMES[L.ADAPTIVE]].b_r < 0


def test_cli(capsys):
    L.main(["--csv", os.path.join(DATA, "XAI_1d.csv"), "--bench", os.path.join(DATA, "BTC_close_1d.csv")])
    assert "Strategy Lab" in capsys.readouterr().out


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
