"""v4.14 low-price desk (penny.py): costs, bands, traps, PSX rounding and sizing, the coin study, the CLI.

Run:  python -m pytest tests/test_penny.py   (or python tests/test_penny.py)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np
import pandas as pd

import penny
import psxguard
import tickets
from test_psxguard import anl, calm

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BTC = pd.read_csv(os.path.join(DATA, "BTC_close_1d.csv"))


def penny_share(seed=0, n=260):
    """A liquid Rs 6 share (about Rs 20 million a day) with 2.5% daily moves, prices on the Rs 0.01 grid."""
    d = calm(n, vol=0.025, seed=seed, price=6.0, shares=3_000_000)
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].round(2)
    d["high"], d["low"] = d[["open", "high", "close"]].max(axis=1), d[["open", "low", "close"]].min(axis=1)
    return d


def anl_long(end="2026-12-09"):
    """The real ANL candles with 70 quiet candles in front, so the desk has enough history (it needs 75)."""
    real = anl(end)
    rng = np.random.default_rng(5)
    n = 70
    c = (9.1 + np.cumsum(rng.normal(0, 0.03, n))).round(2)
    pre = pd.DataFrame(dict(date=pd.bdate_range(end=real.date.iloc[0] - pd.Timedelta(days=1), periods=n),
                            open=c, high=(c + 0.08).round(2), low=(c - 0.08).round(2), close=c,
                            volume=rng.integers(120_000, 260_000, n)))
    return pd.concat([pre, real], ignore_index=True)


def test_cost_grows_as_the_price_falls():
    assert abs(penny.cost_pct(1.50, "psx") - (0.4 + 2 * 0.01 / 1.5 * 100)) < 1e-9      # 1.73%
    assert penny.cost_pct(1.00, "psx") > 2.3 and penny.cost_pct(150.0, "psx") < 0.45
    assert abs(penny.cost_pct(0.5, "crypto", tick=0.0001) - (0.2 + 2 * 0.02)) < 1e-9
    assert abs(penny.cost_pct(0.01, "crypto") - 0.24) < 1e-9                           # tick unknown: 0.02% a side


def test_not_enough_history_is_no_data():
    v = penny.evaluate(anl(), "ANL", "psx")
    assert v["action"] == "NO DATA" and "75" in v["reasons"][0]


def test_anl_lock_day_is_avoid():
    v = penny.evaluate(anl_long("2026-12-09"), "ANL", "psx", 200_000, 1.0)
    assert v["action"] == "AVOID" and not v["orders"] and v["units"] == 0
    assert any("upper lock" in r for r in v["reasons"])
    assert v["lock"] == (9.05, 11.05)                                # tomorrow's limits from the 10.05 close
    checks = {name: ok for name, ok, _ in v["checks"]}
    assert checks["Price in your band"] and not checks["No trap today"]
    for end in ("2026-12-10", "2026-12-11", "2026-12-15"):           # after the lock: failed breakout, no ticket
        assert penny.evaluate(anl_long(end), "ANL", "psx", 200_000, 1.0)["action"] in ("AVOID", "WAIT"), end


def test_band_and_liquidity_floor():
    d = anl_long("2026-12-04")
    assert penny.evaluate(d, "ANL", "psx", lo=1, hi=2)["action"] == "OUT OF BAND"
    v = penny.evaluate(d, "ANL", "psx", min_typical=5_000_000)
    assert v["action"] == "AVOID" and any("normal day" in r for r in v["reasons"])


def test_psx_ticket_is_rounded_sized_and_capped():
    seen = 0
    for seed, n in ((0, 140), (0, 232), (3, 180), (3, 208)):
        v = penny.evaluate(penny_share(seed).iloc[:n].reset_index(drop=True), "TEST", "psx", 200_000, 1.0)
        assert v["action"] in ("BUY", "BUY SMALL"), (seed, n, v["action"], v["reasons"])
        seen += 1
        for k in ("stop", "t1", "t2", "entry_max"):
            if np.isfinite(v[k]):
                assert abs(v[k] * 100 - round(v[k] * 100)) < 1e-6, (k, v[k])          # on the Rs 0.01 grid
        assert v["units"] == int(v["units"]) and v["units"] > 0                        # whole shares
        assert v["stop"] < v["price"] < v["entry_max"] < v["lock"][1]                  # never a buy at the lock
        assert v["money"] <= v["max_order"] + 1e-6 and v["money"] <= 200_000 * 0.25 * 1.01
        assert v["risk_money"] <= 200_000 * 0.01 * 1.02
        assert all(ok for _, ok, _ in v["checks"])
        txt = penny.text(v)
        assert "LIMIT BUY" in txt and "STOP-LOSS" in txt and "Never a market order" in txt
        assert "lower-lock" in txt
    assert seen == 4


def test_size_is_cut_to_two_percent_of_a_normal_day():
    d = penny_share(0).iloc[:140].reset_index(drop=True)
    d["volume"] = d.volume / 40                                      # now about Rs 0.6 million a day
    v = penny.evaluate(d, "TEST", "psx", 5_000_000, 2.0, min_typical=300_000)
    assert v["action"] in ("BUY", "BUY SMALL")
    assert v["money"] <= v["max_order"] + 1e-6 and abs(v["max_order"] - 0.02 * v["typical_value"]) < 1e-6
    assert any("Size cut" in w for w in v["warnings"])


def test_costs_can_veto_a_ticket():
    """The same share at one tenth of the price (Rs 0.6-0.8): one Rs 0.01 step is over 1%, the costs eat the move."""
    d = penny_share(0).iloc[:140].reset_index(drop=True)
    for c in ("open", "high", "low", "close"):
        d[c] = (d[c] / 10).round(2)
    d["volume"] = d.volume * 10
    v = penny.evaluate(d, "TEST", "psx", 200_000, 1.0, lo=0.1, hi=2)
    assert v["cost_pct"] > 2.5
    assert v["action"] in ("WAIT", "AVOID") and v["units"] == 0


def test_crypto_trap_allows_only_dip_buys_at_half_size():
    portal = pd.read_csv(os.path.join(DATA, "PORTAL_long_1d.csv"))
    v = penny.evaluate(portal, "PORTAL", "crypto", 1000, 1.0, BTC, min_typical=0)
    assert v["action"] == "BUY SMALL" and v["ticket"].key in tickets.DIP_KEYS
    assert "dip-buy" in dict((n, d) for n, _, d in v["checks"])["No trap today"]
    xai = pd.read_csv(os.path.join(DATA, "XAI_1d.csv"))
    v = penny.evaluate(xai, "XAI", "crypto", 1000, 1.0, BTC)        # about $0.2 million on a normal day
    assert v["action"] == "AVOID" and any("normal day" in r for r in v["reasons"])
    # with the filter on, no trend / breakout ticket is ever made on a trap candle
    ctx = tickets.context(portal, "PORTAL", "crypto", BTC, min_value=0.0, trap_filter=True)
    trap = ctx.traps.trap.to_numpy(bool)
    for k, m in ctx.masks.items():
        if k not in tickets.DIP_KEYS:
            assert not (m & trap).any(), k


def test_default_crypto_tickets_are_unchanged():
    """penny.py must not change the v4.13 tickets: the filter is off for crypto unless asked for."""
    portal = pd.read_csv(os.path.join(DATA, "PORTAL_long_1d.csv"))
    a = tickets.context(portal, "PORTAL", "crypto", BTC)
    assert a.traps is None
    import strategylab as L
    plain = L._masks(a.x, list(L.STRATEGIES))
    assert all((a.masks[k] == plain[k]).all() for k in plain)


def test_study_on_the_bundled_coins():
    tr = penny.study(ROOT)
    desk = penny.study_desk(ROOT)
    t = penny.study_table(tr, desk).set_index("tickets")
    assert t.loc["All v4.13 tickets", "trades"] == 38
    blocked = t.loc["Blocked by the desk (trend tool at a trap)"]
    kept = t.loc["Kept by the desk"]
    assert blocked.trades == 24 and blocked.avg_r < 0 and blocked.won < 50
    assert kept.trades == 14 and kept.avg_r > 0.4 and kept.won > 80
    re = t.loc["Desk rule re-simulated (trap filter on)"]
    assert re.trades == 15 and re.avg_r > 0.4 and re.coins_positive == "3/3"


def test_candidates_in_the_band():
    scr = pd.DataFrame(dict(price=[1.5, 1.9, 9.4, 150.0, 1.2], volume_avg_30d=[5e6, 1e5, 2e5, 4e5, 9e6]),
                       index=["AAA", "BBB", "ANL", "LUCK", "CCC"])
    assert penny.psx_candidates(scr, 1, 2) == ["CCC", "AAA", "BBB"]          # most traded first
    board = pd.DataFrame(dict(current=[2.4]), index=["AAA"])                  # live price moved out of the band
    assert penny.psx_candidates(scr, 1, 2, board) == ["CCC", "BBB"]
    assert penny.psx_candidates(pd.DataFrame(), 1, 2) == []
    tk = pd.DataFrame(dict(openPrice=[0.010, 0.5, 60000.0], highPrice=[0.012, 0.56, 61000.0],
                           lowPrice=[0.009, 0.48, 59000.0], lastPrice=[0.011, 0.52, 60500.0],
                           quoteVolume=[9e6, 8e6, 9e9]), index=["AAA", "BBB", "BTC"])
    assert set(penny.crypto_candidates(tk, None, 0, 1)) == {"AAA", "BBB"}
    assert penny.crypto_candidates(tk, None, 0, 0.05) == ["AAA"]


def test_scan_table_and_cli(capsys=None):
    frames = {"GOOD": penny_share(0).iloc[:140].reset_index(drop=True), "ANL": anl_long("2026-12-09")}

    def fetch(sym):
        if sym == "BAD":
            raise ValueError("no such symbol")
        return frames[sym]
    vs = penny.scan(["ANL", "BAD", "GOOD"], fetch, "psx", 200_000, 1.0, workers=1)
    assert [v["symbol"] for v in vs] == ["GOOD", "ANL", "BAD"]                # BUY first, AVOID, NO DATA
    assert [v["action"] for v in vs][1:] == ["AVOID", "NO DATA"]
    tb = penny.table(vs)
    assert list(tb.symbol) == ["GOOD", "ANL", "BAD"] and tb.units.iloc[0] > 0 and tb.units.iloc[1] == 0
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        penny.main(["--csv", os.path.join(DATA, "ANL_1d.csv"), "--market", "psx", "--symbol", "ANL"])
        penny.main(["--study"])
    out = buf.getvalue()
    assert "ANL · NO DATA" in out and "Blocked by the desk" in out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
