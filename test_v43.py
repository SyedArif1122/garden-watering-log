"""Offline tests for v4.3: all-market Binance (bStocks, gold, high movers), Pro signals (edge.py),
the signal journal and the PSX pro tools. No network.

    python -m pytest tests/test_v43.py -q
"""
import os
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402
import edge  # noqa: E402
import journal  # noqa: E402
import markets  # noqa: E402
import psx_pro  # noqa: E402


def bars(seed=0, drift=0.001, n=700, vol=0.02, start="2024-11-01"):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(drift, vol, n))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, .008, n)))
    lo = np.minimum(o, c) * (1 - abs(rng.normal(0, .008, n)))
    return pd.DataFrame(dict(date=pd.date_range(start, periods=n), open=o, high=h, low=lo, close=c,
                             volume=rng.lognormal(14, .3, n)))


# ------------------------------------------------------------------------------------------- markets
def test_classify_and_underlying():
    assert markets.classify("NVDAB") == markets.STOCK
    assert markets.classify("PAXG") == markets.GOLD
    assert markets.classify("BTC") == markets.CRYPTO
    assert markets.classify("NEWXB", tags=["Tokenized Securities"]) == markets.STOCK
    assert markets.classify("ARB") == markets.CRYPTO              # ends in B but is a coin
    assert markets.underlying("GOOGLB") == "GOOGL" and markets.underlying("MUB") == "MU"


def test_us_session():
    sat = datetime(2026, 12, 12, 16, 0, tzinfo=timezone.utc)
    assert markets.us_session(sat)["state"] == "CLOSED"
    winter_open = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)          # 10:00 EST
    assert markets.us_session(winter_open)["state"] == "OPEN"
    summer_pre = datetime(2026, 7, 14, 13, 0, tzinfo=timezone.utc)            # 09:00 EDT
    assert markets.us_session(summer_pre)["state"] == "PRE-MARKET"
    summer_open = datetime(2026, 7, 14, 13, 45, tzinfo=timezone.utc)          # 09:45 EDT
    assert markets.us_session(summer_open)["state"] == "OPEN"


def _tickers():
    return pd.DataFrame({
        "openPrice": [100, 0.001, 0.5, 2.0, 50, 3000],
        "highPrice": [104, 0.0013, 0.6, 2.05, 52, 3030],
        "lowPrice": [98, 0.0009, 0.45, 1.98, 49, 2990],
        "lastPrice": [103, 0.0012, 0.55, 2.01, 51, 3010],
        "quoteVolume": [5e8, 3e7, 2e7, 1e7, 1e6, 4e7]},
        index=["SOL", "TINY", "MID", "FLAT", "THIN", "PAXG"])


def test_movers_rank_and_filters():
    cat = pd.DataFrame({"tick": [0.01, 0.0001, 0.0001, 0.0001, 0.01, 0.01],
                        "cls": [markets.CRYPTO] * 5 + [markets.GOLD]},
                       index=["SOL", "TINY", "MID", "FLAT", "THIN", "PAXG"])
    mv = markets.movers(_tickers(), cat)
    assert "THIN" not in mv.index                      # under the volume floor
    assert "TINY" not in mv.index                      # one tick = 8% of the price: too coarse
    assert "PAXG" not in mv.index                      # gold not asked for
    assert list(mv.index[:1]) == ["MID"]               # biggest usable move first
    assert mv.usable_pct.is_monotonic_decreasing
    cheap = markets.movers(_tickers(), cat, max_price=1.0)
    assert set(cheap.index) <= {"MID"}
    assert "PAXG" in markets.movers(_tickers(), cat, classes=markets.CLASSES).index


def test_low_price_is_not_more_profit():
    txt = markets.profit_example(100, 5, 0.001, 60000)
    a, b = [p.split("→ ")[1].split(" USDT")[0] for p in txt.split(";")[:2]]
    assert a == b


def test_catalog_class_lists(monkeypatch):
    cat = pd.DataFrame({"symbol": ["BTCUSDT", "NVDABUSDT", "PAXGUSDT", "DOGEUSDT", "USDCUSDT", "SPYBUSDT"],
                        "tick": 0.01, "quote_vol": [1e9, 5e6, 3e6, 9e8, 9e9, 50_000],
                        "cls": [markets.CRYPTO, markets.STOCK, markets.GOLD, markets.CRYPTO, markets.CRYPTO,
                                markets.STOCK], "tags": [[]] * 6},
                       index=["BTC", "NVDAB", "PAXG", "DOGE", "USDC", "SPYB"])
    monkeypatch.setattr(data, "binance_catalog", lambda: cat)
    assert data.binance_spot_usdt() == ["BTC"]                        # coins only; meme + stable dropped
    assert data.crypto_universe("BSTOCKS") == ["NVDAB"]               # SPYB too thin today
    assert data.crypto_universe("GOLD") == ["PAXG"]
    assert set(data.crypto_universe("EVERYTHING")) == {"BTC", "NVDAB", "PAXG"}


def test_universe_falls_back_offline(monkeypatch):
    def boom():
        raise RuntimeError("offline")
    monkeypatch.setattr(data, "binance_catalog", boom)
    assert "NVDAB" in data.crypto_universe("BSTOCKS") and "SOXLB" not in data.crypto_universe("BSTOCKS")
    assert data.crypto_universe("GOLD") == ["PAXG", "XAUT"]
    assert data.crypto_universe("BINANCE_ALL") == data.CRYPTO_UNIVERSE


# ------------------------------------------------------------------------------------------- edge
def test_wilson_and_blend():
    lo, hi = edge.wilson(30, 50)
    assert 45 < lo < 60 < hi < 75
    own = dict(n=4, avg_r=1.0, win=100.0)
    pool = dict(n=400, avg_r=0.0, win=40.0)
    b = edge.blend(own, pool)
    assert 0 < b["avg_r"] < 0.2 and b["eff_n"] > 4          # 4 lucky trades are mostly shrunk away
    b2 = edge.blend(dict(n=200, avg_r=0.5, win=60.0), pool)
    assert b2["avg_r"] > 0.4                                 # many own cases: own result dominates


def test_regime():
    up = bars(1, 0.004, 300, 0.01)
    dn = bars(2, -0.004, 300, 0.01)
    assert edge.regime_now(up)["label"] == "RISK-ON"
    assert edge.regime_now(dn)["label"] == "RISK-OFF"
    assert edge.regime_now(None)["label"] == "UNKNOWN"


def test_trades_enter_next_bar_and_split():
    d = __import__("pro").compute(bars(3))
    cond = pd.Series(False, index=d.index)
    cond.iloc[[100, 300, 600]] = True
    tr = edge.trades(d, "momentum", cond, 0.0015, 10)
    assert len(tr) >= 1 and set(tr.i) <= {100, 300, 600}
    assert tr.oos.tolist() == [i >= int(len(d) * edge.OOS_SPLIT) for i in tr.i]


def test_random_walks_give_no_pro_buy():
    """PSX 7-gate system: random prices have no tested edge, so the gates never say PRO BUY."""
    bench = bars(0, 0.0005)
    sigs = [edge.evaluate(bars(i, 0.0), f"R{i}", "PSX", "psx", 0.002, bench) for i in range(1, 11)]
    df = edge.rank(sigs)
    assert len(df) == 10 and (df.verdict == "PRO BUY").sum() == 0
    assert df.conviction.between(0, 100).all()


def test_trend_system_needs_risk_on():
    """Crypto trend system (v4.5): never a PRO BUY in a risk-off market, never a mean-reversion buy."""
    down = bars(0, -0.004, 700, 0.01)
    sigs = [edge.evaluate(bars(i, 0.002), f"C{i}", markets.CRYPTO, "crypto", 0.0015, down) for i in range(1, 11)]
    df = edge.rank(sigs)
    assert (df.verdict == "PRO BUY").sum() == 0 and (df.regime == "RISK-OFF").all()
    up = bars(0, 0.004, 700, 0.01)
    df2 = edge.rank([edge.evaluate(bars(i, 0.002), f"C{i}", markets.CRYPTO, "crypto", 0.0015, up)
                     for i in range(1, 11)])
    assert (df2.key[df2.verdict == "PRO BUY"] != "meanrev").all()
    for s_ in df2._obj:
        assert s_.system == "trend" and [g[0] for g in s_.gates] == ["Setup active", "Market risk-on", "Liquid"]
        if s_.verdict == "PRO BUY":
            assert "Trend ride" in s_.exit_rule and s_.hold == 60


def _crafted(**kw):
    s = edge.Signal(symbol="X", cls=markets.CRYPTO, market="crypto", date="2026-12-10", price=10, chg=1)
    s.setup, s.key, s.status = "20-bar breakout on volume", "breakout", "ACTIVE"
    s.entry, s.stop, s.t1, s.t2, s.rr1, s.risk_pct = 10.1, 9.5, 11.0, 11.6, 1.6, 6.0
    s.own, s.own_oos = dict(n=40, avg_r=0.45, win=58.0, payoff=1.6), dict(n=12, avg_r=0.35, win=55.0)
    s.regime, s.regime_label = 1, "RISK-ON"
    s.tf = [("4h", 1), ("Daily", 1), ("Weekly", 1)]
    s.vol_checks = [("a", True), ("b", True), ("c", False)]
    s.turnover, s.rsi, s.ext_atr, s.rs = 5e7, 60, 1.0, 12
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_all_gates_make_a_pro_buy():
    s = edge.score(_crafted(), rs_pct=85)
    assert all(ok for _, ok, _ in s.gates), s.gates
    assert s.verdict == "PRO BUY" and s.conviction >= edge.PRO_BUY and s.grade in ("A", "A+")
    assert s.win_lo < 58 < s.win_hi


@pytest.mark.parametrize("change,gate", [
    (dict(regime=-1, regime_label="RISK-OFF"), "Market not risk-off"),
    (dict(own_oos=dict(n=12, avg_r=-0.2, win=30.0)), "Holds out of sample"),
    (dict(tf=[("4h", -1), ("Daily", 1), ("Weekly", 1)]), "Trends agree"),
    (dict(rr1=0.4), "Payoff"),
    (dict(own=dict(n=40, avg_r=0.2, win=70.0, payoff=0.5)), "Payoff"),
    (dict(turnover=1e5), "Liquid"),
    (dict(own=dict(n=40, avg_r=-0.1, win=35.0)), "Tested edge"),
])
def test_one_failed_gate_blocks_pro_buy(change, gate):
    s = edge.score(_crafted(**change), rs_pct=85)
    failed = [n for n, ok, _ in s.gates if not ok]
    assert gate in failed and s.verdict != "PRO BUY"


def test_penalties_and_position_size():
    s = edge.score(_crafted(rsi=80, ext_atr=3.5), rs_pct=85)
    assert len(s.penalties) == 2
    base = edge.score(_crafted(), rs_pct=85).conviction
    assert s.conviction == pytest.approx(base - 16)
    p = edge.position_size(10_000, 1.0, 10.0, 9.0)
    assert p["risk"] == pytest.approx(100) and p["qty"] == pytest.approx(100)
    assert edge.position_size(10_000, 5.0, 10.0, 9.9, max_pos_pct=25)["cost"] == pytest.approx(2500)


# ------------------------------------------------------------------------------------------- journal
def _rec(**kw):
    r = dict(symbol="SOL", cls="Crypto", market="crypto", verdict="PRO BUY", grade="A", conviction=72,
             setup="x", key="pullback", date="2026-12-01", entry=100.0, stop=95.0, t1=107.5, t2=112.5, hold=10)
    r.update(kw)
    return r


def _after(rows):
    return pd.DataFrame([dict(date=pd.Timestamp("2026-12-01") + pd.Timedelta(days=i + 1), open=o, high=h,
                              low=lo, close=c) for i, (o, h, lo, c) in enumerate(rows)])


def test_journal_resolution_rules():
    # T1 hit, then the rest trails: still running while the hold period lasts, half already banked
    running = journal.resolve_one(_rec(t1=105.0), _after([(99, 101, 98, 100.5), (101, 106, 100, 105)]))
    assert running["status"] == "FILLED"
    # T1 hit, then it fades: the raised stop exits the rest in profit
    win = journal.resolve_one(_rec(t1=105.0), _after([(99, 101, 98, 100.5), (101, 106, 100, 105.5),
                                                      (105, 105.5, 99, 100)]))
    assert win["status"] == "CLOSED" and win["outcome"] == "target" and win["r"] > 0.4
    loss = journal.resolve_one(_rec(), _after([(99, 101, 98, 100.5), (100, 101, 94, 95)]))
    assert loss["outcome"] == "stop" and loss["r"] < -0.95
    both = journal.resolve_one(_rec(), _after([(100.5, 109, 94, 100)]))       # same candle: worst case
    assert both["outcome"] == "stop"
    exp = journal.resolve_one(_rec(), _after([(97, 99, 96, 98)] * 3))
    assert exp["status"] == "EXPIRED" and exp["r"] == 0
    # v4.7: next-open setups (breakout / trend50) are filled at the open even after a gap down
    gap = journal.resolve_one(_rec(key="breakout"), _after([(97, 99, 94, 95)]))
    assert gap["filled_on"] and gap["fill_px"] < 98 and gap["outcome"] == "stop"


def test_pump_then_fade_keeps_the_profit():
    """The PORTAL case: +24% spike that misses a far T1, then falls back below the entry.
    Old fixed exit: full loss. Managed exit: the profit lock sells the rest in profit."""
    import manage
    rows = [(99, 101, 98, 100.5), (101, 124, 100, 110), (109, 110, 95, 96), (96, 97, 94, 95)]
    after = _after(rows)
    o, h, l, c = (after[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    r, res, k, mfe = manage.simulate(o, h, l, c, 0, len(after), 100.0, 95.0, 130.0, 10, 4.0, 0.0015)
    assert mfe > 4.5 and r > 1.5 and res == "lock" and k == 2           # out at the next open, ~+9%
    rec = journal.resolve_one(_rec(t1=130.0, atr=4.0), after)
    assert rec["status"] == "CLOSED" and rec["r"] > 1.5 and rec["best_pct"] > 23
    # the same path with the OLD fixed rule: stop hit = -1R
    fixed_loss = min(l[1:]) <= 95.0 and max(h) < 130.0
    assert fixed_loss


def test_live_advice():
    import manage
    bars_ = _after([(100, 101, 99, 100.5), (101, 124, 100, 118)]).assign(volume=1.0)
    a = manage.advise(100.0, 95.0, 130.0, bars_, atr=4.0)
    assert a["urgency"] == "act" and any("PUMP" in x for x in a["actions"])
    assert a["new_stop"] >= 112 - 1e-9                                  # never give back over half of +24%
    calm = manage.advise(100.0, 95.0, 107.0, _after([(100, 102, 99, 101)]), atr=4.0)
    assert calm["urgency"] == "hold" and calm["new_stop"] == 95.0
    faded = manage.advise(100.0, 95.0, 130.0, _after([(100, 124, 99, 123), (123, 123, 104, 105)]), atr=4.0)
    assert faded["urgency"] == "act"                                    # below the lock level: sell now
    assert manage.realistic_t1_r([0.2] * 5) == manage.T1_DEFAULT_R
    assert manage.realistic_t1_r(list(np.linspace(0, 3, 50))) == pytest.approx(1.2, abs=0.05)


def test_journal_record_dedupe_and_scorecard(tmp_path):
    p = str(tmp_path / "s.json")
    t = pd.DataFrame([_rec(), _rec(symbol="ETH"), _rec(symbol="ADA", verdict="NO TRADE")])
    assert journal.record(t, "crypto", path=p) == 2
    assert journal.record(t, "crypto", path=p) == 0                 # same candle date: stored once
    rows = journal.load(p)
    for r, res in zip(rows, ("target", "stop")):
        r.update(status="CLOSED", outcome=res, r=1.4 if res == "target" else -1.0)
    journal.save(rows, p)
    sc = journal.scorecard(journal.frame(p))
    assert sc.signals.sum() == 2 and sc.hit_pct.iloc[0] == 50 and sc.judge.iloc[0] == "too few to judge"
    assert journal.summary(journal.frame(p))["closed"] == 2


# ------------------------------------------------------------------------------------------- PSX
def test_board_scan_flags():
    board = pd.DataFrame({"ldcp": [100, 100, 100, 6.0, 50], "current": [110, 109, 90.5, 6.6, 51],
                          "open": [103, 100, 99, 6.1, 50], "volume": [1e6, 5e4, 2e5, 1e6, 3e5]},
                         index=["UPL", "NEAR", "DOWN", "PENNY", "SHOCK"])
    scr = pd.DataFrame({"volume_avg_30d": [1e6, 1e5, 2e5, 1e6, 5e4], "free_float": [40, 40, 10, 50, 30]},
                       index=board.index)
    s = psx_pro.board_scan(board, scr, session_frac=0.5)
    assert "UPPER LOCK" in s.loc["UPL", "flags"] and "GAP UP" in s.loc["UPL", "flags"]
    assert "NEAR UPPER LOCK" in s.loc["NEAR", "flags"]
    assert "NEAR LOWER LOCK" in s.loc["DOWN", "flags"]
    assert not any("LOCK" in f for f in s.loc["PENNY", "flags"])      # Rs 1 rule: +10% on a Rs 6 stock is not a lock (limit 16.7%)
    assert "VOLUME SHOCK" in s.loc["SHOCK", "flags"]                    # 3e5 vs 5e4 at half session = 12x
    assert list(psx_pro.shockers(s).index) == ["SHOCK"]                 # UPL is only 2x: not a shock
    assert psx_pro.guard_rails(dict(free_float=10, pe_ratio=-3)) and not psx_pro.guard_rails(dict(free_float=50))


def test_sector_rotation_quadrants():
    frames, secs = {}, {}
    for i in range(3):
        frames[f"L{i}"] = bars(10 + i, 0.004, 300, 0.01)          # strong
        secs[f"L{i}"] = "Leaders"
        frames[f"W{i}"] = bars(20 + i, -0.003, 300, 0.01)         # weak
        secs[f"W{i}"] = "Laggards"
    rot = psx_pro.sector_rotation(frames, secs)
    q = dict(zip(rot.sector, rot.quadrant))
    assert q["Leaders"] in ("LEADING", "WEAKENING") and q["Laggards"] in ("LAGGING", "IMPROVING")
    assert rot.iloc[0].sector == "Leaders"
    assert psx_pro.lock_note(9.99).startswith("At the upper lock")


# ------------------------------------------------------------------------------------------- CLI
def test_briefing_pro_cli(monkeypatch, tmp_path):
    monkeypatch.setenv("MIZAN_BRIEFING_FILE", str(tmp_path / "b.json"))
    monkeypatch.setenv("MIZAN_JOURNAL", str(tmp_path / "s.json"))
    import alerts
    import briefing
    monkeypatch.setattr(data, "crypto_universe", lambda key: ["BTC", "NVDAB", "PAXG"])
    monkeypatch.setattr(data, "stock_set", lambda: {"NVDAB"})
    monkeypatch.setattr(data, "crypto_history", lambda sym, years: bars(sum(map(ord, sym)) % 50, 0.001, 700))
    monkeypatch.setattr(data, "crypto_intraday", lambda sym, interval="4h", limit=300: bars(1, 0.001, 300))
    s, _ = briefing.load()
    table, text, sent = briefing.run_pro(s, alerts.Channels(), "EVERYTHING", 10)
    assert len(table) == 3 and set(table.cls) == {markets.CRYPTO, markets.STOCK, markets.GOLD}
    assert text.startswith("PRO SIGNALS EVERYTHING") and "Track record" in text
    assert sent == ["No message channel set up"]


def test_briefing_manage_cli(monkeypatch, tmp_path):
    """A trade from the Portfolio tab pumps +24%: --manage says ACT NOW once, then stays quiet."""
    monkeypatch.setenv("MIZAN_BRIEFING_FILE", str(tmp_path / "b.json"))
    monkeypatch.setenv("MIZAN_JOURNAL", str(tmp_path / "s.json"))
    import alerts
    import briefing
    import portfolio
    book = portfolio.empty_book()
    portfolio.add_trade(book, "crypto", "PORTAL", 1000, 0.0030, 0.0027, target=0.00362,
                        opened="2026-12-10T00:00:00+00:00")
    monkeypatch.setattr(portfolio, "load", lambda: book)
    hours = _after([(0.0030, 0.00302, 0.00299, 0.0030)] * 3 + [(0.0030, 0.00372, 0.0030, 0.00368)])
    monkeypatch.setattr(data, "open_trade_bars", lambda mk, sym, since: hours)
    def daily(sym, years):
        d = bars(1, 0.0, 60)
        d[["open", "high", "low", "close"]] *= 0.00003            # a ~0.003 coin
        return d
    monkeypatch.setattr(data, "crypto_history", daily)
    rows, text, sent = briefing.run_manage(alerts.Channels(), ("crypto",))
    # crypto = trend ride (v4.5): +2.3R on a close -> stop to break-even or the 3-ATR trail, no "sell half"
    assert len(rows) == 1 and rows[0]["state"] in ("RAISE STOP", "ACT NOW") and "PORTAL" in text
    assert rows[0]["new_stop"] >= 0.0030 and rows[0]["exit"] == "trend"
    monkeypatch.setattr(alerts.Channels, "active", lambda self: True)
    monkeypatch.setattr(alerts, "send", lambda *a, **k: ["sent"])
    assert briefing.run_manage(alerts.Channels(), ("crypto",))[2] == ["sent"]
    assert briefing.run_manage(alerts.Channels(), ("crypto",))[2] == ["Nothing new to send"]
