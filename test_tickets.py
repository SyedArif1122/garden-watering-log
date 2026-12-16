"""v4.13 Trade tickets.   python -m pytest -q tests/test_tickets.py

* the ticket's numbers are consistent (stop < close < chase cap, T1 = 1R, size within the risk and position caps)
* the score uses only the past (same score with the future cut off)
* open-trade advice replays a lab trade to exactly the lab's result (one rule for test and live)
* a trade bought mid-candle doesn't get credit for that candle's earlier high
* the ticket back-test result written in README
* record / grade round trip, CLI
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import strategylab as L  # noqa: E402
import tickets as T  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data")
PORTAL = pd.read_csv(os.path.join(DATA, "PORTAL_long_1d.csv"))
BTC = pd.read_csv(os.path.join(DATA, "BTC_close_1d.csv"))


def test_ticket_numbers():
    t = T.ticket(PORTAL, "PORTAL", "crypto", BTC, 1000.0, 1.0)
    assert t.action in ("BUY", "BUY SMALL") and t.key == "rsi2" and t.signal_date == "2026-12-14"
    assert t.stop < t.close < t.chase_max
    assert abs(t.chase_max - (t.close + L.CHASE_ATR * L.indicators(PORTAL, BTC).atr.iat[-1])) < 1e-12
    assert 0 < t.risk_money <= 1000 * 0.01 + 1e-9 and t.money <= 1000 * T.MAX_POS_PCT / 100 + 1e-9
    assert len(t.orders) >= 3 and "STOP-LOSS" in t.orders[1] and t.time_exit == "2026-12-19"
    assert abs(sum(t.parts.values()) - t.score) < 1e-9
    assert "PORTAL" in T.text(t) and "MISSED" in T.text(t, live=t.chase_max * 1.01)


def test_score_uses_only_the_past():
    full = T.context(PORTAL, "P", "crypto", BTC)
    for cut in (260, 330, 400):
        part = T.context(PORTAL.iloc[:cut], "P", "crypto", BTC)
        i = cut - 1
        for k in L.STRATEGIES:
            a, b = T.score(full, k, i), T.score(part, k, i)
            assert a["parts"] == b["parts"] and a["action"] == b["action"], (k, cut)


def test_follow_matches_the_lab():
    x = L.indicators(PORTAL, BTC)
    n_checked = 0
    for k in ("donchian", "rsi2", "pullback", "zscore", "supertrend"):
        tr = L.simulate(x, [k], "crypto")
        for _, r in tr.iterrows():
            out_bar = r.sig_i + r.bars
            if out_bar >= len(x) - 1:
                continue
            res = T.follow(PORTAL, k, r.date, r.fill, r.stop0, "crypto", BTC)
            assert res["action"] == "EXIT NOW", (k, r.date, res["action"])
            assert abs(res["state"]["ret"] * 100 - r.ret) < 1e-9
            n_checked += 1
    assert n_checked > 30
    # mid-trade: cut the data before the exit; the trade is open and the stop never below the first stop
    tr = L.simulate(x, ["donchian"], "crypto")
    r = tr[tr.bars >= 4].iloc[0]
    cut = int(r.sig_i + 3)
    res = T.follow(PORTAL.iloc[:cut + 1], "donchian", r.date, r.fill, r.stop0, "crypto", BTC)
    assert res["action"] != "EXIT NOW" and res["state"]["open"] and res["state"]["stop"] >= r.stop0 - 1e-12


def test_mid_candle_entry_ignores_that_candles_high():
    # 13 Dec 2026: PORTAL opened 0.01865, spiked to 0.01981, fell to 0.01394. Buying at 0.0150 AFTER the drop
    # must not count the earlier spike as T1 / T2.
    res = T.follow(PORTAL, "pullback", "2026-12-13", 0.0150, 0.0135, "crypto", BTC)
    st = res["state"] if "state" in res else None
    assert st is None or st["out"] is None or st["out"] > PORTAL.index[PORTAL.date == "2026-12-13"][0]
    assert not any("T2 (" in ln for ln in res["lines"])


def test_bad_inputs():
    assert T.follow(PORTAL, "nope", "2026-12-01", 1, 0.5)["action"] == "ERROR"
    assert T.follow(PORTAL, "rsi2", "2026-12-01", 0.01, 0.02)["action"] == "ERROR"
    assert T.follow(PORTAL, "rsi2", "2027-02-01", 0.01, 0.009)["action"] == "WAIT"
    short = T.ticket(pd.read_csv(os.path.join(DATA, "JVDC_1d.csv")), "JVDC", "psx")
    assert short.action == "NO DATA"


def test_documented_history():
    """README v4.13: BUY tickets (score >= 65) made money on all 3 coins; BUY SMALL about broke even."""
    h = T.history_table(T.history(ROOT)).set_index("tickets")
    buy = h.loc["BUY only (score ≥ 65)"]
    assert buy.trades >= 12 and buy.avg_r > 0.15 and buy.coins_positive == "3/3"
    assert h.loc["All tickets (BUY + BUY SMALL)"].avg_r > 0


def test_record_and_grade(tmp_path):
    p = str(tmp_path / "t.json")
    ctx = T.context(PORTAL, "PORTAL", "crypto", BTC)
    x = ctx.x
    # a historical ticket: the first BUY / BUY SMALL day
    i = next(i for i in range(L.WARMUP, len(x) - 10) if (T.best(ctx, i) or {}).get("action") in ("BUY", "BUY SMALL"))
    t = T.make(ctx, 1000, 1.0, i)
    assert T.record([t], p) == 1 and T.record([t], p) == 0
    g = T.grade(lambda s: PORTAL, "crypto", BTC, p)
    assert g.status.iat[0] in ("CLOSED", "MISSED", "OPEN")


def test_cli(capsys):
    T.main(["--csv", os.path.join(DATA, "PORTAL_long_1d.csv"), "--bench", os.path.join(DATA, "BTC_close_1d.csv"),
            "PORTAL"])
    assert "🎫 PORTAL" in capsys.readouterr().out
    T.main(["--csv", os.path.join(DATA, "PORTAL_long_1d.csv"), "--manage", "PORTAL", "--strategy", "rsi2",
            "--entry", "0.0142", "--stop", "0.0114", "--date", "2026-12-14"])
    assert "HOLD" in capsys.readouterr().out


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
