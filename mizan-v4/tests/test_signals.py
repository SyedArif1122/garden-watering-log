"""Offline tests for the ready-made signals, market timing and the scalper. Run:  python tests/test_signals.py"""
import os, sys, tempfile, datetime as dt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "b.json")
import engine, signals, scalp, board, alerts, calls
from test_engine import fake


def trend(n=400, slope=0.004, vol=0.004, seed=1):
    """A steady climb (or fall) with small noise."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(slope + rng.normal(0, vol, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(dict(date=pd.date_range("2024-01-01", periods=n, freq="B"), open=open_,
                             high=np.maximum(open_, close) * 1.003, low=np.minimum(open_, close) * 0.997,
                             close=close, volume=1e6))


def test_ta_rating():
    up = signals.ta_rating(engine.analyse(trend(slope=0.004)))
    dn = signals.ta_rating(engine.analyse(trend(slope=-0.004)))
    assert up["ta_label"] in ("Strong buy", "Buy") and up["ta_ma_score"] == 1.0, up
    assert dn["ta_label"] in ("Strong sell", "Sell") and dn["ta_ma_score"] == -1.0, dn
    assert up["ta_score"] > 0 > dn["ta_score"]
    assert up["ta_buy"] + up["ta_sell"] + up["ta_neutral"] == 20          # 12 averages + 8 oscillators
    v = signals.ta_votes(engine.analyse(trend()))
    assert sum(1 for x in v if x[0] == "ma") == 12 and sum(1 for x in v if x[0] == "osc") == 8
    assert all(x[3] in (-1, 0, 1) for x in v)
    # short histories: fewer averages, never an error; under 30 bars no rating at all
    assert signals.ta_rating(engine.analyse(fake(n=20)))["ta_label"] == ""
    short = signals.ta_votes(engine.analyse(fake(n=60)))
    assert 0 < sum(1 for x in short if x[0] == "ma") < 12
    # no look-ahead: the rating of bar i doesn't change when later bars are added
    df = fake(n=500, seed=7)
    a = signals.ta_rating(engine.analyse(df.iloc[:400]))["ta_score"]
    full = engine.analyse(df)
    b = signals.ta_rating(full.iloc[:400])["ta_score"]
    assert abs(a - b) < 1e-9
    for sc, lab in ((0.6, "Strong buy"), (0.3, "Buy"), (0.0, "Neutral"), (-0.3, "Sell"), (-0.6, "Strong sell")):
        assert signals.ta_label(sc) == lab
    print("ok: technical rating")


QT = dict(qt_setup="Momentum", qt_tone="buy", qt_mode="open", qt_entry=100.0, qt_stop=98.0, qt_target=103.0,
          qt_tp_pct=3.0, qt_sl_pct=2.0, qt_p=55.0, qt_lo=45.0, qt_p_stop=30.0, qt_avg=0.4, qt_n=80,
          qt_from="same setup", close=100.0, avg_value=2e7, qt_recent_n=25, qt_recent_p=50.0, qt_recent_avg=0.3,
          ctx_above200=True, ctx_above50=True, ctx_rsi2=60.0, qt_blocked="", ready_tone="wait", chg_pct=1.0,
          ta_score=0.7, ta_label="Strong buy")
PN = dict(pn_entry=100.0, pn_tp=101.5, pn_stop=99.0, pn_tp_pct=1.5, pn_sl_pct=1.0, pn_p=66.0, pn_p_stop=22.0,
          pn_avg=0.35, pn_n=90, pn_mode="open", pn_cost=0.002,
          pn_fx15_p=66.0, pn_fx15_ps=22.0, pn_fx15_avg=0.35, pn_fx15_n=90)


def rows():
    swing = dict(ready_tone="buy", zone_lo=99.0, zone_hi=100.0, stop=95.0, target1=107.5, target2=112.0, passed=9,
                 total=10, units=200.0, swing_p=45.0, swing_n=60, grade="A")
    return pd.DataFrame([
        dict(QT, symbol="DAY"),                                               # validated day trade
        dict(QT, symbol="SWING", qt_tone="wait", **swing),                    # ready to buy only
        dict(QT, symbol="BOTH", **swing),                                     # swing + day trade
        dict(QT, symbol="MOMO", ctx_above200=False, qt_avg=0.5),              # momentum tier (fails validation)
        dict(QT, symbol="WEAKTA", ta_score=-0.6, ta_label="Strong sell"),     # passes, but TA disagrees
        dict(QT, symbol="SCALP", qt_tone="wait", **PN),                       # small-profit plan only
        dict(QT, symbol="NONE", qt_tone="wait"),                              # nothing
        dict(QT, symbol="BUYSTOP", qt_mode="stop", qt_setup="Squeeze (range tightening)"),
        dict(QT, symbol="TIGHT", qt_target=101.2, qt_tp_pct=1.2),             # close target, far stop
    ])


def test_build():
    c = signals.build(rows(), "psx", 0.002, 100_000, True)
    k = c.groupby("symbol").kind.agg(set).to_dict()
    assert k["DAY"] == {"Day trade"} and k["SWING"] == {"Swing"} and k["BOTH"] == {"Swing", "Day trade"}
    assert k["MOMO"] == {"Momentum (high risk)"} and k["SCALP"] == {"Scalp (same day)"} and "NONE" not in k
    assert (c.action == "BUY").all() and c.strength.between(0, 100).all()
    assert c.strength.is_monotonic_decreasing                              # strongest first
    assert ((c.sl < c.entry_lo) & (c.entry_lo <= c.entry_hi) & (c.entry_hi < c.tp1)).all()   # SL < entry < TP always
    assert set(k) == {"DAY", "SWING", "BOTH", "MOMO", "WEAKTA", "SCALP", "BUYSTOP", "TIGHT"}
    assert (c.tp1_pct > 0).all() and (c.sl_pct < 0).all() and (c.rr > 0).all()
    assert (c.profit > 0).all() and (c.loss < 0).all()
    g = lambda s_, kd: c[(c.symbol == s_) & (c.kind == kd)].iloc[0]
    # the technical rating moves the ranking and adds a warning
    assert g("DAY", "Day trade").strength > g("WEAKTA", "Day trade").strength
    assert "Technical rating says strong sell" in g("WEAKTA", "Day trade").note
    # 'at the open' plans: TP and SL move with the fill (that is how they were tested), so the numbers
    # come from the plan price and the instructions say to move both
    d_ = g("DAY", "Day trade")
    assert abs(d_.entry_hi - 100.5) < 1e-9 and abs(d_.tp1_pct - 3.0) < 1e-9 and abs(d_.rr - 1.5) < 1e-9
    assert abs(d_.profit - board.pnl(d_.qty, 100.0, 103.0, 0.002)) < 1e-6 and "move TP and SL" in d_.entry_how
    # fixed levels (a zone, a buy-stop): worked from the WORST fill, the top of the entry range
    sw = g("SWING", "Swing")
    assert sw.tp2 == 112.0 and sw.qty == 200 and abs(sw.rr - 7.5 / 5.0) < 1e-9 and sw.p == 45.0
    assert abs(sw.tp1_pct - 7.5) < 1e-9 and abs(sw.profit - board.pnl(200, 100.0, 107.5, 0.002)) < 1e-6
    assert "move TP" not in sw.entry_how and "move TP" not in g("BUYSTOP", "Day trade").entry_how
    # momentum is half size; buy-stop plans don't get a chase allowance
    assert g("MOMO", "Momentum (high risk)").qty == g("DAY", "Day trade").qty // 2
    bs = g("BUYSTOP", "Day trade")
    assert bs.entry_lo == bs.entry_hi and "buy-stop" in bs.entry_how
    # settings: no momentum, breaker tripped (no scalps), market down (validated day trades disappear)
    strict = dict(near_miss=False)                                           # the strict list only
    assert "MOMO" not in set(signals.build(rows(), "psx", 0.002, 100_000, True, include_momentum=False,
                                           **strict).symbol)
    assert "SCALP" not in set(signals.build(rows(), "psx", 0.002, 100_000, True, allow_small=False).symbol)
    down = signals.build(rows(), "psx", 0.002, 100_000, False, **strict)
    assert not (down.kind == "Day trade").any() and (down.kind == "Swing").any()
    assert (c.tier == signals.TIER_FULL).all() and (c.missed == "").all()    # nothing here is a near miss
    assert signals.build(pd.DataFrame(), "psx", 0.002, 1000).empty
    # old scans without the new columns still work
    old = rows().drop(columns=["ta_score", "ta_label"])
    assert len(signals.build(old, "psx", 0.002, 100_000, True)) == len(c)
    # crypto: fractional sizes, no scalps from daily candles
    cc = signals.build(rows(), "crypto", 0.0015, 1000, True)
    assert not (cc.kind == "Scalp (same day)").any() and (cc.qty > 0).all()
    # strength: every part pushes the right way
    s = signals.strength                                   # (checks, edge margin, technical rating, market)
    assert s(1, 20, 1, True) == 100 and s(0, -10, -1, False) == 0
    assert s(1, 10, .5, True) > s(.8, 10, .5, True) and s(1, 10, .5, True) > s(1, 0, .5, True)
    assert s(1, 10, .5, True) > s(1, 10, 0, True) > s(1, 10, 0, False)
    assert s(np.nan, np.nan, np.nan, None) == 50
    # break-even: risking 6 to make 2 needs 75% wins; costs push it higher; a target under costs can never pay
    be = signals.breakeven
    assert abs(be(106, 108, 100) - 75) < 1e-9 and abs(be(100, 102, 98) - 50) < 1e-9
    assert be(106, 108, 100, 0.002) > 75 and be(100, 100.1, 99, 0.002) == 100 and np.isnan(be(100, 102, 100))
    assert ((c.breakeven > 0) & (c.breakeven < 100)).all()
    assert np.allclose(c.margin, c.p - c.breakeven)
    tight = g("TIGHT", "Day trade")                                          # risks 2 to make 1.2
    assert abs(tight.breakeven - be(100, 101.2, 98, 0.002)) < 1e-9 and tight.breakeven > 70
    assert tight.margin < 0 and "need" in tight.note and "skip" in tight.note      # 55% tested vs 75% needed
    assert g("SWING", "Swing").margin > 0 and "need" not in g("SWING", "Swing").note
    assert d_.margin > 0 and d_.strength > tight.strength                    # the same hit rate ranks lower when it needs more
    assert c[c.symbol == "TIGHT"].index[0] > c[c.symbol == "DAY"].index[0]
    # low-priced PSX shares pay the per-share minimum brokerage, so the same plan nets less
    cheap = rows().assign(**{k_: rows()[k_] / 25 for k_ in ("qt_entry", "qt_stop", "qt_target", "close")})
    cc_ = signals.build(cheap[cheap.symbol == "DAY"], "psx", 0.002, 100_000, True).iloc[0]
    assert cc_.breakeven > d_.breakeven and cc_.profit < d_.profit
    print("ok: signal cards")


def test_near_miss():
    """Best available: plans that missed soft checks are listed after the strict ones, at half size."""
    F, N = signals.TIER_FULL, signals.TIER_NEAR
    full = signals.build(rows(), "psx", 0.002, 100_000, True)
    g = lambda c_, s_: c_[c_.symbol == s_].iloc[0]
    # market in a downtrend: no day trade passes every check; the ones with an edge come back at half size
    down = signals.build(rows(), "psx", 0.002, 100_000, False)
    d_ = g(down, "BUYSTOP")                                                   # a squeeze: not a momentum setup
    assert d_.kind == "Day trade" and d_.tier == N and "Market not in a downtrend" in d_.missed
    assert d_.qty == g(full, "BUYSTOP").qty // 2 and "Half size" in d_.note
    assert abs(d_.loss) < abs(g(full, "BUYSTOP").loss)                        # half the size, half the money at risk
    # every strict card is listed before every best-available card, each group strongest first
    t = (down.tier != F).astype(int)
    assert t.is_monotonic_increasing and (down[down.tier == N].symbol == "BUYSTOP").all()
    for tier_ in (F, N):
        assert down[down.tier == tier_].strength.is_monotonic_decreasing
    # momentum switched off: the same stock is offered as a best-available day trade (it missed one check)
    m = g(signals.build(rows(), "psx", 0.002, 100_000, True, include_momentum=False), "MOMO")
    assert m.tier == N and m.kind == "Day trade" and "200-day" in m.missed
    # hard checks are never relaxed: no edge, an illiquid stock, a plan that stopped working recently,
    # too many failed checks, or a hit rate under its own break-even rate
    bad = pd.DataFrame([
        dict(QT, symbol="NOEDGE", qt_avg=0.05),
        dict(QT, symbol="THIN", avg_value=1e5),
        dict(QT, symbol="STALE", qt_recent_avg=-0.2),
        dict(QT, symbol="MANY", ctx_above200=False, ctx_rsi2=95.0, qt_blocked="R1", qt_n=35, qt_setup="Squeeze"),
        dict(QT, symbol="TIGHT2", qt_target=101.2, qt_tp_pct=1.2, ctx_above200=False, qt_setup="Squeeze"),
        dict(QT, symbol="OK1", ctx_rsi2=95.0, qt_setup="Squeeze")])
    b = signals.build(bad, "psx", 0.002, 100_000, True)
    assert set(b.symbol) == {"OK1"} and b.tier.iloc[0] == N and "RSI-2" in b.missed.iloc[0]
    # swing: "Tradable, with cautions" (ready_tone 'wait' with a full plan) is offered at half size
    sw = dict(zone_lo=99.0, zone_hi=100.0, stop=95.0, target1=107.5, target2=112.0, passed=8, total=11,
              units=201.0, swing_p=45.0, swing_n=60, grade="B")
    r2 = pd.DataFrame([dict(QT, symbol="CAUT", qt_tone="wait", ready_tone="wait", **sw),
                       dict(QT, symbol="LOSER", qt_tone="wait", ready_tone="wait", **dict(sw, swing_p=30.0)),
                       dict(QT, symbol="NOTBUY", qt_tone="wait", ready_tone="sell", **sw)])
    c2 = signals.build(r2, "psx", 0.002, 100_000, True)
    assert set(c2.symbol) == {"CAUT"}                                          # 30% tested vs ~41% needed: dropped
    assert c2.iloc[0].tier == N and c2.iloc[0].qty == 100 and "3 cautions" in c2.iloc[0].missed
    assert signals.build(r2, "psx", 0.002, 100_000, True, near_miss=False).empty
    # small-profit trades: soft misses come back at half size, hard misses never
    pn = pd.DataFrame([
        dict(QT, symbol="SAFE", qt_tone="wait", **PN),
        dict(QT, symbol="SOFT", qt_tone="wait", **dict(PN, pn_fx15_p=50.0, pn_fx15_ps=30.0, pn_stop=99.4,
                                                       pn_sl_pct=0.6)),             # hit rate 50 < 55, needs ~48
        dict(QT, symbol="BELOWBE", qt_tone="wait", **dict(PN, pn_fx15_p=50.0, pn_fx15_ps=30.0)),   # 50 vs ~56 needed
        dict(QT, symbol="ORD", qt_tone="wait", pn_tone="wait", **PN),                              # ordinary day
        dict(QT, symbol="LOW", qt_tone="wait", **dict(PN, pn_fx15_p=40.0)),                        # under the floor
        dict(QT, symbol="NEG", qt_tone="wait", **dict(PN, pn_fx15_p=50.0, pn_fx15_avg=-0.1)),      # loses money
        dict(QT, symbol="ILLIQ", qt_tone="wait", avg_value=2e5, **dict(PN, pn_fx15_p=50.0))])
    c3 = signals.build(pn, "psx", 0.002, 100_000, True)
    k3 = c3.set_index("symbol")
    assert set(k3.index) == {"SAFE", "SOFT", "ORD"}
    assert k3.tier["SAFE"] == F and k3.tier["SOFT"] == N and k3.tier["ORD"] == N
    assert "Target hit first" in k3.missed["SOFT"] and "buy setup" in k3.missed["ORD"]
    assert 0 < abs(k3.loss["SOFT"]) < abs(k3.loss["SAFE"]) and k3.qty["ORD"] == k3.qty["SAFE"] // 2
    assert k3.margin["SOFT"] >= 0 and k3.p["SOFT"] == 50.0
    assert (k3.profit > 0).all() and (k3.loss < 0).all() and list(c3.symbol)[0] == "SAFE"
    assert set(signals.build(pn, "psx", 0.002, 100_000, True, near_miss=False).symbol) == {"SAFE"}
    # the message says so, and the budget still caps the day's risk
    j = "\n".join(signals.text(down[down.tier == N], "PKR", engine.px, 5, 500_000))
    assert "none passed every check" in j and "BEST AVAILABLE" in j and "HALF SIZE" in j and "missed" in j
    j2 = "\n".join(signals.text(down, "PKR", engine.px, 8, 500_000))
    assert j2.startswith("TODAY'S SIGNALS (top") and "BEST AVAILABLE, HALF SIZE" in j2
    bd = signals.budget(down, 500_000, 2.0, 3)
    assert bd["take"].sum() <= 3 and bd[bd["take"]].risk.sum() <= 10_000 + 1e-6
    assert bd.tier.iloc[0] == F                                                 # strict signals are taken first
    # watch list: uptrend stocks that are not signals, best score first, with the price to watch
    w = pd.DataFrame([
        dict(symbol="AAA", score=1.8, tone="wait", label="Wait", ready="Not a buy today", close=50.0, buy_above=51.2,
             ctx_above200=True, avg_value=5e7),
        dict(symbol="BBB", score=1.2, tone="wait", label="Wait", ready="Not a buy today", close=20.0, buy_above=20.6,
             ctx_above200=True, avg_value=5e7, pat_trigger_up=21.0, pat_status="forming"),
        dict(symbol="DOWN", score=-3.0, tone="sell", label="Exit / avoid", ready="Not a buy today", close=9.0,
             buy_above=9.2, ctx_above200=False, avg_value=5e7),
        dict(symbol="THIN", score=1.9, tone="wait", label="Wait", ready="Not a buy today", close=5.0, buy_above=5.1,
             ctx_above200=True, avg_value=1e5)])
    wl = signals.watchlist(w, engine.px, 5)
    assert wl[0].startswith("CLOSEST TO A SIGNAL") and len(wl) == 3
    assert wl[1].startswith("- AAA") and "above 51.20" in wl[1] and "pattern breaks up above 21.00" in wl[2]
    assert signals.watchlist(w, engine.px, 5, skip=["AAA", "BBB"]) == [] and signals.watchlist(pd.DataFrame(), engine.px) == []
    print("ok: best available (near miss) and watch list")


def test_text():
    c = signals.build(rows(), "psx", 0.002, 100_000, True)
    t = signals.text(c, "PKR", engine.px, 5)
    j = "\n".join(t)
    assert t[0].startswith("TODAY'S SIGNALS (top 5 of 8") and "Entry:" in j and "TP " in j and "SL " in j
    assert "reward:risk" in j and "Tested: target first" in j and "When:" in j and "not the chance of winning" in j
    assert "to break even)" in j and "RISK BUDGET" in j and "| TAKE" in j
    assert j.count("\n1) ") == 1 and "{lo}" not in j and "{hi}" not in j and "nan" not in j.lower()
    top = signals.best_per_symbol(c)
    assert top.symbol.is_unique and top.set_index("symbol").also["BOTH"] in ("swing", "day trade")
    assert "none passed" in signals.text(c.iloc[0:0], "PKR", engine.px)[0]
    print("ok: signal message")


def test_budget():
    c = signals.build(rows(), "psx", 0.002, 100_000, True)
    top = signals.best_per_symbol(c)
    b = signals.budget(c, 500_000, 2.0, 3)
    assert list(b.symbol) == list(top.symbol) and b["take"].sum() <= 3
    assert b[b["take"]].risk.sum() <= 500_000 * 0.02 + 1e-6
    assert b.risk_cum.is_monotonic_increasing and (b[~b["take"]].skip_why != "").all()
    assert b["take"].iloc[0]                                             # the strongest signal is taken first
    assert signals.budget(c, 500_000, 2.0, 1)["take"].sum() == 1
    tiny = signals.budget(c, 500_000, 0.1, 3)                            # PKR 500 budget: nothing fits
    assert tiny["take"].sum() == 0 and tiny.skip_why.str.contains("daily risk limit").all()
    assert "none of today's signals fits" in signals.budget_line(tiny, "PKR", 500_000, 0.1, 3)
    # the budget is respected whatever the limits
    for acct in (50_000, 200_000, 2_000_000):
        for pct_ in (0.5, 1, 2, 5):
            for n_ in (1, 2, 5):
                x = signals.budget(c, acct, pct_, n_)
                assert x["take"].sum() <= n_ and x[x["take"]].risk.sum() <= acct * pct_ / 100 + 1e-6
    line = signals.budget_line(b, "PKR", 500_000, 2.0, 3)
    assert line.startswith("RISK BUDGET: take ") and "% of your PKR 500,000 account" in line
    assert signals.budget(c.iloc[0:0], 1000).empty and signals.budget_line(c.iloc[0:0], "PKR", 1) == ""
    no_acct = signals.budget(c, 0, 2.0, 2)                               # no account size: only the trade limit applies
    assert no_acct["take"].sum() == 2
    print("ok: risk budget")


MSG = """POTENTIAL ITEMS FOR TODAY

MLCF
Buy, 104- 106
SL, 100
T, 108- 110- 113- 120- 134

*MARI*
Buy, 714- 725
SL, 705
T, 735, 747, 755

HBL
Buy: 302 to 303
Stop loss 296
TP1: 308
TP2: 312

LUCK
Buy 1,250-1,260
SL 1,230
Target 1,280, 1,300

BROKEN
Buy, 50- 52
T, 55

#PSXwithSomeone
"""


def _days(rows_, start="2026-11-23"):
    return pd.DataFrame(rows_, columns=["open", "high", "low", "close"]).assign(
        date=pd.bdate_range(start, periods=len(rows_)), volume=1e6)


def test_calls():
    import importlib, briefing as bf
    os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "c.json")
    importlib.reload(bf)
    f = calls.parse(MSG)
    assert [c["symbol"] for c in f] == ["MLCF", "MARI", "HBL", "LUCK"]              # BROKEN has no stop: dropped
    m = {c["symbol"]: c for c in f}
    assert m["MLCF"] == dict(symbol="MLCF", buy_lo=104.0, buy_hi=106.0, sl=100.0, targets=[108.0, 110.0, 113.0, 120.0, 134.0])
    assert m["MARI"]["targets"] == [735.0, 747.0, 755.0] and m["HBL"]["targets"] == [308.0, 312.0]
    assert (m["HBL"]["buy_lo"], m["HBL"]["buy_hi"], m["HBL"]["sl"]) == (302.0, 303.0, 296.0)
    assert (m["LUCK"]["buy_lo"], m["LUCK"]["buy_hi"], m["LUCK"]["sl"], m["LUCK"]["targets"]) == \
        (1250.0, 1260.0, 1230.0, [1280.0, 1300.0])
    assert calls.parse("") == [] and calls.parse("good morning everyone\nBuy the dip") == []
    # the arithmetic: MLCF risks 6 to make 2 from the top of the range
    a = calls.measure(m["MLCF"], cost=0.0)
    assert abs(a["rr"] - 2 / 6) < 1e-9 and abs(a["breakeven"] - 75) < 1e-9 and a["n_targets"] == 5
    assert calls.measure(m["MLCF"])["breakeven"] > 75                                  # costs make it worse
    assert len(calls.table(f)) == 4 and {"rr", "breakeven", "risk_pct", "t1_pct"} <= set(calls.table(f))
    # scoring against candles
    c = dict(m["MLCF"], date="2026-11-23")
    sc = lambda rows_: calls.score(c, _days(rows_), cost=0.0)
    r = sc([(105, 109, 104, 108.5)])
    assert r["result"] == "Target 1 hit" and r["fill"] == 105 and abs(r["ret"] - (108 / 105 - 1) * 100) < 1e-9
    assert r["best"] == 1 and r["days"] == 1
    r = sc([(107, 107.5, 105.5, 106), (106, 111, 105, 110)])                           # opens above, dips into the range
    assert r["fill"] == 106 and r["result"] == "Target 1 hit" and r["best"] == 2 and r["days"] == 2
    assert sc([(105, 106, 99, 100)])["result"] == "Stop hit" and abs(sc([(105, 106, 99, 100)])["ret"] - (100 / 105 - 1) * 100) < 1e-9
    assert sc([(105, 109, 99, 104)])["result"].startswith("Stop hit (target touched")   # both the same day = a loss
    assert sc([(107, 112, 106.5, 111)] * 3)["result"].startswith("Not filled") and sc([(107, 112, 106.5, 111)] * 3)["best"] == 2
    assert sc([(99, 101, 98, 100)])["result"].startswith("No trade")
    assert sc([(105, 107, 103, 106)] * 5)["result"] == "Open"
    te = sc([(105, 107, 103, 106)] * 25)
    assert te["result"].startswith("Time exit") and te["days"] == calls.MAX_DAYS
    gap = sc([(105, 107, 103, 106), (97, 98, 95, 96)])                                  # gaps under the stop: fills at the open
    assert gap["result"] == "Stop hit" and abs(gap["ret"] - (97 / 105 - 1) * 100) < 1e-9
    assert sc([(105, 107, 103, 106), (106, 109, 104, 108), (108, 114, 107, 113), (113, 114, 99, 100)])["best"] == 3
    assert calls.score(c, _days([(105, 109, 104, 108)], start="2026-11-01").head(1), 0.0)["result"] == "Waiting"   # before the call
    assert calls.score(c, pd.DataFrame())["result"] == "Waiting"
    # store, check, summary
    assert calls.add(f, "Group A", "2026-11-23") == 4 and calls.add(f, "Group A", "2026-11-23") == 0
    assert calls.add(f[:1], "Group B", "2026-11-23") == 1 and len(calls.load()) == 5
    px_ = {"MLCF": [(105, 109, 104, 108.5)], "MARI": [(720, 724, 700, 702)], "HBL": [(310, 315, 309, 314)] * 3,
           "LUCK": [(1255, 1270, 1240, 1265)] * 4}
    def fetch(market, sym):
        if sym == "LUCK":
            raise OSError("offline")
        return _days(px_[sym])
    done = calls.check(fetch)
    res = {(c_["source"], c_["symbol"]): c_["result"] for c_ in done}
    assert res[("Group A", "MLCF")] == "Target 1 hit" and res[("Group A", "MARI")] == "Stop hit"
    assert res[("Group A", "HBL")].startswith("Not filled") and res[("Group A", "LUCK")] == "Waiting"
    sm = calls.summary([c_ for c_ in done if c_["source"] == "Group A"])
    assert (sm["calls"], sm["filled"], sm["closed"], sm["wins"], sm["stops"], sm["not_filled"], sm["waiting"]) == \
        (4, 2, 2, 1, 1, 1, 1)
    assert sm["hit_rate"] == 50 and sm["needed"] > 60 and sm["avg"] < 0
    assert calls.verdict(sm)[1] == "wait" and "too few" in calls.verdict(sm)[0]
    lose = dict(sm, closed=40, hit_rate=70.0, needed=78.0, avg=-0.4)
    win = dict(sm, closed=40, hit_rate=70.0, needed=55.0, avg=0.6)
    assert calls.verdict(lose)[1] == "sell" and "lost money" in calls.verdict(lose)[0]
    assert calls.verdict(win)[1] == "buy"
    # saving briefing settings keeps the calls; deleting a source
    bf.save(bf.Settings())
    assert len(calls.load()) == 5
    assert calls.remove("Group B") == 1 and len(calls.load()) == 4 and calls.remove() == 4 and calls.load() == []
    print("ok: call tracker")


def test_timing():
    T = lambda d, h, m: dt.datetime(2026, 11, d, h, m, tzinfo=signals.PKT)      # 23 Nov 2026 is a Monday
    assert signals.timing("psx", T(23, 9, 20))["phase"] == "Pre-open" and not signals.timing("psx", T(23, 9, 20))["open"]
    assert signals.timing("psx", T(23, 9, 35))["phase"] == "Opening 15 minutes" and signals.timing("psx", T(23, 9, 35))["open"]
    assert "best for entries" in signals.timing("psx", T(23, 10, 30))["phase"]
    assert signals.timing("psx", T(23, 12, 0))["phase"] == "Midday lull"
    assert signals.timing("psx", T(23, 15, 25))["phase"] == "Closing"
    late = signals.timing("psx", T(23, 18, 0))
    assert late["phase"] == "Market closed" and "Tue" in late["next"]
    sat = signals.timing("psx", T(28, 11, 0))
    assert not sat["open"] and "Mon" in sat["next"]
    assert signals.timing("psx", T(27, 17, 0))["next"].startswith("pre-open Mon")      # Friday evening
    early = signals.timing("psx", T(23, 6, 0))
    assert early["phase"] == "Market closed" and "09:15" in early["next"]
    w = signals.psx_windows(0)
    assert all(w[i][1] == w[i + 1][0] for i in range(len(w) - 1)) and w[-1][1] == "15:30"   # no gaps, ends at the close
    assert len(signals.PSX_SHORT) == len(w) and len(signals.CRYPTO_SHORT) == len(signals.CRYPTO_WINDOWS)
    # crypto: always open, every minute of the day is in exactly one window (including across midnight)
    for h in range(24):
        c = signals.timing("crypto", T(23, h, 10))
        assert c["open"] and c["phase"]
    assert "overlap" in signals.timing("crypto", T(23, 19, 0))["phase"]
    assert "Quiet" in signals.timing("crypto", T(23, 3, 0))["phase"]
    assert "New York afternoon" in signals.timing("crypto", T(23, 0, 30))["phase"]
    assert len(signals.timing_text("psx")) == 9 and len(signals.timing_text("crypto", short=False)) == 7
    print("ok: market timing")


def intraday(n=900, seed=0, drift=0.0, vol=0.002, minutes=15):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(drift + rng.normal(0, vol, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return pd.DataFrame(dict(date=pd.date_range("2026-11-01", periods=n, freq=f"{minutes}min"), open=open_, high=high,
                             low=low, close=close, volume=rng.lognormal(10, 0.5, n)))


def test_scalp():
    b = intraday(seed=3)
    d = scalp.prepare(b)
    assert len(d) == len(b) and set(d.setup.unique()) <= set(scalp.SETUPS) | {""}
    assert (d.setup != "").sum() > 0
    # VWAP restarts each day and stays inside the day's range
    day = d.date.dt.normalize()
    assert (d.vwap <= d.groupby(day).high.cummax() + 1e-9).all() and (d.vwap >= d.groupby(day).low.cummin() - 1e-9).all()
    first = d.groupby(day).head(1)
    assert np.allclose(first.vwap, (first.high + first.low + first.close) / 3)
    # no look-ahead in the setups
    cut = scalp.prepare(b.iloc[:600])
    assert (cut.setup.to_numpy() == d.setup.iloc[:600].to_numpy()).all()
    # every result has a status and a reason; signals have sane levels
    seen = set()
    for seed in range(40):
        for drift in (0.0, 0.0006):
            bars = intraday(seed=seed, drift=drift)
            for cutoff in (700, 800, 900):
                r = scalp.signal(bars.iloc[:cutoff], "TEST", "15m", 1000, 0.5)
                seen.add(r["status"])
                assert r["status"] in ("signal", "no setup", "no edge", "stale") and r["why"]
                if r["status"] == "signal":
                    assert r["sl"] < r["entry"] <= r["buy_max"] < r["tp"]
                    assert r["n"] >= scalp.MIN_N and r["p"] >= scalp.MIN_HIT and r["avg"] >= scalp.MIN_AVG
                    assert r["profit"] > 0 > r["loss"]
                    assert abs(r["loss"]) <= 1000 * 0.5 / 100 + 1e-6            # loss capped at 0.5% of the amount
                    assert r["qty"] * r["buy_max"] <= 1000 + 1e-6
                    assert r["setup"] in scalp.SETUPS and r["age_bars"] < scalp.FRESH_BARS
    assert "no setup" in seen and len(seen) >= 2, seen
    # fees decide: with a huge fee nothing pays, so there is never a signal
    for seed in range(15):
        r = scalp.signal(intraday(seed=seed, drift=0.0006), "TEST", "15m", 1000, 0.5, cost=0.01)
        assert r["status"] != "signal"
    assert scalp.signal(b.head(50), "X")["status"] == "too little data"
    # a random walk has no edge after fees: signals on pure noise must be rare
    hits = sum(scalp.signal(intraday(seed=s_), "N")["status"] == "signal" for s_ in range(100, 160))
    assert hits <= 6, hits
    tbl = scalp.all_setups(d)
    assert list(tbl.setup) == list(scalp.SETUPS) and {"pays", "p", "avg", "n"} <= set(tbl)
    hrs = scalp.active_hours(d)
    assert len(hrs) == 4 and all(0 <= h < 24 for h, _ in hrs)
    # scan: one row per symbol, signals first, errors caught
    def fetch(sym, itv):
        if sym == "BAD":
            raise OSError("offline")
        return intraday(seed=sum(map(ord, sym)), drift=0.0006)
    df = scalp.scan(fetch, ["AAA", "BBB", "CCC", "BAD"], "15m", 1000, 0.5)
    assert len(df) == 4 and df.set_index("symbol").status["BAD"] == "error"
    assert df.status.map({"signal": 0}).fillna(1).is_monotonic_increasing
    t = scalp.text(df, "15m")
    assert t[0].startswith("SCALP SIGNALS (15m candles") and any("1 of 4 couldn't be loaded" in x for x in t)
    allbad = scalp.text(scalp.scan(fetch, ["BAD"], "15m"), "15m")
    assert len(allbad) == 2 and "couldn't be loaded" in allbad[1] and "None right now" not in "".join(allbad)
    live = pd.DataFrame([dict(symbol="BTC", status="signal", setup="Range breakout", entry=100.0, buy_max=100.1,
                              tp=101.0, sl=99.5, tp_pct=1.0, sl_pct=-0.5, rr=2.0, p=52.0, p_stop=40.0, avg=0.12,
                              n=44, qty=5.0, invest=500.5, profit=3.3, loss=-4.2, valid_until="14:30",
                              exit_by="16:00", fee_pct=0.24)])
    j = "\n".join(scalp.text(live, "15m"))
    assert "Entry: limit buy near 100, not above 100.1" in j and "TP 101 (+1.00%)" in j and "SL 99.5 (-0.50%)" in j
    assert "Out by 16:00 PKT" in j and "no leverage" in j
    print("ok: scalper")


def test_psx_confirm():
    t0 = pd.Timestamp("2026-11-23 04:30").timestamp()                    # 09:30 Pakistan time, in UTC
    px_ = [100, 100.2, 100.1, 100.4, 100.6, 100.5, 100.8, 100.9]
    ticks = pd.DataFrame(dict(time=[t0 + i * 300 for i in range(len(px_))], price=px_, volume=1000))
    bars = scalp.bars_from_ticks(ticks, 5)
    assert len(bars) == len(px_) and list(bars.columns) == ["date", "open", "high", "low", "close", "volume"]
    st = scalp.session_state(bars)
    assert st["last"] == 100.9 and st["or_high"] == 100.2 and st["or_low"] == 100 and st["or_done"]
    assert 100 < st["vwap"] < 100.9
    go = scalp.confirm(100.5, 101.0, 102.5, 99.0, st)
    assert go[1] == "buy" and go[0].startswith("ENTER")
    assert scalp.confirm(100.0, 100.5, 102.5, 99.0, st)[1] == "skip"                    # above the buy limit
    assert scalp.confirm(100.5, 101.0, 100.8, 99.0, st)[1] == "tp"                      # target already touched
    assert scalp.confirm(100.5, 101.0, 102.5, 100.05, st)[1] == "stop"                  # stop already touched
    assert scalp.confirm(100.5, 101.0, 102.5, 99.0, {})[1] == "wait"
    early = scalp.session_state(bars.head(2))
    assert not early["or_done"] and scalp.confirm(100.5, 101.0, 102.5, 99.0, early)[1] == "wait"
    weak = scalp.session_state(scalp.bars_from_ticks(ticks.assign(price=[100, 100.3, 100.2, 100.1, 99.9, 99.8, 99.7, 99.6])))
    assert scalp.confirm(100.5, 101.0, 102.5, 99.0, weak)[1] == "skip"                  # under the opening range
    assert scalp.bars_from_ticks(pd.DataFrame()).empty and scalp.session_state(pd.DataFrame()) == {}
    print("ok: PSX live confirmation")


def test_briefing_and_send():
    import importlib, briefing as bf
    from unittest import mock
    importlib.reload(bf)
    seed = lambda s: sum(map(ord, s)) % 97
    fetch = lambda sym, y: fake(n=500, seed=seed(sym))
    bench = lambda y: fake(n=500, seed=5)[["date", "close"]]
    s = bf.Settings(include_news=False)
    b = bf.run(s, fetch, bench, ["LUCK", "MEBL", "SYS", "ENGRO", "HUBC"])
    assert {"ta_score", "ta_label", "target2", "swing_p", "swing_n"} <= set(b.rows[0])
    t = bf.compose(b, s)
    assert t.index("TODAY'S SIGNALS") < t.index("MARKET TIMING") < t.index("READY TO BUY")
    assert "MARKET TIMING" not in bf.compose(b, s, "evening") and "TODAY'S SIGNALS" in bf.compose(b, s, "evening")
    s.signals_top = s.timing_section = False
    assert "TODAY'S SIGNALS" not in bf.compose(b, s) and "MARKET TIMING" not in bf.compose(b, s)
    # the message shows hand-made passing rows as signals, with entry, TP and SL
    made = [dict(b.rows[i % len(b.rows)], **{k: v for k, v in r.items() if not (isinstance(v, float) and v != v)})
            for i, r in enumerate(rows().to_dict("records"))]
    b2 = bf.Briefing(b.when, "psx", "KMI30", made, [], True)
    t2 = bf.compose(b2, bf.Settings(include_news=False, penny_section=False))
    assert "1) " in t2 and "Entry:" in t2 and "SL " in t2 and t2.index("1) ") < t2.index("DETAILS")
    # long messages are split for Telegram, nothing lost
    long = "\n\n".join("SECTION %d\n" % i + "\n".join(f"line {i}-{k} " + "x" * 60 for k in range(30)) for i in range(6))
    parts = alerts.split_message(long)
    assert len(parts) > 1 and all(len(p) <= 3800 for p in parts)
    assert "".join(parts).replace("\n", "") == long.replace("\n", "")
    assert alerts.split_message("short") == ["short"] and all(len(p) <= 100 for p in alerts.split_message("y" * 950, 100))
    posted = []
    ch = alerts.Channels(tg_token="T", tg_chat="C")
    with mock.patch("alerts.requests.post", side_effect=lambda url, **kw: posted.append(kw["data"]["text"]) or mock.Mock(ok=True)):
        assert alerts.send(ch, long, call=False, title="Title") == ["Telegram message: sent"]
    assert len(posted) == len(alerts.split_message("Title\n" + long)) > 1 and posted[0].startswith("Title")
    # scalp scan: runs, remembers what it sent, and settings saved afterwards keep that memory
    sig = dict(symbol="BTC", interval="15m", status="signal", why="w", setup="Range breakout", price=100.0, entry=100.0,
               buy_max=100.1, tp=101.0, sl=99.5, tp_pct=1.0, sl_pct=-0.5, rr=2.0, p=52.0, p_stop=40.0, avg=0.12, n=44,
               qty=5.0, invest=500.5, profit=3.3, loss=-4.2, valid_until="14:30", exit_by="16:00", fee_pct=0.24)
    sent_msgs = []
    with mock.patch("scalp.signal", side_effect=lambda bars, sym, *a, **k: dict(sig, symbol=sym)), \
            mock.patch("alerts.send", side_effect=lambda ch_, text, **kw: sent_msgs.append(text) or ["sent"]):
        f2 = lambda sym, itv: intraday(seed=1)
        df, text, sent = bf.run_scalp(bf.Settings(), ch, f2, ["BTC", "ETH"], only_new=True)
        assert len(df) == 2 and sent == ["sent"] and "1) " in text and len(sent_msgs) == 1
        _, _, again = bf.run_scalp(bf.Settings(), ch, f2, ["BTC", "ETH"], only_new=True)
        assert again == ["Nothing new to send"] and len(sent_msgs) == 1
        _, _, forced = bf.run_scalp(bf.Settings(), ch, f2, ["BTC", "ETH"])
        assert forced == ["sent"]
    bf.save(bf.Settings(capital=5.0))
    raw = bf._raw()
    assert raw["scalp_last"]["rows"] and len(raw["scalp_seen"]) == 2 and raw["settings"]["capital"] == 5.0
    assert bf.run_scalp(bf.Settings(), alerts.Channels(), lambda *_: intraday(seed=2), ["BTC"])[2] == \
        ["No message channel set up"]
    print("ok: briefing, sending and scalp scan")


if __name__ == "__main__":
    test_ta_rating(); test_build(); test_near_miss(); test_text(); test_budget(); test_calls(); test_timing(); test_scalp()
    test_psx_confirm()
    test_briefing_and_send()
    print("All signal tests passed.")
