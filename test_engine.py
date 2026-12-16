"""Offline smoke tests. Run:  python tests/test_engine.py"""
import os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import engine


def fake(n=700, seed=1, start=100.0, drift=0.0005, vol=0.02, freq="B"):
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.choice([-1, 0.5, 2], size=n // 50 + 1), 50)[:n]
    close = start * np.exp(np.cumsum(drift * regime + rng.normal(0, vol, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, vol / 4, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    volume = rng.lognormal(13, 0.6, n)
    return pd.DataFrame(dict(date=pd.date_range("2023-01-02", periods=n, freq=freq),
                             open=open_, high=high, low=low, close=close, volume=volume))


def test_all():
    for market, freq, start in [(engine.PSX, "B", 100.0), (engine.CRYPTO, "D", 0.00004)]:
        bench = fake(seed=99, freq=freq)
        for seed in range(8):
            for n in (5, 12, 40, 120, 700):
                df = fake(n=n, seed=seed, start=start, freq=freq)
                d = engine.analyse(df, market, bench)
                assert len(d) == n
                if n < engine.MIN_DAYS:
                    continue
                s = d.score.dropna()
                assert s.between(-10, 10).all()
                # gates really hold scores back
                assert not ((d.score >= engine.BUY_STRONG) & d.g_no_trigger).any()
                assert not ((d.score >= engine.BUY) & d.g_downtrend).any()
                engine.reasons(d); engine.breakout_view(d); engine.snapshot(d); engine.pillars(d)
                p = engine.trade_plan(d, 500_000, 1.0, market)
                assert p.stop < p.entry < p.target1 < p.target2
                assert p.capital_needed <= 500_000 * 0.25 + 1e-6
                t, st, eq = engine.backtest(d, market)
                if len(t):
                    assert (pd.to_datetime(t.exit_date) >= pd.to_datetime(t.entry_date)).all()
                    assert abs((eq.strategy.iloc[-1] - 1) * 100 - st["total"]) < 1e-9


def test_no_lookahead():
    """Scores on bar i must not change when later bars are appended."""
    df, bench = fake(n=500, seed=3), fake(seed=99)
    full = engine.analyse(df, engine.PSX, bench)
    for cut in (260, 333, 421):
        part = engine.analyse(df.iloc[:cut], engine.PSX, bench.iloc[:cut])
        a, b = part.score.iloc[-1], full.score.iloc[cut - 1]
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9, (cut, a, b)


def _bars(rows):
    """Build a frame from (open, high, low, close) rows after a steady 30-bar lead-in."""
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"]).assign(
        date=pd.date_range("2024-01-01", periods=len(rows), freq="B"), volume=1000.0)


def test_candles():
    import candles
    fall = [(100 - i, 100.4 - i, 98.6 - i, 99 - i) for i in range(30)]       # steady decline, last close 70
    rise = [(100 + i, 101.4 + i, 99.6 + i, 101 + i) for i in range(30)]      # steady rise, last close 130
    cases = {
        "bull_engulfing": fall + [(69.5, 72.5, 69.2, 72.2)],
        "hammer": fall + [(69.8, 70.0, 66.0, 69.9)],
        "morning_star": fall + [(70, 70.2, 66.8, 67), (66.9, 67.3, 66.5, 67.0), (67.2, 70.2, 67.0, 70.0)],
        "bear_engulfing": rise + [(130.5, 130.8, 127.5, 127.8)],
        "shooting_star": rise + [(130.2, 134.0, 130.0, 130.1)],
        "doji": rise + [(130.0, 131.0, 129.0, 130.02)],
        "inside_bar": rise + [(129.5, 130.2, 129.0, 129.9)],
    }
    for key, rows in cases.items():
        d = engine.analyse(_bars(rows), engine.PSX)
        assert bool(d[f"cdl_{key}"].iloc[-1]), f"{key} not detected"
        v = candles.candle_view(d, engine.px)
        assert any(p["key"] == key for p in v.patterns) and v.next_candle
    # steady trend candles must not be flagged as reversals
    d = engine.analyse(_bars(rise), engine.PSX)
    assert not d[["cdl_bear_engulfing", "cdl_shooting_star", "cdl_evening_star"]].any().any()
    # patterns never depend on later candles
    df = fake(n=400, seed=7)
    full = engine.analyse(df, engine.PSX)
    part = engine.analyse(df.iloc[:300], engine.PSX)
    assert (part[candles.COLS].to_numpy() == full[candles.COLS].iloc[:300].to_numpy()).all()
    st = candles.pattern_stats(full); rp = candles.recent_patterns(full)
    assert st.seen.iloc[0] == 400 and len(rp) <= 20 and candles.trend_ladder(full)


def test_learn():
    """Every textbook diagram must be recognised as its own pattern by the detector."""
    import candles, learn
    assert set(learn.ARCHETYPES) == set(learn.LESSONS) == set(candles.PATTERNS)
    for key, (lead, pat) in learn.ARCHETYPES.items():
        d = engine.analyse(_bars(lead + pat), engine.PSX)
        assert bool(d[f"cdl_{key}"].iloc[-1]), f"diagram for {key} is not detected"
    for n in (30, 120, 700):
        d = engine.analyse(fake(n=n, seed=2), engine.PSX, fake(seed=99))
        learn.trend_template(d); learn.stage(d); learn.breakout_levels(d)


def test_accuracy():
    d = engine.analyse(fake(seed=6), engine.PSX, fake(seed=99))
    ev, base = engine.signal_events(d), engine.baseline_events(d)
    tbl = engine.accuracy_table(ev, base)
    assert len(tbl) == 6 and tbl["count"].iloc[1:].sum() == len(ev)
    assert tbl[["right_5", "right_10", "right_20"]].stack().between(0, 100).all()
    lo, hi = engine.wilson(4, 10)
    assert 12 < lo < 17 and 68 < hi < 74          # known 95% Wilson range for 4/10
    s = engine.trade_summary([5, -2, 8, -3, -1])
    assert s["win_rate"] == 40 and s["tone"] == "wait" and abs(s["breakeven"] - 23.5) < 0.1
    assert engine.trade_summary([])["trades"] == 0
    assert engine.trade_summary([2.0] * 20 + [-1.0] * 20)["tone"] == "buy"
    assert engine.trade_summary([1.0] * 10 + [-1.0] * 30)["tone"] == "sell"


def test_daytrade():
    import daytrade as dt
    for market, freq in [(engine.PSX, "B"), (engine.CRYPTO, "D")]:
        for n in (12, 40, 300, 700):
            d = dt.add_short_term(engine.analyse(fake(n=n, seed=n, freq=freq), market, fake(seed=99, freq=freq)))
            assert set(d.day_setup) <= set(dt.SETUPS)
            for hold in (1, 3):
                for mode in (None, "open", "stop"):
                    p = dt.day_plan(d, market.cost_per_side, 0.75, hold, mode, 500_000, 1.0)
                    assert p.stop < p.entry
                    if p.target is not None:
                        assert p.entry < p.target <= p.target2
                    t = p.levels
                    for col in ("p_target", "p_stop", "p_both", "p_time"):
                        assert t[col].dropna().between(0, 100).all()
                    full = t[t.n > 0]
                    assert ((full.p_target + full.p_stop + full.p_both + full.p_time - 100).abs() < 1e-6).all()
                    assert (full.p_touch + 1e-9 >= full.p_target).all()   # hitting first implies touching
            dt.setup_history(d); dt.pivots(d)
    # a hand-built candle: target and stop both touched -> counted as a loss
    rows = [(100, 101, 99, 100)] * 30 + [(100, 100.5, 99.5, 100), (100, 110, 90, 100)]
    d = engine.analyse(_bars(rows), engine.PSX)
    s = dt.simulate(d, [len(d) - 2], 0.5, 0.5, 1, "open", 0.0)
    assert s.outcome.iloc[0] == "both" and s.ret.iloc[0] < 0
    # no look-ahead: odds for an earlier day don't change when later bars arrive
    df = fake(n=500, seed=11)
    a = dt.add_short_term(engine.analyse(df.iloc[:400], engine.PSX))
    b = dt.add_short_term(engine.analyse(df, engine.PSX))
    assert (a.day_setup.to_numpy() == b.day_setup.iloc[:400].to_numpy()).all()


def test_nullable_dtypes():
    """psxdata can return Float64/Int64 columns with pd.NA and missing volumes."""
    import daytrade as dt
    df = fake(n=300, seed=2)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype("Float64")
    df["volume"] = df["volume"].round().astype("Int64")
    df.loc[[50, 120, 299], "volume"] = None
    df.loc[[80], "high"] = None
    df["is_anomaly"] = pd.array([False] * 299 + [None], dtype="boolean")
    d = engine.analyse(df, engine.PSX, fake(seed=99))
    dd = dt.add_short_term(d)
    dt.day_plan(dd, 0.002, account=500_000); dt.setup_history(dd)
    engine.trade_plan(d, 500_000, 1.0); engine.backtest(d); engine.snapshot(d)


def test_holder():
    import daytrade as dt
    d = dt.add_short_term(engine.analyse(fake(n=700, seed=3), engine.PSX))
    c = d.close.iloc[-1]
    for buy, want in ((c * 0.95, "goal"), (c * 0.99, "profit"), (c * 1.04, "loss")):
        h = dt.holder_plan(d, buy, 100, 1.0, 3, 0.002, c * 0.96)
        assert h.status == want, (want, h.status)
        assert h.stop < h.close and h.breakeven > buy and h.goal_price > h.breakeven
        assert h.levels.level.is_unique and h.levels.p_target.dropna().between(0, 100).all()
    h = dt.holder_plan(d, c * 0.999, 0, 1.0, 3, 0.002, c * 0.96)
    assert h.status == "loss" and "after costs" in h.headline and "Slightly above" in h.headline
    h = dt.holder_plan(d, c * 0.99, 0, 1.0, 3, 0.002, c * 0.96, exit_warnings=3)
    assert h.tone == "sell" and "exit warning" in h.steps[0]


def test_plan_extras():
    d = engine.analyse(fake(seed=5), engine.PSX, fake(seed=99))
    p = engine.trade_plan(d, 500_000, 1.0)
    assert p.grade in ("A", "B", "C", "No trade") and len(p.management) >= 5
    sig = len(d) - 1 - p.signal_age if p.locked else len(d) - 1      # v4.18: levels belong to the signal candle
    assert p.max_chase > p.entry and p.buy_above > d.high.iloc[sig]
    free = engine.trade_plan(d, 500_000, 1.0, lock=False)
    assert free.buy_above > d.high.iloc[-1] and free.entry == d.close.iloc[-1]


def test_alerts():
    import tempfile, alerts
    alerts.STORE = os.path.join(tempfile.mkdtemp(), "a.json")
    prices = iter([dict(price=101, high=101.6, low=100.5), dict(price=102, high=102.2, low=100.5)])
    m = alerts.Manager(lambda mk, sym, since: next(prices))
    m.channels = alerts.Channels()
    w = alerts.Watch("TEST", "psx", 100, 102, 99)
    m.watches[w.id] = w                               # no background thread in this test
    assert m.check(w) == "near" and w.status == "watching"
    assert m.check(w) == "target" and w.status == "target"
    kinds = [e["kind"] for e in m.events]
    assert kinds == ["near", "target"]
    m2 = alerts.Manager(lambda mk, sym, since: dict(price=100, high=100, low=100))
    w2 = alerts.Watch("T2", "psx", 100, 102, 99, square_off_utc=1.0)
    assert m2.check(w2) == "square-off"
    up = iter([dict(price=104, high=104.5, low=103), dict(price=106, high=106.2, low=104)])
    m3 = alerts.Manager(lambda mk, sym, since: next(up))
    m3.channels = alerts.Channels()
    w3 = alerts.Watch("PAT", "psx", 100, 105, 95, kind="pattern", label="the falling wedge")
    assert m3.check(w3) == "near" and m3.check(w3) == "target"
    assert "breaking UP out of the falling wedge" in m3.events[-1]["text"]
    dn = alerts.Manager(lambda mk, sym, since: dict(price=94, high=96, low=94))
    dn.channels = alerts.Channels()
    w4 = alerts.Watch("PAT", "psx", 100, 105, 95, kind="pattern", label="the rising wedge")
    assert dn.check(w4) == "stop" and "breaking DOWN" in dn.events[-1]["text"]
    bz = alerts.Manager(lambda mk, sym, since: dict(price=5.99, high=6.05, low=5.98))
    bz.channels = alerts.Channels()
    w5 = alerts.Watch("DIP", "psx", 6.2, 6.18, 5.99, qty=16661, kind="buyzone")
    assert bz.check(w5) == "buy" and "dipped to your buy price" in bz.events[-1]["text"]
    t = alerts.utc_from_local("15:15", 5)
    import time as _t
    assert 0 < t - _t.time() <= 86400


def test_deepcheck():
    import deepcheck as dc
    for market, freq in [(engine.PSX, "B"), (engine.CRYPTO, "D")]:
        bench = fake(seed=99, freq=freq)
        for seed in range(5):
            for n in (40, 130, 700):
                d = engine.analyse(fake(n=n, seed=seed, freq=freq), market, bench)
                p = engine.trade_plan(d, 500_000, 1.0, market)
                # the trigger/chase contradiction is flagged, never silently shown
                assert p.trigger_conflict == (p.buy_above > p.max_chase)
                r = d.iloc[-1]
                ra = (p.entry - p.stop) / r.atr if r.atr > 0 else 2.0
                pt = dc.plan_trades(d, ra, p.time_stop_bars, market.cost_per_side)
                # one trade at a time: no overlapping holding periods
                if len(pt) > 1:
                    assert (pt.entry_date.iloc[1:].to_numpy() > pt.exit_date.iloc[:-1].to_numpy()).all()
                sim = dc.similar_days(d, market.cost_per_side)
                if sim.n:
                    assert len(sim.table) == 3 and sim.n >= 15
                    days = pd.to_datetime(sim.matches.date)
                    assert days.max() <= d.date.iloc[-1 - 20]          # every match has 20 known bars after it
                z = dc.volume_zones(d, p.stop)
                if len(z.profile):
                    assert abs(z.profile.share.sum() - 100) < 1e-6
                e = dc.recent_edge(pt, d)
                s = dc.streak_risk(pt.ret_pct.tolist(), 1.0)
                if s.ok:
                    assert s.losing_streak_bad >= s.losing_streak_typical and s.drawdown_bad >= s.drawdown_typical
                odds = __import__("daytrade").target_odds(d, d.score >= engine.BUY, ra, 1.5, p.time_stop_bars)
                rd = dc.readiness(d, p, odds, sim, z, e, engine.snapshot(d))
                assert rd.tone in ("buy", "wait", "sell") and rd.total == len(rd.checks)
                if r.score < engine.BUY:
                    assert rd.verdict == "Not a buy today"
    # similar_days must not peek: changing the last 20 bars' future can't change past matches' inputs
    d = engine.analyse(fake(n=700, seed=2), engine.PSX, fake(seed=99))
    a = dc.similar_days(d)
    assert a.n == 0 or pd.to_datetime(a.matches.date).max() < d.date.iloc[-20]


def test_news():
    import news, sample_news
    from datetime import datetime, timezone, timedelta
    cases = {
        "Meezan Bank posts record profit, announces interim dividend": ("positive", "high"),
        "SBP cuts policy rate by 100bps": ("positive", "high"),
        "SBP raises policy rate amid inflation concerns": ("negative", "high"),
        "KSE-100 plunges 1,200 points": ("negative", "high"),
        "Exchange hacked, funds stolen": ("negative", "high"),
        "PSX closes flat in thin trading": ("neutral", "low"),
    }
    for t, (sent, imp) in cases.items():
        s, _, i, _ = news.rate_headline(t)
        assert (s, i) == (sent, imp), (t, s, i)
    # RSS parsing strips the " - Source" suffix and reads dates
    items = news.parse_rss(sample_news.rss("company"))
    assert len(items) == 3 and all(it["published"] for it in items)
    assert not items[0]["title"].endswith("Business Recorder") and items[0]["source"] == "Business Recorder"
    assert news.parse_rss("not xml") == []
    # price reaction uses only the close before the headline and after it
    n = 60
    d = engine.analyse(fake(n=n, seed=1, freq="D").assign(
        date=pd.date_range(end=pd.Timestamp.now().normalize(), periods=n)), engine.CRYPTO)
    pub = datetime.now(timezone.utc) - timedelta(days=10)
    rx = news.price_reaction(d, pub)
    pk = pd.Timestamp(pub).tz_convert("Asia/Karachi").tz_localize(None).normalize()
    b = int(np.flatnonzero((d.date < pk).to_numpy())[-1])
    assert abs(rx["since_pct"] - (d.close.iloc[-1] / d.close.iloc[b] - 1) * 100) < 1e-9
    assert np.isnan(news.price_reaction(d, None)["since_pct"])
    # a headline newer than the last bar has no reaction yet
    assert np.isnan(news.price_reaction(d, datetime.now(timezone.utc) + timedelta(days=2))["since_pct"])
    # mood, duplicates and readiness checks
    tb = news.build(items + items, d)
    assert len(tb) == 3
    m = news.mood(tb)
    assert -100 <= m.score <= 100 and m.pos + m.neg + m.neu == 3
    assert news.mood(news.build([], d)).label == "No recent news"
    bad = [dict(title="Company posts net loss, plant shutdown", link="x", source="S",
                published=datetime.now(timezone.utc) - timedelta(hours=5))]
    tb_bad = news.build(bad, d)
    ck = news.readiness_checks(news.mood(tb_bad), news.Mood(), news.Mood(), tb_bad, False)
    assert ck[0][1] == "fail"
    # AI ratings: bad JSON is ignored, good JSON overrides the word list
    assert news.ai_rate(tb, "X", lambda p: "sorry") == {}
    good = news.ai_rate(tb, "X", lambda p: '[{"id": "%s", "sentiment": "negative", "impact": "low", "why": "w"}]' % tb.id.iloc[0])
    tb2 = news.build(items, d, good)
    assert tb2.set_index("id").loc[tb.id.iloc[0], "sentiment"] == "negative"
    assert news.queries("crypto", "BTC", "BTC")["company"].startswith('"Bitcoin"')


def test_patterns():
    import patterns as pt, shapes
    for name, pts in shapes.SHAPES.items():
        for sd in range(3):
            d = engine.analyse(shapes.from_path(pts, seed=sd), engine.PSX)
            found = pt.detect(d)
            assert found and found[0].name == name, (name, sd, [p.name for p in found])
            p = found[0]
            assert p.status == ("up" if pt.INFO[name][0] > 0 else "down"), (name, p.status)
            assert (p.target > d.close.iloc[-1]) == (p.status == "up"), name
            assert np.isfinite(p.invalid)
    # no look-ahead: pivots and patterns at bar t match a cut at bar t
    d = engine.analyse(fake(n=500, seed=4), engine.PSX)
    full = pt.pivots(d)
    for t in (150, 260, 380, 499):
        cut = d.iloc[:t + 1]
        a = [(q.i, q.kind) for q in full if q.confirm <= t]
        b = [(q.i, q.kind) for q in pt.pivots(cut)]
        assert a == b, t
        assert [(x.name, x.status, round(x.target, 6)) for x in pt.detect(d, t, full)] == \
               [(x.name, x.status, round(x.target, 6)) for x in pt.detect(cut)], t
    # pivots alternate high / low
    kinds = [q.kind for q in full]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))
    lv = pt.levels(d, full)
    close = d.close.iloc[-1]
    assert all((L.price < close) == (L.kind == "support") and L.touches >= 2 for L in lv)
    h = pt.history(d)
    tb = pt.history_table(h)
    assert set(tb.columns) >= {"pattern", "seen", "target_first_pct"}
    for n in (5, 25, 60):
        d2 = engine.analyse(fake(n=n, seed=1), engine.PSX)
        pt.detect(d2); pt.levels(d2); pt.history(d2)
    assert set(pt.GUIDE) == set(pt.INFO) - {"Broadening pattern"}
    # recognised BEFORE the breakout, with sane early-warning numbers
    for name, pts in shapes.FORMING.items():
        for sd in range(3):
            d = engine.analyse(shapes.from_path(pts, seed=sd), engine.PSX)
            found = [p for p in pt.detect(d) if p.name == name]
            assert found, (name, sd, [p.name for p in pt.detect(d)])
            p = found[0]
            assert p.status == "forming", (name, sd, p.status)
            w = pt.watch(d, p, float(d.score.iloc[-1]))
            c = d.close.iloc[-1]
            if np.isfinite(p.trigger_up):
                assert p.trigger_up > c and w.dist_up_pct > 0
            if np.isfinite(p.trigger_down):
                assert p.trigger_down < c and w.dist_dn_pct < 0
            assert w.lean in (-1, 0, 1) and all(sg in (-1, 0, 1) for _, sg in w.clues)
            if np.isfinite(w.maturity):
                assert 0 <= w.maturity <= 100
    # early detection still never looks ahead
    d = engine.analyse(fake(n=400, seed=7), engine.PSX)
    full = pt.pivots(d)
    a = pt._atr(d)
    for t in range(120, 400, 37):
        cut = d.iloc[:t + 1]
        p1, p2 = pt.provisional(d, t, full, a), pt.provisional(cut, t, pt.pivots(cut), pt._atr(cut))
        assert (p1 is None) == (p2 is None) and (p1 is None or (p1.i, p1.kind) == (p2.i, p2.kind)), t


def test_planner():
    import planner as pl
    # the user's example: 100k at 5.99, sell at 6.18, 0.2% per side
    sh = pl.shares_for(100_000, 5.99, cost_pct=0.2)
    assert sh == 16661 and sh * 5.99 * 1.002 <= 100_000
    net, costs = pl.net_result(sh, 5.99, 6.18, 0.2)
    assert abs(net - (sh * 0.19 - costs)) < 1e-6 and 2700 < net < 2800
    px_ = pl.sell_price_for_profit(sh, 5.99, 2000, 0.2, 0.01)
    assert pl.net_result(sh, 5.99, px_, 0.2)[0] >= 2000 > pl.net_result(sh, 5.99, px_ - 0.01, 0.2)[0]
    assert pl.shares_for(100_000, 5.99, lot=500) % 500 == 0
    # replay: exact outcomes on a hand-made path
    df = pd.DataFrame(dict(date=pd.bdate_range("2025-01-01", periods=6),
                           open=[10, 10, 10.1, 10.2, 10.0, 9.0], high=[10, 10.1, 10.6, 10.3, 10.1, 9.1],
                           low=[10, 9.9, 10.0, 10.0, 9.4, 8.9], close=[10, 10, 10.5, 10.1, 9.5, 9.0]))
    r = pl.replay(df, [0], 5.0, 5.0, 4, 0.0)           # buy 10.0 at bar 1; 10.5 reached on bar 2
    assert r.outcome.iloc[0] == "target" and r.bars.iloc[0] == 2 and abs(r.ret_pct.iloc[0] - 5) < 1e-9
    r = pl.replay(df, [2], 5.0, 5.0, 3, 0.0)           # buy 10.2 at bar 3; stop 9.69 hit on bar 4
    assert r.outcome.iloc[0] == "stop"
    d = engine.analyse(fake(n=600, seed=11, start=6.0), engine.PSX, fake(seed=99))
    for style, sell, stop, hold in (("quick", 6.18, 5.80, 5), ("long", 7.2, 5.1, 120)):
        p = pl.build(d, 100_000, 5.99, sell, stop, hold, 0.2, style)
        assert p.tone in ("buy", "wait", "sell") and len(p.odds) >= 2 and p.profit > 0 > p.loss
        assert (p.odds.cases > 0).any()
        ok = p.odds.dropna()
        assert ((ok.target_pct + ok.stop_pct + ok.time_pct - 100).abs() < 1e-6).all()
    assert pl.build(d, 100_000, 5.99, 6.0, 5.9, 5, 0.2).verdict == "The target doesn't cover the costs"


def test_cycles():
    import cycles
    # hand-made path: high 10, dip to 9.6 (buy order 4% below = 9.6), recover to 9.9 (+3% = 9.888)
    n = 30
    o = np.full(n, 10.0); h = np.full(n, 10.05); l = np.full(n, 9.95); c = np.full(n, 10.0)
    o[22], h[22], l[22], c[22] = 9.9, 9.9, 9.55, 9.6      # dips through the buy order
    o[23], h[23], l[23], c[23] = 9.62, 9.95, 9.6, 9.9     # reaches the target
    df = pd.DataFrame(dict(date=pd.bdate_range("2025-01-01", periods=n), open=o, high=h, low=l, close=c,
                           score=0.0, sma200=np.nan))
    r = cycles.run(df, 100_000, 4.0, 3.0, sl_pct=0, lookback=20, cost_pct=0.0, trend_filter=False, avoid_exit=False)
    assert len(r.cycles) >= 1
    first = r.cycles[0]
    assert first.buy_i == 22 and abs(first.buy - 10.05 * 0.96) < 1e-9 and first.reason == "target"
    assert first.sell_i == 23 and abs(first.sell - first.buy * 1.03) < 1e-9
    assert abs(first.pnl - first.shares * (first.sell - first.buy)) < 1e-6
    # stop counts first when both are hit in one bar
    o2, h2, l2 = o.copy(), h.copy(), l.copy()
    h2[23], l2[23] = 10.5, 9.0
    r2 = cycles.run(df.assign(open=o2, high=h2, low=l2), 100_000, 4.0, 3.0, sl_pct=5, lookback=20,
                    cost_pct=0.0, trend_filter=False, avoid_exit=False)
    assert r2.cycles[0].reason == "stop"
    # no look-ahead: trades that finished before bar t are the same when the data stops at t
    d = engine.analyse(fake(n=600, seed=11, start=6.0), engine.PSX, fake(seed=99))
    full = cycles.run(d, 100_000, 4, 3, 8, 20)
    t = 450
    cut = cycles.run(d.iloc[:t + 1], 100_000, 4, 3, 8, 20)
    a = [(x.buy_i, x.sell_i, round(x.pnl, 6)) for x in full.cycles if x.sell_i <= t]
    b = [(x.buy_i, x.sell_i, round(x.pnl, 6)) for x in cut.cycles]
    assert a == b
    # one position at a time
    for x, y in zip(full.cycles, full.cycles[1:]):
        assert y.buy_i > x.sell_i
    assert np.isfinite(full.next_buy) or full.open is not None or not full.filter_ok
    g = cycles.grid(d, 100_000, dips=(3, 5), tps=(2, 4), sl_pct=8, max_bars=20)
    assert len(g) == 4 and set(g.columns) >= {"dip", "tp", "total"}
    tb = cycles.table(full, d)
    assert len(tb) == len(full.cycles) + (1 if full.open else 0)
    sig = cycles.run(d, 100_000, 4, 3, 8, 20, entry="signal")
    for x in sig.cycles:
        assert d.score.iloc[x.buy_i - 1] >= engine.BUY


def test_briefing():
    import tempfile, datetime as dt
    os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "b.json")
    import importlib, briefing as bf
    importlib.reload(bf)
    seed = lambda s: sum(map(ord, s)) % 97
    fetch = lambda sym, y: fake(n=500 if sym != "NEWCO" else 20, seed=seed(sym))
    bench = lambda y: fake(n=500, seed=5)[["date", "close"]]
    s = bf.Settings(include_news=False)
    b = bf.run(s, fetch, bench, ["LUCK", "MEBL", "SYS", "ENGRO", "HUBC", "NEWCO"])
    assert len(b.rows) == 5 and b.failed == ["NEWCO"]
    text = bf.compose(b, s)
    assert text.startswith("MIZAN morning briefing") and "READY TO BUY" in text and "not financial advice" in text
    sec = bf.sections(b, s)
    assert all((sec["ready"].ready_tone == "buy")) and all(sec["patterns"].pat_status == "forming")
    assert (sec["patterns"].pattern != "Broadening pattern").all()
    # schedule: weekdays only for PSX, within 3 hours after the set time, once a day
    s.enabled, s.time = True, "09:00"
    mon = dt.datetime(2026, 11, 23, 9, 5, tzinfo=bf.PKT)
    assert bf.due(s, mon) and not bf.due(s, mon.replace(hour=8, minute=55))
    assert not bf.due(s, mon.replace(hour=12, minute=30))
    assert not bf.due(s, dt.datetime(2026, 11, 28, 9, 5, tzinfo=bf.PKT))           # Saturday
    s.market = "crypto"
    assert bf.due(s, dt.datetime(2026, 11, 28, 9, 5, tzinfo=bf.PKT))
    s.last_sent = "2026-11-28"
    assert not bf.due(s, dt.datetime(2026, 11, 28, 9, 5, tzinfo=bf.PKT))
    s.enabled = False
    assert not bf.due(s, mon)
    # run_and_send without channels saves the result and marks today as sent
    s2 = bf.Settings(enabled=True, include_news=False)
    _, text2, sent = bf.run_and_send(s2, __import__("alerts").Channels(), fetch, bench, ["LUCK", "SYS"])
    assert sent == ["No message channel set up"]
    s3, last = bf.load()
    assert last["rows"] and last["text"] == text2 and s3.last_sent == dt.datetime.now(bf.PKT).strftime("%Y-%m-%d")
    # with news (offline fixtures) and a phone notification (mocked)
    import news, sample_news, alerts
    from unittest import mock
    old_search, old_co = news.search, news.psx_company
    news.search, news.psx_company = sample_news.fake_search, (lambda sym: (sym + " Co", ""))
    try:
        ch = alerts.Channels(ntfy_topic="mizan-test", app_url="https://x.streamlit.app")
        with mock.patch("alerts.requests.post") as post:
            post.return_value.ok = True
            b4, text4, sent4 = bf.run_and_send(bf.Settings(), ch, fetch, bench, ["LUCK", "SYS", "HUBC"])
            payload = post.call_args[1]["json"]
        assert "NEWS TODAY" in text4 and "SBP cuts policy rate" in text4
        assert sent4 == ["Phone notification: sent"]
        assert payload["topic"] == "mizan-test" and payload["title"].startswith("Mizan:")
        assert payload["click"] == "https://x.streamlit.app" and "NEWS TODAY" in payload["message"]
        assert bf.load()[1]["news"]["economy"]["headlines"]
    finally:
        news.search, news.psx_company = old_search, old_co
    # evening schedule: own switch, own time, own once-a-day mark
    se = bf.Settings(evening_enabled=True, evening_time="16:30")
    assert bf.due_evening(se, mon.replace(hour=16, minute=40)) and not bf.due_evening(se, mon)
    assert not bf.due(se, mon) and not bf.due_evening(bf.Settings(), mon.replace(hour=16, minute=40))
    se.evening_last_sent = "2026-11-23"
    assert not bf.due_evening(se, mon.replace(hour=16, minute=40))
    # evening briefing: reviews the last saved board against today's live high/low, then plans tomorrow
    live_calls = []
    def live_fn(mk, sym, since):
        live_calls.append(sym)
        return dict(price=10_000.0, high=10_000.0, low=0.01, time=0, source="TEST")   # every TP and stop touched
    sv = bf.Settings(include_news=False)
    bf.run_and_send(sv, __import__("alerts").Channels(), fetch, bench, ["LUCK", "SYS", "HUBC", "MEBL", "ENGRO"])
    be, te, se_ = bf.run_evening(sv, __import__("alerts").Channels(), fetch, bench, ["LUCK", "SYS", "HUBC"],
                                 live_fn=live_fn)
    assert te.startswith("MIZAN evening briefing") and "TODAY'S RESULT" in te and "PLAN FOR THE NEXT SESSION" in te
    assert "Today:" in te and live_calls and se_ == ["No message channel set up"]
    assert bf.load()[1].get("kind") == "evening"
    assert bf.review(None, sv)[0][0].startswith("TODAY'S RESULT: no earlier scan")
    # profit goal in the morning message
    sg = bf.Settings(include_news=False, profit_goal=500.0, capital=50_000.0)
    bg = bf.run(sg, fetch, bench, ["LUCK", "MEBL", "SYS", "ENGRO", "HUBC"])
    tg = bf.compose(bg, sg)
    assert "QUICK TRADES" in tg and ("PKR 500 profit" in tg or "for a PKR 500 profit" in tg)
    # all PSX: every row is labelled, non-Shariah ones are tagged in the message
    import data as _d
    old_set, old_uni = _d.shariah_set, _d.psx_universe
    _d.shariah_set = lambda: {"LUCK", "MEBL"}
    try:
        sa = bf.Settings(include_news=False, universe="ALL")
        ba = bf.run(sa, fetch, bench, ["LUCK", "MEBL", "SYS"])
        assert {r["symbol"]: r["shariah"] for r in ba.rows} == {"LUCK": "Shariah", "MEBL": "Shariah",
                                                                "SYS": "Non-Shariah"}
        assert ba.universe == "ALL" and "all stocks (Shariah and non-Shariah)" in bf.compose(ba, sa)
        assert _d.shariah_label("sys", {"LUCK"}) == "Non-Shariah" and _d.shariah_label("X", set()) == "Unknown"
    finally:
        _d.shariah_set, _d.psx_universe = old_set, old_uni
    # crypto list names key the boards
    assert bf.universe_name(bf.Settings(market="crypto", crypto_list="BINANCE_ALL")) == "All Binance spot"
    assert bf.universe_name(bf.Settings(market="crypto")) == "Major coins"
    # a one-line alert gets a clean title; urgent alerts use top priority
    with mock.patch("alerts.requests.post") as post:
        post.return_value.ok = True
        alerts.send(alerts.Channels(ntfy_topic="t"), "MIZAN: LUCK hit your target 860.", call=True)
        j = post.call_args[1]["json"]
    assert j["title"] == "Mizan alert" and j["message"].startswith("LUCK hit") and j["priority"] == 5


def test_board():
    import board
    import daytrade
    # reliable pick: prefers the often-hit target that keeps >= half the best average
    lv = pd.DataFrame(dict(tp_atr=[0.5, 1.0, 1.5], n=[100, 100, 100], avg=[0.30, 0.50, 0.55],
                           p_target=[62.0, 41.0, 12.0], lo=[50, 30, 6], p_stop=[30, 50, 70], p_both=[0, 0, 0]))
    assert board.reliable_pick(lv).tp_atr == 0.5
    lv.loc[0, "avg"] = 0.2                          # below half of 0.55 -> next most reliable
    assert board.reliable_pick(lv).tp_atr == 1.0
    assert board.reliable_pick(lv.assign(avg=-1.0)) is None
    # money after costs, whole shares
    assert board.shares(50_000, 100, 0.002) == 499
    assert abs(board.pnl(10, 100, 110, 0.0) - 100) < 1e-9
    rows = pd.DataFrame([
        dict(symbol="A", qt_setup="Momentum", qt_tone="buy", qt_mode="open", qt_entry=100, qt_stop=95, qt_target=103,
             qt_tp_pct=3, qt_sl_pct=5, qt_p=55, qt_lo=45, qt_p_stop=40, qt_avg=0.4, qt_n=80, qt_from="same setup",
             close=100, dip_buy=97, dip_sell=100, dip_gap=-3, dip_ok=True, dip_holding=False, dip_total=5000,
             dip_trades=12, dip_win=75, dip_cap=100_000),
        dict(symbol="B", qt_setup="Momentum", qt_tone="buy", qt_mode="open", qt_entry=50, qt_stop=48, qt_target=51,
             qt_tp_pct=2, qt_sl_pct=4, qt_p=50, qt_lo=40, qt_p_stop=45, qt_avg=0.004, qt_n=80, qt_from="all days",
             close=50, dip_buy=45, dip_sell=47, dip_gap=-10, dip_ok=True, dip_holding=False, dip_total=900,
             dip_trades=5, dip_win=60, dip_cap=100_000),
        dict(symbol="C", qt_setup="Weak (avoid buying)", qt_tone="avoid", qt_mode="open", qt_entry=20, qt_stop=19,
             qt_target=float("nan"), qt_tp_pct=float("nan"), qt_sl_pct=5, qt_p=float("nan"), qt_lo=float("nan"),
             qt_p_stop=float("nan"), qt_avg=float("nan"), qt_n=0, qt_from="all days", close=20, dip_buy=19,
             dip_sell=19.5, dip_gap=-5, dip_ok=False, dip_holding=False, dip_total=-10, dip_trades=4,
             dip_win=25, dip_cap=100_000)])
    q = board.quick_board(rows, 50_000, 0.002)
    assert q.edge.tolist() == [True, False, False]          # B's +0.00% average is no edge
    assert q.why_not.iloc[1] == "Average too small to matter" and "stay out" in q.why_not.iloc[2]
    assert q.profit.iloc[0] > 0 > q.loss.iloc[0]
    assert board.view(q, board.PLAN_TYPES[1], board.SHOWS[0]).symbol.tolist() == ["A"]
    assert len(board.view(q, board.PLAN_TYPES[1], board.SHOWS[2])) == 3
    dp = board.dip_board(rows, 50_000, 0.002, near_pct=4)
    assert dp.edge.tolist() == [True, True, False]
    assert board.view(dp, board.PLAN_TYPES[0], board.SHOWS[0]).symbol.tolist() == ["A"]   # B is 10% away
    assert abs(dp.dip_past.iloc[0] - 2500) < 1e-6                                       # scaled to 50k
    # live status
    r = q.iloc[0]
    assert board.live_status(r, board.PLAN_TYPES[1], dict(price=101, high=103.5, low=99)) == "Target touched"
    assert board.live_status(r, board.PLAN_TYPES[1], dict(price=96, high=101, low=94)) == "Stop touched"
    assert board.live_status(r, board.PLAN_TYPES[1], dict(error="x")) == "No live price"
    r = dp.iloc[0]
    assert board.live_status(r, board.PLAN_TYPES[0], dict(price=99, high=99.5, low=96.5)).startswith("Bought at")
    assert board.live_status(r, board.PLAN_TYPES[0], dict(price=99, high=99.5, low=98)).startswith("Waiting")
    # live board: action per plan, sorting, profit goal
    QT, DP = board.PLAN_TYPES[1], board.PLAN_TYPES[0]
    assert board.live_action(QT, "open", 100, 103, 95, dict(price=100.3, high=100.5, low=99.5))[1] == "buy"
    assert board.live_action(QT, "open", 100, 103, 95, dict(price=102, high=102, low=101))[0].startswith("Above buy")
    assert board.live_action(QT, "open", 100, 103, 95, dict(price=103, high=103.2, low=100))[1] == "tp"
    assert board.live_action(QT, "open", 100, 103, 95, dict(price=94, high=100, low=94))[1] == "stop"
    assert board.live_action(QT, "stop", 100, 103, 95, dict(price=98, high=99, low=97))[0].startswith("Wait: buy only")
    assert board.live_action(QT, "open", 100, 103, 95, dict(error="x")) == ("No live price", "none")
    assert board.live_action(DP, "limit", 97, 100, 89, dict(price=99, high=99.5, low=98))[1] == "wait"
    assert board.live_action(DP, "limit", 97, 100, 89, dict(price=97.3, high=98, low=97.2))[1] == "buy"
    assert board.live_action(DP, "limit", 97, 100, 89, dict(price=98, high=98, low=96.5))[0].startswith("Filled")
    lb = board.live_board(q.iloc[:2], QT, {"A": dict(price=103.5, high=103.5, low=100, source="T"),
                                          "B": dict(price=50.1, high=50.2, low=49.9, source="T")}, 0.002)
    assert lb.symbol.tolist() == ["A", "B"] and lb.tone.tolist() == ["tp", "buy"]
    assert abs(lb.chg_pct.iloc[0] - 3.5) < 1e-9 and lb.t_low.iloc[0] == 100
    qg = board.apply_goal(q.iloc[:1], QT, 500, 0.002, "psx")
    assert 499.0 <= qg.profit.iloc[0] < 506 and qg.qt_target.iloc[0] > 100   # TP sized for ~PKR 500 after costs
    assert bool(qg.goal_ok.iloc[0]) and abs(qg.tested_tp_pct.iloc[0] - 3) < 1e-9   # 499 sh: +1.4% < tested +3%
    g = board.live_board(qg, QT, {"A": dict(price=100, high=100, low=100)}, 0.002)
    assert g.vs_tested.iloc[0] == "Within tested move" and abs(g.tp.iloc[0] - qg.qt_target.iloc[0]) < 1e-9
    qg = board.apply_goal(q.iloc[:1], QT, 5000, 0.002, "psx")
    assert not bool(qg.goal_ok.iloc[0])
    assert board.live_board(qg, QT, {}, 0.002).vs_tested.iloc[0] == "Bigger than tested move"
    dg = board.apply_goal(dp.iloc[:1], DP, 1000, 0.002, "psx")
    assert 999 <= dg.profit.iloc[0] < 1010 and "goal_ok" in dg
    assert board.apply_goal(q, QT, 0, 0.002) is q                              # 0 = keep tested targets
    # day review for the evening briefing
    rv = board.day_review(q.iloc[:2], QT, {"A": dict(price=103.5, high=103.5, low=100),
                                          "B": dict(price=47, high=50, low=47)}, 0.002)
    assert [x for x, _ in rv["tp"]] == ["A"] and [x for x, _ in rv["stop"]] == ["B"]
    assert rv["tp"][0][1] > 0 > rv["stop"][0][1]
    ss = board.session_start("psx", kt0 := pd.Timestamp("2026-11-26 13:00", tz="Asia/Karachi"))
    assert pd.Timestamp(ss, unit="s", tz="UTC").tz_convert("Asia/Karachi").hour == 9
    # Shariah tag in board messages
    tl = board.text(q.iloc[:1].assign(shariah="Non-Shariah"), QT, "PKR", engine.px)
    assert "[NON-SHARIAH]" in tl[0]
    assert board.live_board(dp.iloc[:1], DP, {}, 0.002).tone.iloc[0] == "none"
    kt = lambda s: pd.Timestamp(s, tz="Asia/Karachi")
    assert board.market_open("psx", kt("2026-11-26 10:00")) and not board.market_open("psx", kt("2026-11-26 16:00"))
    assert not board.market_open("psx", kt("2026-11-28 11:00")) and board.market_open("crypto")
    lines = board.text(board.view(q, board.PLAN_TYPES[1], board.SHOWS[0]), board.PLAN_TYPES[1], "PKR", engine.px)
    assert lines and "A (momentum)" in lines[0] and "PKR" in lines[0]
    # a real day plan produces the flat fields the board needs
    d = daytrade.add_short_term(engine.analyse(fake(600, seed=3)))
    f = board.quick_fields(daytrade.day_plan(d))
    assert {"qt_setup", "qt_entry", "qt_stop", "qt_p", "qt_avg", "qt_n"} <= set(f)
    assert f["qt_stop"] < f["qt_entry"]
    # price ranges, penny list, liquidity
    rows2 = rows.assign(avg_value=[5e6, 1e5, float("nan")])
    assert board.in_range(rows2, None, 30).symbol.tolist() == ["C"]
    assert board.in_range(rows2, 30, 60).symbol.tolist() == ["B"]
    assert board.in_range(rows2, 40, None).symbol.tolist() == ["A", "B"]
    assert board.in_range(rows2, None, None, 1e6).symbol.tolist() == ["A", "C"]   # unknown value is kept
    assert board.liquidity(1e5) == "Thin" and board.liquidity(5e6) == "Fair" and board.liquidity(5e7) == "Good"
    assert board.liquidity(float("nan")) == "Unknown"
    pl = board.penny_list(rows2, 60, 50_000, 0.002, 4)
    assert set(pl.symbol) == {"B", "C"} and pl.symbol.iloc[0] == "B"             # B has a dip edge, so first
    assert bool(pl.set_index("symbol").dip_edge["B"]) and not pl.set_index("symbol").quick_edge["B"]
    assert board.penny_list(rows2, 1, 50_000, 0.002, 4).empty
    print("ok: order board")


def test_validation_and_record():
    import board, daytrade, tempfile, importlib
    QT = board.PLAN_TYPES[1]
    base = dict(qt_setup="Momentum", qt_tone="buy", qt_mode="open", qt_entry=100.0, qt_stop=96.0, qt_target=104.0,
                qt_tp_pct=4.0, qt_sl_pct=4.0, qt_p=52.0, qt_lo=40.0, qt_p_stop=30.0, qt_avg=0.4, qt_n=80,
                qt_from="same setup", close=100.0, avg_value=2e7, qt_recent_n=25, qt_recent_p=48.0,
                qt_recent_avg=0.3, ctx_above200=True, ctx_rsi2=60.0, qt_blocked="")
    rows = pd.DataFrame([dict(base, symbol="GOOD"),
                         dict(base, symbol="HUGE", qt_target=120.6, qt_tp_pct=20.6, qt_p=30.0),  # like GEMMEL
                         dict(base, symbol="STALE", qt_recent_avg=-0.5, qt_recent_p=20.0),
                         dict(base, symbol="DOWN", ctx_above200=False),
                         dict(base, symbol="THIN", avg_value=3e5),
                         dict(base, symbol="BLOCK", qt_blocked="R1"),
                         dict(base, symbol="OLD", qt_recent_avg=float("nan"), qt_recent_p=float("nan"))])
    q = board.validate(board.quick_board(rows, 50_000, 0.002), "psx", True)
    assert q.set_index("symbol").valid.to_dict() == dict(GOOD=True, HUGE=False, STALE=False, DOWN=False,
                                                          THIN=False, BLOCK=False, OLD=False)
    why = q.set_index("symbol").val_why
    assert "daily price limit" in why["HUGE"] and "recent" in why["STALE"] and "re-scan" in why["OLD"]
    assert q.set_index("symbol").checks_passed["GOOD"] == "11/11"
    assert not board.validate(board.quick_board(rows.iloc[:1], 50_000, 0.002), "psx", False).valid.iloc[0]
    # outcome of the next session
    o = board.next_bar_outcome
    assert o(100, 104, 96, "open", 101, 106, 100, 105, 0)[0] == "Target hit"        # TP moves with the open
    assert abs(o(100, 104, 96, "open", 101, 106, 100, 105, 0)[1] - 100 * (105 / 101 - 1)) < 1e-9
    assert o(100, 104, 96, "open", 100, 101, 95, 99, 0)[0] == "Stop hit"
    assert o(100, 104, 96, "open", 100, 105, 95, 99, 0)[0] == "Stop (both touched)"
    assert o(100, 104, 96, "open", 100, 102, 99, 101, 0) == ("Closed at the close", 1.0000000000000009) or \
        o(100, 104, 96, "open", 100, 102, 99, 101, 0)[0] == "Closed at the close"
    assert o(100, 104, 96, "stop", 98, 99.5, 97, 99, 0)[0] == "Not triggered"
    # quick_fields never picks a target beyond the price limit and records the recent check
    d = daytrade.add_short_term(engine.analyse(fake(600, seed=3)))
    f = board.quick_fields(daytrade.day_plan(d), d, "psx", 0.002)
    assert {"qt_recent_n", "qt_recent_avg", "ctx_above200", "qt_blocked"} <= set(f)
    assert not (f["qt_tp_pct"] > board.PRICE_LIMIT["psx"])
    # journal: saved from a scan, checked against the next candle, summarised
    os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "j.json")
    import briefing as bf
    importlib.reload(bf)
    saved = dict(when="2026-11-25 09:00", market="psx", universe="KMIALLSHR", market_up=True,
                 rows=[dict(r, date="2026-11-24") for r in rows.to_dict("records")])
    bf.save(bf.Settings(), saved)
    j = bf.journal()
    assert len(j) == 7 and sum(e["valid"] for e in j) == 1
    bf.save(bf.Settings(), saved)
    assert len(bf.journal()) == 7                                         # no duplicates
    bars = {"GOOD": ("2026-11-25", 100, 105, 99.5, 104.5), "HUGE": ("2026-11-25", 100, 103, 95, 96)}
    j = bf.journal_check(lambda mk, sym, after: bars.get(sym, ("2026-11-25", 100, 101, 99, 100.5)))
    r = {e["symbol"]: e["result"] for e in j}
    assert r["GOOD"] == "Target hit" and r["HUGE"] == "Stop hit" and r["THIN"] == "Closed at the close"
    sv = bf.journal_summary(j, 50_000, True)
    assert sv["traded"] == 1 and sv["hit_rate"] == 100 and sv["money"] > 0
    sa = bf.journal_summary(j, 50_000, False)
    assert sa["traded"] == 7 and sa["target"] == 1 and sa["stop"] == 1
    assert bf.track_record_lines(j, 50_000, "psx")[0].startswith("TRACK RECORD")
    assert bf.journal_check(lambda mk, sym, after: None)                  # already checked ones stay
    # older scans without a candle date get one from the scan time
    assert bf._bar_date(dict(when="2026-11-23 09:00", market="psx"), {}) == "2026-11-20"   # Monday -> Friday
    assert bf._bar_date(dict(when="2026-11-24 16:40", market="psx"), {}) == "2026-11-24"
    # next_bar finds the candle after the signal
    df = fake(30, seed=2)
    after = str(df.date.iloc[10].date())
    nb = bf.next_bar("psx", "X", after, lambda sym, y: df)
    assert pd.Timestamp(nb[0]) == df.date.iloc[11] and bf.next_bar("psx", "X", str(df.date.iloc[-1].date()),
                                                                     lambda sym, y: df) is None
    # momentum tier: a strong mover that fails validation but has a big average still gets listed
    mrow = pd.DataFrame([dict(base, symbol="KCL", qt_setup="Breakout continuation", qt_p=30.0, qt_avg=0.95,
                              qt_tp_pct=8.43, qt_target=108.43, avg_value=2e6, ctx_above200=True),
                         dict(base, symbol="WEAKMO", qt_setup="Squeeze (range tightening)", qt_p=30.0, qt_avg=0.95)])
    mq = board.validate(board.quick_board(mrow, 50_000, 0.002), "psx", True)
    assert mq.tier.tolist() == ["Momentum (high risk)", ""]
    both = board.tier_filter(pd.concat([q, mq]), board.TIERS[1])
    assert both.tier.tolist()[0] == "Validated" and "Momentum (high risk)" in both.tier.tolist()
    assert board.tier_filter(pd.concat([q, mq]), board.TIERS[0]).symbol.tolist() == ["GOOD"]
    # the three real stocks from 26 Nov 2026 (all closed at the +10% upper limit)
    L = board.PRICE_LIMIT["psx"]
    kcl = o(217.04, 235.34, 203.31, "open", 238.74, 238.74, 238.74, 238.74, 0.002, L)   # opened locked
    assert kcl[0] == "Opened locked at the upper limit" and np.isnan(kcl[1])
    ideal = o(46.55, 49.35, 42.35, "open", 47.00, 51.21, 47.00, 51.21, 0.002, L)        # TP = 47 + 2.80
    assert ideal[0] == "Target hit" and ideal[1] > 5.5
    natm = o(97.33, 112.93, 89.53, "open", 101.0, 107.06, 101.0, 107.06, 0.002, L)       # TP +16% can't hit
    assert natm[0] == "Closed at the close" and 5 < natm[1] < 6
    lk = board.live_action(QT, "open", 217.04, 235.34, 203.31, dict(price=238.74, high=238.74, low=238.74), L)
    assert lk[0].startswith("Locked at the upper limit")
    print("ok: validation and track record")


def test_safe_penny():
    import board, daytrade
    # costs: the per-share minimum brokerage dominates on penny shares
    assert abs(board.penny_cost(100) - 0.002) < 1e-12
    assert abs(board.penny_cost(2.0) - (0.03 / 2 + 0.0005)) < 1e-12        # 1.55% a side at PKR 2
    # a penny plan: picks the most reliable small target with a positive average after penny costs
    from unittest import mock
    d = daytrade.add_short_term(engine.analyse(fake(400, seed=4, start=6)))
    dp = daytrade.day_plan(d)
    dp.tone, dp.entry, dp.atr, dp.entry_mode = "buy", 5.0, 0.25, "open"
    tbl = pd.DataFrame(dict(tp_atr=[0.2, 0.3, 0.4], tp_pct=[1.0, 1.5, 2.0], n=[80, 80, 80],
                            p_target=[70.0, 62.0, 50.0], avg=[-0.1, 0.4, 0.6], p_stop=[20.0, 25.0, 35.0],
                            p_both=[0.0, 0.0, 0.0]))
    fxt = pd.DataFrame(dict(tp_atr=[0.2, 0.3, 0.4, 0.6], tp_pct=[1.0, 1.5, 2.0, 3.0], n=[80] * 4,
                            p_target=[75.0, 66.0, 52.0, 35.0], avg=[0.1, 0.35, 0.3, 0.2], p_stop=[15.0, 22.0, 30.0, 45.0],
                            p_both=[0.0] * 4))
    with mock.patch("daytrade.odds_table", side_effect=lambda d_, i_, lv, *a, **k: fxt if len(lv) == 4 else tbl) as ot:
        found = board.penny_fields(d, dp, "psx")
        assert abs(ot.call_args[0][6] - board.penny_cost(5.0)) < 1e-12           # tested with penny costs
        assert abs(ot.call_args_list[0][0][2][1] - 1.5 / 100 * 5.0 / 0.25) < 1e-12  # +1.5% expressed in ATRs
    assert found["pn_fx15_p"] == 66.0 and found["pn_fx15_avg"] == 0.35 and found["pn_fx30_ps"] == 45.0
    assert found["pn_p"] == 62.0 and found["pn_tp"] == 5.08 and found["pn_stop"] == 4.85   # 0.3 ATR, tick-rounded
    assert found["pn_stop"] < found["pn_entry"] < found["pn_tp"] and found["pn_avg"] > 0
    assert not np.isfinite(board.penny_fields(d, dp, "crypto")["pn_tp"])
    # sizing: never lose more than the max-loss % of the amount; failed checks explained
    base = dict(close=5.0, pn_entry=5.0, pn_tp=5.25, pn_stop=4.92, pn_tp_pct=5.0, pn_sl_pct=1.6, pn_p=62.0,
                pn_p_stop=25.0, pn_avg=0.5, pn_n=60, pn_mode="open", avg_value=5e6, ctx_above50=True,
                qt_setup="Momentum")
    rows = pd.DataFrame([dict(base, symbol="SAFE"), dict(base, symbol="RISKY", pn_p=40.0),
                         dict(base, symbol="NONSH", shariah="Non-Shariah"), dict(base, symbol="BIG", close=25.0),
                         dict(base, symbol="THIN", avg_value=2e5)])
    rows.loc[rows.symbol != "NONSH", "shariah"] = "Shariah"
    sp = board.safe_penny(rows, 50_000, 10.0, 1.0)
    assert set(sp.symbol) == {"SAFE", "RISKY", "NONSH", "THIN"}                # BIG is not a penny stock
    t = sp.set_index("symbol")
    assert t.safe.to_dict() == dict(SAFE=True, RISKY=False, NONSH=False, THIN=False)
    assert abs(t.loss["SAFE"]) <= 500 + 1e-6 and t.profit["SAFE"] > 0       # 1% of 50,000
    assert t.invest["SAFE"] <= 50_000 and "Target hit first" in t.safe_why["RISKY"] and "Shariah" in t.safe_why["NONSH"]
    g = t.guide["SAFE"]
    assert "LIMIT BUY" in g and "LIMIT SELL at 5.25" in g and "4.92" in g and "15:20" in g
    assert t.expected["SAFE"] > 0
    poor = board.safe_penny(rows.iloc[:1].assign(pn_tp=5.12, pn_stop=4.85), 50_000, 10.0, 1.0)
    assert not poor.safe.iloc[0] and "Expected profit" in poor.safe_why.iloc[0]   # PKR 127 win vs 500 loss
    assert t.buy_max["SAFE"] == 5.02
    # a fixed +1.5% target for every stock, with that target's own tested odds
    fx_rows = rows.assign(pn_fx15_p=[70.0, 70.0, 70.0, 70.0, 70.0], pn_fx15_ps=20.0, pn_fx15_avg=0.4, pn_fx15_n=50)
    f15 = board.safe_penny(fx_rows, 50_000, None, 1.0, target_pct=1.5).set_index("symbol")
    assert f15.pn_tp["SAFE"] == 5.08 and f15.pn_p["SAFE"] == 70.0 and abs(f15.pn_tp_pct["SAFE"] - 1.6) < 1e-9
    assert board.safe_penny(rows, 50_000, None, 1.0, target_pct=1.5).empty          # old scan: no fixed odds
    assert board.TARGET_CHOICES[2] == "+1.5%"
    # every price: BIG (PKR 25) is included when no penny limit is set
    allp = board.safe_penny(rows, 50_000, None, 1.0).set_index("symbol")
    assert "BIG" in allp.index and allp.safe["BIG"]
    # a stock that closed at the upper limit (like KCL / IDEAL / NATM on 26 Nov) is not safe for an open buy
    lk = board.safe_penny(rows.iloc[:1].assign(chg_pct=10.0), 50_000, None, 1.0)
    assert not lk.safe.iloc[0] and "upper limit" in lk.safe_why.iloc[0]
    assert "by 12:00" in board.order_guide(t.loc["SAFE"].rename("SAFE").to_frame().T.assign(symbol="SAFE")
                                           .itertuples().__next__(), "12:00")
    # bigger minimum commission can kill the trade
    assert not board.safe_penny(rows.iloc[:1], 50_000, 10.0, 1.0, min_comm=0.10).safe.iloc[0]
    print("ok: safe penny")


def test_trading_skills_port():
    import burst, discipline
    # --- Momentum Burst: a quiet 12-day base, then a +6% day on 3x volume closing near the high
    n = 60
    dates = pd.bdate_range("2026-08-03", periods=n)
    close = np.r_[np.linspace(80, 100, n - 13), np.full(12, 100.0) + np.tile([0.4, -0.4], 6), 106.0]
    d = pd.DataFrame(dict(date=dates, open=close * 0.998, high=close * 1.006, low=close * 0.994, close=close,
                          volume=np.r_[np.full(n - 13, 200_000.0), np.full(12, 120_000.0), 400_000.0]))
    d.loc[n - 1, ["open", "high", "low"]] = [100.5, 106.3, 100.2]
    m = burst.score(d, market_up=True)
    assert m["mb_trigger"] == "4% breakout" and m["mb_rating"] in ("A", "A-") and m["mb_score"] >= 80, m
    assert m["mb_stop"] == 100.2 and 5 < m["mb_risk_pct"] < 6
    flat = d.copy()
    flat.loc[n - 1, ["close", "high"]] = [100.3, 100.6]
    assert burst.score(flat)["mb_trigger"] == "none"                         # no burst
    lock = d.copy()
    lock.loc[n - 1, ["close", "high"]] = [110.0, 110.0]
    assert "+10% limit" in burst.score(lock)["mb_flags"]
    assert burst.score(d.iloc[:10])["mb_rating"] == "Reject"                 # too little history
    # --- market health
    rows = pd.DataFrame(dict(ctx_above50=[True] * 7 + [False] * 3, ctx_above200=[True] * 6 + [False] * 4,
                             chg_pct=[1.0] * 6 + [-1.0] * 4))
    h = discipline.breadth(rows, True)
    assert abs(h["score"] - (0.35 * 70 + 0.25 * 60 + 0.2 * 60 + 0.2 * 100)) < 1e-9 and h["zone"] == "Healthy"
    h = discipline.breadth(rows.assign(ctx_above50=False, ctx_above200=False, chg_pct=-1.0), False)
    assert h["zone"] == "Critical" and h["exposure"] == 0
    assert discipline.breadth(rows[["chg_pct"]], None)["score"] == 60          # missing parts re-weighted
    # --- circuit breaker (account 250,000; 50,000 per trade)
    now = pd.Timestamp("2026-11-26 09:00", tz="Asia/Karachi")                  # Thursday
    cb = lambda tr: discipline.circuit_breaker(tr, 250_000, 50_000, now)
    assert cb([]).allowed
    assert cb([dict(day="2026-11-24", ret=1.2), dict(day="2026-11-25", ret=-1.0)]).allowed
    two = cb([dict(day="2026-11-24", ret=-1.0), dict(day="2026-11-25", ret=-1.0)])
    assert two.state == "COOLDOWN" and two.until == "Fri 27 Nov" and two.streak == 2
    big = cb([dict(day="2026-11-25", ret=-6.0), dict(day="2026-11-25", ret=1.0)])   # -2,500 = 1% -> fine
    assert big.allowed
    big = cb([dict(day="2026-11-25", ret=-11.0)])                                 # -5,500 = 2.2% of account
    assert big.allowed                                         # a daily halt ends the next trading day
    same = discipline.circuit_breaker([dict(day="2026-11-25", ret=-11.0)], 250_000, 50_000,
                                      pd.Timestamp("2026-11-25 14:00", tz="Asia/Karachi"))
    assert same.state == "HALTED" and same.until == "Thu 26 Nov"
    wk = cb([dict(day="2026-11-23", ret=-9.0), dict(day="2026-11-24", ret=1.0), dict(day="2026-11-25", ret=-17.0)])
    assert wk.state == "HALTED" and "week" in " ".join(wk.reasons)
    old = discipline.circuit_breaker([dict(day="2026-11-20", ret=-1.0), dict(day="2026-11-23", ret=-1.0)],
                                     250_000, 50_000, now)
    assert old.allowed                                                          # cooldown already over
    # --- pre-trade gate
    ok4 = [True] * len(discipline.CHECKLIST)
    assert discipline.gate(ok4, discipline.BreakerState(), dict(zone="Healthy"))[0] == "GO"
    assert discipline.gate(ok4[:-1] + [False], discipline.BreakerState(), dict(zone="Healthy"))[0] == "NO-GO"
    assert discipline.gate(ok4, two, dict(zone="Healthy"))[0] == "NO-GO"
    assert discipline.gate(ok4, discipline.BreakerState(), dict(zone="Critical"))[0] == "NO-GO"
    print("ok: trading-skills port (burst, health, breaker, gate)")


def test_analog_engine():
    import analog, board, daytrade
    # outcomes: bought at the next open; target / stop / close / locked-open
    d = pd.DataFrame(dict(date=pd.bdate_range("2026-01-05", periods=5), open=[100, 100, 100, 100, 111.0],
                          high=[101, 102, 101, 101, 111.0], low=[99, 99.5, 97, 99.8, 110.0],
                          close=[100, 101, 98, 100.5, 110.0], volume=1e6, atr=[2.0] * 5))
    R, H, S = analog.outcomes(d, (1.5,), 0.6, lambda c: 0.0)
    assert bool(H[0, 0]) and abs(R[0, 0] - 1.5) < 1e-9                       # day 1: high 102 ≥ 101.5
    assert bool(S[1, 0]) and abs(R[1, 0] - (98.8 / 100 - 1) * 100) < 1e-9   # day 2: low 97 ≤ 98.8
    assert not H[2, 0] and not S[2, 0] and abs(R[2, 0] - 0.5) < 1e-9       # day 3: closed at 100.5
    assert np.isnan(R[3, 0]) and np.isnan(R[4, 0])                          # locked open (110 ≥ 100.5*1.1), last day
    # features are finite on a normal history
    dd = daytrade.add_short_term(engine.analyse(fake(400, seed=2)))
    F = analog.features(dd)
    assert list(F.columns) == list(analog.FEATURES) and np.isfinite(F.iloc[-1].to_numpy()).all()
    sm = analog.samples(dd, "X", board.FIXED_TP, board.PENNY_SL_ATR, board.penny_cost)
    assert sm["X"].shape[1] == len(analog.FEATURES) and sm["R"].shape[1] == len(board.FIXED_TP)
    # a planted edge is found, and the out-of-sample check sees it
    rng = np.random.default_rng(0)
    n = 40_000
    X = rng.normal(size=(n, len(analog.FEATURES)))
    H = (rng.random((n, 1)) < np.where(X[:, :1] > 1.0, 0.75, 0.35))          # strong first feature -> wins
    part = dict(X=X, H=H, S=~H, R=np.where(H, 1.2, -1.0).astype(float),
                date=(np.datetime64("2024-01-01") + (np.arange(n) // 40)).astype("datetime64[D]"), today=X[0])
    pool = analog.Pool([part], (1.5,))
    hi = np.zeros(len(analog.FEATURES)); hi[0] = 2.0
    lo = np.zeros(len(analog.FEATURES)); lo[0] = -2.0
    assert pool.predict(hi)[1.5]["p"] > 60 > 40 > pool.predict(lo)[1.5]["p"]
    mc = pool.model_check()[1.5]
    assert mc["lift"] > 1.3 and mc["top_hit"] > mc["base_hit"], mc
    # pure noise: no lift
    noise = dict(part, H=rng.random((n, 1)) < 0.4)
    assert pool.__class__([noise], (1.5,)).model_check()[1.5]["lift"] < analog.MIN_LIFT
    # grades
    base = dict(close=50.0, pn_entry=50.0, pn_tp=50.8, pn_stop=49.2, pn_tp_pct=1.6, pn_sl_pct=1.6, pn_p=62.0,
                pn_p_stop=20.0, pn_avg=0.5, pn_n=60, pn_mode="open", avg_value=5e7, ctx_above50=True,
                shariah="Shariah", pn_fx15_p=62.0, pn_fx15_ps=20.0, pn_fx15_avg=0.5, pn_fx15_n=60,
                an15_p=64.0, an15_ps=20.0, an15_avg=0.4, an15_n=150, mb_rating="A")
    rows = pd.DataFrame([dict(base, symbol="TOP"), dict(base, symbol="NOBURST", mb_rating="Reject"),
                         dict(base, symbol="DISAGREE", an15_p=30.0, an15_avg=-0.3),
                         dict(base, symbol="FAILS", pn_fx15_p=30.0)])
    good_m = {"1.5": dict(lift=1.3)}
    gr = board.safe_penny(rows, 50_000, None, 1.0, target_pct=1.5, model=good_m).set_index("symbol").grade
    assert gr.to_dict() == dict(TOP="A+", NOBURST="A", DISAGREE="B", FAILS=""), gr.to_dict()
    weak = board.safe_penny(rows, 50_000, None, 1.0, target_pct=1.5, model={"1.5": dict(lift=1.0)})
    assert weak.set_index("symbol").grade["TOP"] == "A"                     # engine not useful -> no A+
    assert weak.symbol.iloc[0] in ("TOP", "NOBURST")                       # A grades sort first
    # the same plan on a PKR 5 stock: the per-share minimum commission eats a +1.5% target
    tiny = rows.iloc[:1].assign(close=5.0, pn_entry=5.0, pn_tp=5.08, pn_stop=4.92)
    assert board.safe_penny(tiny, 50_000, None, 1.0, target_pct=1.5, model=good_m).grade.iloc[0] == ""
    print("ok: analog engine")


def test_binance_list():
    import data as _d
    from unittest import mock
    info = {"symbols": [
        dict(symbol="BTCUSDT", baseAsset="BTC", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="SOLUSDT", baseAsset="SOL", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="USDCUSDT", baseAsset="USDC", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="DOGEUSDT", baseAsset="DOGE", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="BTCUPUSDT", baseAsset="BTCUP", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="ETHBTC", baseAsset="ETH", quoteAsset="BTC", status="TRADING", isSpotTradingAllowed=True),
        dict(symbol="OLDUSDT", baseAsset="OLD", quoteAsset="USDT", status="BREAK", isSpotTradingAllowed=True),
        dict(symbol="TINYUSDT", baseAsset="TINY", quoteAsset="USDT", status="TRADING", isSpotTradingAllowed=True)]}
    tick = [dict(symbol="BTCUSDT", quoteVolume="9e9"), dict(symbol="SOLUSDT", quoteVolume="2e9"),
            dict(symbol="USDCUSDT", quoteVolume="5e9"), dict(symbol="DOGEUSDT", quoteVolume="1e9"),
            dict(symbol="BTCUPUSDT", quoteVolume="5e7"), dict(symbol="TINYUSDT", quoteVolume="1000")]
    def get(url, **kw):
        r = mock.Mock()
        r.json.return_value = info if "exchangeInfo" in url else tick
        return r
    _d.clear_cache()
    with mock.patch("data.requests.get", side_effect=get):
        assert _d.binance_spot_usdt() == ["BTC", "SOL"]          # stable, meme, leveraged, thin, non-USDT dropped
        assert _d.crypto_universe("BINANCE_ALL") == ["BTC", "SOL"]
    _d.clear_cache()
    with mock.patch("data.requests.get", side_effect=OSError("offline")):
        assert _d.crypto_universe("BINANCE_ALL") == _d.CRYPTO_UNIVERSE   # falls back to the major coins
    _d.clear_cache()
    assert _d.crypto_universe("MAJOR") == _d.CRYPTO_UNIVERSE
    print("ok: binance list")


def test_plan_is_locked_to_the_signal_candle():
    """v4.18. The complaint: 'the entry was 0.23, then the coin fell and the entry became 0.12'. The plan used to
    be re-made from the latest price on every candle (and every live tick). Now it belongs to the candle the BUY
    started on: same entry / stop / targets for the whole signal, and a stopped signal stays stopped."""
    seen_open = seen_stop = seen_t1 = seen_none = seen_pause = 0
    for market, freq, start in [(engine.PSX, "B", 100.0), (engine.CRYPTO, "D", 0.00004)]:
        for seed in range(6):
            d = engine.analyse(fake(n=500, seed=seed, start=start, freq=freq), market)
            sc = d.score.to_numpy(float)
            levels, dead = {}, {}
            for k in range(60, len(d) + 1):
                sub = d.iloc[:k]
                p = engine.trade_plan(sub, 500_000, 1.0, market)
                if not (np.isfinite(sc[k - 1]) and sc[k - 1] >= engine.BUY):
                    assert p.grade == "No trade"                       # under Buy: never an entry today
                    if p.status == "NO SIGNAL":
                        assert not p.locked and "not an entry" in p.status_note
                        seen_none += 1
                        continue
                    assert p.status in ("PAUSED", "T1 HIT", "STOPPED", "EXPIRED")   # a short dip: same signal, on hold
                    gap = sc[k - 1 - engine.LOCK_GAP:k]
                    assert (gap >= engine.BUY).any() and gap[-1] > engine.SELL
                    seen_pause += 1
                assert p.locked and p.signal_date and p.status in ("NEW", "OPEN", "PAUSED", "T1 HIT", "STOPPED", "EXPIRED")
                key, lv = p.signal_date, (p.entry, p.stop, p.target1, p.target2, p.entry_zone, p.buy_above)
                assert levels.setdefault(key, lv) == lv, "levels moved inside one signal"
                assert p.signal_age == k - 1 - list(d.date.astype(str).str[:10]).index(key)
                if p.status == "NEW":
                    assert p.entry == float(sub.close.iloc[-1]) and p.signal_age == 0
                else:
                    first = engine.trade_plan(sub.iloc[:k - p.signal_age], 500_000, 1.0, market)
                    assert first.status == "NEW" and first.entry == p.entry and first.stop == p.stop
                if p.status in ("STOPPED", "T1 HIT", "EXPIRED"):
                    assert p.grade == "No trade"                       # a closed signal is never a buy again
                    assert dead.setdefault(key, p.status) == p.status  # and its outcome never changes
                    seen_stop += p.status == "STOPPED"; seen_t1 += p.status == "T1 HIT"
                    if p.status == "STOPPED":
                        assert "STOPPED OUT" in p.status_note and "Do not buy lower" in p.status_note
                        assert float(sub.low.iloc[k - p.signal_age:].min()) <= p.stop
                else:
                    assert key not in dead, "a closed signal came back to life"
                    seen_open += p.status != "PAUSED"
                # the old sliding plan is still there for internal use, and it is what used to be shown
                assert engine.trade_plan(sub, 500_000, 1.0, market, lock=False).entry == float(sub.close.iloc[-1])
    assert min(seen_open, seen_stop, seen_t1, seen_none, seen_pause) > 0
    # with no signal, the plan says what became of the last one
    d = engine.analyse(pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                                                "PORTAL_long_1d.csv")), engine.CRYPTO)
    p = engine.trade_plan(d, 1000, 1.0, engine.CRYPTO)
    assert p.status == "NO SIGNAL" and p.last_signal.startswith("Last signal: 2026-12-09") and "target 1" in p.last_signal
    print("ok: plan locked to the signal candle")


if __name__ == "__main__":
    test_plan_is_locked_to_the_signal_candle()
    test_all(); test_no_lookahead(); test_candles(); test_learn(); test_accuracy()
    test_daytrade(); test_nullable_dtypes(); test_holder(); test_plan_extras(); test_alerts()
    test_deepcheck(); test_news(); test_patterns(); test_planner(); test_cycles(); test_briefing()
    test_board(); test_binance_list(); test_validation_and_record(); test_safe_penny(); test_trading_skills_port(); test_analog_engine()
    print("All engine tests passed.")
