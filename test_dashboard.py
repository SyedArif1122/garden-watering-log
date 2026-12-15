"""Offline tests for the advanced dashboard, portfolio maths and Binance order validation.

Run:  python tests/test_dashboard.py      (no network, no API keys, made-up prices)
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
os.environ["MIZAN_PORTFOLIO_FILE"] = os.path.join(tempfile.mkdtemp(), "portfolio.json")
os.environ["MIZAN_ALERTS_FILE"] = os.path.join(tempfile.mkdtemp(), "alerts.json")
os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "briefing.json")
os.environ["MIZAN_JOURNAL"] = os.path.join(tempfile.mkdtemp(), "signals.json")

import math

import numpy as np
import pandas as pd

import binance_spot as bs
import portfolio as pf


def ok(what):
    print("ok:", what)


# ---------------------------------------------------------------- position sizing
z = pf.position_size(100_000, 0.5, 100.0, 95.0, 110.0, cost_per_side=0.0)
assert z.qty == 100 and abs(z.actual_risk - 500) < 1e-9, z            # 500 / 5 = 100 shares
z = pf.position_size(100_000, 0.5, 100.0, 95.0, 110.0, cost_per_side=0.002)
assert z.qty == 92 and z.actual_risk <= 500, z                          # costs shrink the size
assert abs(z.rr - ((10 - 0.002 * 210) / (5 + 0.002 * 195))) < 1e-9
z = pf.position_size(100_000, 2.0, 100.0, 95.0, max_risk_amount=500)    # PKR 500 hard cap
assert z.risk_amount == 500 and z.qty == 100
z = pf.position_size(100_000, 0.5, 100.0, 99.9, max_pos_pct=25)         # tight stop -> capped by position size
assert z.capped_by == "max position" and z.qty == 250, z
z = pf.position_size(100_000, 0.5, 100.0, 101.0)
assert z.qty == 0 and "below entry" in z.reason
z = pf.position_size(1000, 1, 50_000, 49_000, fractional=True, step=0.00001, min_notional=5)
assert math.isclose(z.qty, 0.01, rel_tol=1e-9) and z.actual_risk <= 10
z = pf.position_size(100, 0.5, 50_000, 49_000, fractional=True, step=0.00001, min_notional=50)
assert z.qty == 0 and "minimum" in z.reason, z
ok("position sizing (PKR 500 cap, costs, caps, lot step, min notional)")

# ---------------------------------------------------------------- journal & stats
book = pf.empty_book()
a = pf.add_trade(book, "psx", "MEBL", 100, 200, 195, 210, fees=40, opened="2026-11-02T10:00:00+05:00")
b = pf.add_trade(book, "psx", "LUCK", 50, 1000, 980, 1030, opened="2026-11-03T10:00:00+05:00")
c = pf.add_trade(book, "psx", "SYS", 10, 500, 490, opened="2026-11-04T10:00:00+05:00")
pf.close_trade(book, a["id"], 210, 40, closed="2026-11-05T15:00:00+05:00")   # +1000 - 80 = 920
pf.close_trade(book, b["id"], 980, 0, closed="2026-11-06T15:00:00+05:00")    # -1000
tr = pf.trades_frame(book)
s, curve = pf.stats(tr, "psx", 100_000)
assert s.closed == 2 and s.open == 1 and s.wins == 1 and s.win_rate == 50
assert math.isclose(s.realized, -80) and math.isclose(s.open_risk, 100)
assert math.isclose(s.max_dd, 1000) and math.isclose(curve.equity.iloc[-1], 99_920)
assert math.isclose(tr.set_index("id").loc[a["id"], "r_multiple"], 920 / 500)
try:
    pf.add_trade(book, "psx", "X", 1, 100, 101)
    raise AssertionError("stop above entry accepted")
except ValueError:
    pass
pf.save(book)
assert pf.load()["trades"][0]["symbol"] == "MEBL"
ok("journal, realised P&L, R-multiples, win rate, drawdown, save/load")

dd, ddp = pf.max_drawdown(pd.Series([100, 120, 90, 130, 117]))
assert dd == 30 and math.isclose(ddp, 25)
assert math.isnan(pf.combined_total(1000, 10, 0)) and pf.combined_total(1000, 0, 0) == 1000
assert pf.combined_total(1000, 10, 280) == 3800
ok("drawdown and PKR/USDT conversion (never guesses a rate)")

# ---------------------------------------------------------------- holdings
pf.add_holding(book, "psx", "mebl", 100, 200, "manual")
val = pf.valuation(book["holdings"], {("psx", "MEBL"): {"price": 210, "source": "TEST", "time": 0}})
assert val.upnl.iloc[0] == 1000 and val.upnl_pct.iloc[0] == 5
val = pf.valuation(book["holdings"], {})
assert np.isnan(val.value.iloc[0]) and val.price_source.iloc[0] == "unavailable"
stmt = pd.DataFrame({"Scrip": ["MEBL", "LUCK", ""], "Free Balance": ["1,000", "50", "3"], "Avg Rate": [210.5, 900, 1]})
p = pf.parse_statement(stmt)
assert list(p.symbol) == ["MEBL", "LUCK"] and p.qty.iloc[0] == 1000 and p.avg_cost.iloc[0] == 210.5
bh = pf.binance_holdings([{"asset": "BTC", "free": "0.01", "locked": "0"}, {"asset": "DUST", "free": "1", "locked": "0"},
                          {"asset": "USDT", "free": "50", "locked": "5"}], {"BTC": 60000, "DUST": 0.0001})
assert [r["symbol"] for r in bh] == ["BTC", "USDT"] and bh[1]["qty"] == 55
book["holdings"] += bh
pf.save(book)
assert all(h["source"] != "binance" for h in pf.load()["holdings"])
ok("holdings valuation, Meezan statement parsing, Binance rows never saved to disk")

# ---------------------------------------------------------------- Binance validation (pure, no network)
RULES = {"symbol": "BTCUSDT", "baseAsset": "BTC", "quoteAsset": "USDT", "orderTypes": ["LIMIT", "MARKET"],
         "filters": {"PRICE_FILTER": {"minPrice": "0.01", "maxPrice": "1000000", "tickSize": "0.01"},
                     "LOT_SIZE": {"minQty": "0.00001", "maxQty": "9000", "stepSize": "0.00001"},
                     "MARKET_LOT_SIZE": {"minQty": "0", "maxQty": "100", "stepSize": "0"},
                     "NOTIONAL": {"minNotional": "5", "applyMinToMarket": True, "maxNotional": "9000000",
                                  "applyMaxToMarket": False}}}
o = bs.validate_order(RULES, "buy", "limit", 0.000123456, 60000.129)
assert o["quantity"] == "0.00012" and o["price"] == "60000.12" and o["timeInForce"] == "GTC", o
o = bs.validate_order(RULES, "BUY", "MARKET", quote_qty=25, ref_price=60000)
assert o["quoteOrderQty"] == "25" and "quantity" not in o
o = bs.validate_order(RULES, "SELL", "MARKET", quantity=0.001, ref_price=60000)
assert o["quantity"] == "0.001" and o["type"] == "MARKET"
for bad, msg in [(dict(side="BUY", order_type="LIMIT", quantity=0.00005, price=60000), "minimum notional"),
                 (dict(side="BUY", order_type="LIMIT", quantity=0.000001, price=60000), "rounds to zero"),
                 (dict(side="BUY", order_type="STOP_LOSS", quantity=1, price=1), "Only LIMIT and MARKET"),
                 (dict(side="SHORT", order_type="LIMIT", quantity=1, price=1), "Only BUY and SELL"),
                 (dict(side="BUY", order_type="MARKET", quote_qty=3, ref_price=60000), "minimum notional"),
                 (dict(side="BUY", order_type="MARKET", quote_qty=30), "current market price")]:
    try:
        bs.validate_order(RULES, **bad)
        raise AssertionError(f"accepted bad order {bad}")
    except bs.BinanceSpotError as e:
        assert msg in str(e), (msg, str(e))
try:
    bs.check_balance({"canTrade": True, "balances": [{"asset": "USDT", "free": "10"}]}, RULES, "BUY", 0.001, 60)
    raise AssertionError("insufficient balance accepted")
except bs.BinanceSpotError as e:
    assert "Insufficient free USDT" in str(e)
try:
    bs._request("POST", "/sapi/v1/capital/withdraw/apply", "k", "s")
    raise AssertionError("withdraw endpoint reachable")
except bs.BinanceSpotError as e:
    assert "not permitted" in str(e)
ok("Binance order validation: tick/step rounding, min notional, market orders, balance, endpoint allow-list")

# ---------------------------------------------------------------- dashboard helpers
import dashboard
from test_engine import fake

T = {"BUY": "#16C784", "SELL": "#EA3943", "MUTED": "#8A97AB", "INK": "#0E141F", "PANEL": "#151D2B",
     "LINE": "#1F2A3B", "GRID": "#162030", "TEXT": "#E6EDF7", "GOLD": "#E8B931", "NEUTRAL": "#3A4556",
     "C1": "#338ced", "C2": "#e76624", "C3": "#9887ef", "C4": "#e24d8b"}
raw = fake(n=400, seed=3)
import engine
d = engine.analyse(raw, engine.PSX, None)
ind = dashboard.indicators(d, intraday=False)
ind["score"] = d.score.values
fig = dashboard.pro_chart(ind.tail(180).reset_index(drop=True), T,
                          overlays=["EMA 9", "EMA 20", "EMA 50", "EMA 200", "Bollinger", "VWAP"],
                          plan=engine.trade_plan(d, 100_000, 0.5), psx=True)
names = {t.name for t in fig.data}
assert {"Price", "EMA 9", "EMA 200", "Volume", "RSI 14", "MACD"} <= names, names
assert len(fig.layout.shapes) >= 4                                       # stop/target/entry lines + zone
intr = fake(n=300, seed=4)
intr["date"] = pd.date_range("2026-12-01", periods=300, freq="15min")
ii = dashboard.indicators(intr, intraday=True)
assert ii.vwap.notna().sum() > 250
assert dashboard.action_for("buy", "A", False) == "BUY" and dashboard.action_for("buy", "No trade", True) == "HOLD"
assert dashboard.action_for("sell", "A", True) == "SELL" and dashboard.action_for("wait", "C", False) == "WAIT"
ok("pro chart panels/overlays, session VWAP, BUY/SELL/HOLD/WAIT mapping")

# ---------------------------------------------------------------- full app (Streamlit AppTest, offline data)
import data
from streamlit.testing.v1 import AppTest
from test_signals import intraday
import news
import sample_news


def seed(s): return sum(map(ord, s)) % 97


def psx_hist(sym, years):
    df = fake(n=250 * years, seed=seed(sym)); df.attrs["source"] = "TEST"; return df


def crypto_hist(sym, years):
    base = data.crypto_base(sym)
    df = fake(n=365 * years, seed=seed(base), start=900, freq="D"); df.attrs.update(source="TEST", pair=f"{base}/USDT")
    return df


data.psx_universe = lambda index: ["LUCK", "MEBL", "OGDC", "SYS", "HUBC", "PPL", "MARI", "FFC"]
data.shariah_set = lambda: {"LUCK", "MEBL", "OGDC", "SYS", "HUBC"}
data.psx_history = psx_hist
data.psx_benchmark = lambda years: fake(n=250 * years, seed=5)[["date", "close"]]
data.crypto_history = crypto_hist
data.crypto_benchmark = lambda years: crypto_hist("BTC", years)[["date", "close"]]
data.live_price = lambda mk, sym, since=None: dict(price=100.0, high=101.0, low=99.0, time=0, source="TEST")
data.crypto_intraday = lambda sym, interval="15m", limit=1000: intraday(seed=seed(data.crypto_base(sym)), drift=0.0006)
data.psx_intraday = lambda sym: pd.DataFrame(dict(time=[1.7e9 + i * 300 for i in range(40)],
                                                  price=[100 + i * 0.03 for i in range(40)], volume=1000.0))
news.search = sample_news.fake_search
news.psx_company = lambda sym: (f"{sym} Company", "Test sector")
bs.ticker_24h = lambda live=True: [dict(symbol=f"{b}USDT", lastPrice="10", priceChangePercent=str(i - 5),
                                        quoteVolume=str(1e6 * (i + 1)), highPrice="11", lowPrice="9")
                                   for i, b in enumerate(["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "AVAX"])]
bs.symbol_rules = lambda symbol, live=False: dict(RULES, symbol=symbol)


def _mini():
    import time as _t
    bases = ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "AVAX"]
    df = pd.DataFrame(dict(base=bases, symbol=[b + "USDT" for b in bases], openPrice=10.0,
                           lastPrice=[10 + i * 0.1 - 0.3 for i in range(len(bases))], highPrice=11.0, lowPrice=9.0,
                           volume=1e6, quoteVolume=[1e6 * (i + 1) for i in range(len(bases))]))
    df.attrs["at"] = _t.time()
    return df.set_index("base")


data.crypto_tickers_mini = _mini
data.live_prices = lambda mk, syms, **kw: {s: dict(price=100.0, high=101.0, low=99.0, open=100.0, chg_pct=0.0, time=0,
                                            source="TEST bulk") for s in syms}
bs.ticker_price = lambda symbol, live=True: 60000.0


def check(at, what):
    assert not at.exception, (what, [e.value for e in at.exception])
    errs = [e.value for e in at.error]
    assert not errs, (what, errs)
    print("ok:", what)


at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
check(at, "app starts with the Dashboard tab (PSX)")
md = " ".join(m.value for m in at.markdown)
for needle in ("mz-status", "mz-kpis", "mz-act", "mz-live", "Pro snapshot",
               "PSX CLOSED" if "PSX OPEN" not in md else "PSX OPEN"):
    assert needle in md, needle
assert "PKR 500" in md
ok("dashboard command center rendered: status bar, KPIs, live cockpit, pro snapshot")

# Analyse one radar batch, then render the tables
# The first radar batch runs automatically on the first visit; run again to render its tables.
at.session_state["mz_dash_nav"] = "◎  Opportunity radar"
import time as _time
for _ in range(40):                       # the radar scans in a background thread: wait for its first batch
    at.run()
    if any(df.value.shape[0] > 0 for df in at.dataframe):
        break
    _time.sleep(0.5)
check(at, "radar analysed its first batch in the background")
md = " ".join(m.value for m in at.markdown)
assert "mz-counts" in md, "action counters missing"
assert any(df.value.shape[0] > 0 for df in at.dataframe), "radar table empty"
ok("radar results table with BUY/SELL/HOLD/WAIT counters")
assert any("Top setups" in str(getattr(t, "label", "")) for t in at.tabs), "Top setups radar tab missing"
assert "mz-breadth" in md, "market breadth line missing in the Top setups tab"
ok("radar: 🏆 Top setups tab with market breadth")

# Pro analysis view: rating, timeframes, setups
at.session_state["mz_dash_nav"] = "✦  Pro analysis"
at.run()
check(at, "pro analysis view")
md = " ".join(m.value for m in at.markdown)
assert "mz-tfs" in md and "Pro analysis" in md, "pro view pieces missing"

# Log the plan from the cockpit, add a manual holding
at.session_state["mz_dash_nav"] = "◉  Command center"
at.run()
md = " ".join(m.value for m in at.markdown)
assert "Top setups now" in md and "mz-breadth" in md, "upgraded Top setups panel missing"
assert "LIVE · " in md and "TEST bulk" in md, "Top setups header must name the live source and time"
ok("command center: live Top setups panel with breadth")
at.button(key="mz_log_plan").click().run()
check(at, "log plan to journal")
assert len(pf.load()["trades"]) >= 1

# Crypto market: heatmap + execution desk preview
at.sidebar.radio[0].set_value("Crypto (spot)").run()
check(at, "switch to crypto")
md = " ".join(m.value for m in at.markdown)
assert "Crypto heatmap" in md, "crypto heatmap missing"
at.session_state["mz_dash_nav"] = "⇄  Execution desk"
at.run()
at.number_input(key="mz_x_qty").set_value(0.001).run()
at.number_input(key="mz_x_price").set_value(60000.0).run()
check(at, "execution desk validated preview")
assert "ENDPOINT · TESTNET" in " ".join(m.value for m in at.markdown)
md = " ".join(m.value for m in at.markdown)
assert "BUY LIMIT" in md and "0.001 BTC" in md, "order preview missing"
assert at.button(key="mz_x_go").disabled, "submit must stay disabled without keys + confirmation"
ok("execution desk: validated preview, submit locked without keys and confirmation")
print("\nALL DASHBOARD TESTS PASSED")
