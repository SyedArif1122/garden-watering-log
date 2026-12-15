"""Offline UI smoke test with made-up prices. Run:  python tests/test_app.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)

import tempfile
os.environ["MIZAN_ALERTS_FILE"] = os.path.join(tempfile.mkdtemp(), "alerts.json")
os.environ["MIZAN_BRIEFING_FILE"] = os.path.join(tempfile.mkdtemp(), "briefing.json")
os.environ["MIZAN_JOURNAL"] = os.path.join(tempfile.mkdtemp(), "signals.json")
import data
from test_engine import fake
os.environ["MIZAN_EAGER_TABS"] = "1"          # v4 tabs are lazy; this legacy test needs them all
from streamlit.testing.v1 import AppTest

SIZES = {"NEWCO": 6, "YOUNG": 35, "MID": 130}


def seed(s): return sum(map(ord, s)) % 97

def psx_hist(sym, years):
    df = fake(n=SIZES.get(sym, 250 * years), seed=seed(sym)); df.attrs["source"] = "TEST"; return df

def crypto_hist(sym, years):
    base = data.crypto_base(sym)
    df = fake(n=365 * years, seed=seed(base), start=0.00003 if base == "PEPE" else 900, freq="D")
    df.attrs.update(source="TEST", pair=f"{base}/USDT"); return df

data.psx_universe = lambda index: ["LUCK", "MEBL", "MID", "NEWCO", "SYS", "YOUNG"]
data.psx_history = psx_hist
data.psx_benchmark = lambda years: fake(n=250 * years, seed=5)[["date", "close"]]
data.crypto_history = crypto_hist
data.crypto_benchmark = lambda years: crypto_hist("BTC", years)[["date", "close"]]
data.live_price = lambda mk, sym, since=None: dict(price=100.0, high=100.0, low=100.0, time=0, source="TEST")
from test_signals import intraday
import pandas as _pd
data.crypto_intraday = lambda sym, interval="15m", limit=1000: intraday(seed=seed(data.crypto_base(sym)), drift=0.0006)
data.psx_intraday = lambda sym: _pd.DataFrame(dict(time=[1.7e9 + i * 300 for i in range(12)],
                                                   price=[100 + i * 0.03 for i in range(12)], volume=1000.0))
import news, sample_news
news.search = sample_news.fake_search
news.psx_company = lambda sym: (f"{sym} Company", "Test sector")


def run(**kw):
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    return at

def ok(at, what):
    assert not at.exception, (what, at.exception)
    assert not at.error, (what, [e.value for e in at.error])
    print("ok:", what)


at = run(); ok(at, "PSX default view")
assert any("Day trade or short swing" in m.value for m in at.markdown), "day tab missing"
assert any("Should I take this trade" in m.value for m in at.markdown), "trade check tab missing"
assert any("Trade readiness" in m.value for m in at.markdown), "readiness card missing"
assert any("How to trade around news" in m.value for m in at.markdown), "news tab missing"
assert any("Chart patterns, support and resistance" in m.value for m in at.markdown), "patterns tab missing"
assert any("Pattern guide" in m.value for m in at.markdown), "pattern guide missing"
assert any("How to place this trade" in m.value for m in at.markdown), "planner missing"
assert any("BUY TODAY" in m.value or "WAIT</div>" in m.value or "AVOID / EXIT" in m.value for m in at.markdown), "today decision missing"
# zoom buttons: a period, then one step in (+) and one step out (−), on every candlestick chart
for zk in ("today", "sig", "pat", "cdl"):
    at.segmented_control(key=f"{zk}_zoom_w").set_value("6M").run(); ok(at, f"zoom {zk} 6M")
    assert at.session_state[f"{zk}_zoom"] == "6M"
    at.segmented_control(key=f"{zk}_zoom_w").set_value("+").run(); ok(at, f"zoom {zk} in")
    assert at.session_state[f"{zk}_zoom"] == "3M", at.session_state[f"{zk}_zoom"]
    at.segmented_control(key=f"{zk}_zoom_w").set_value("−").run()
    at.segmented_control(key=f"{zk}_zoom_w").set_value("−").run(); ok(at, f"zoom {zk} out")
    assert at.session_state[f"{zk}_zoom"] == "1Y", at.session_state[f"{zk}_zoom"]
at.segmented_control(key="today_zoom_w").set_value("1W").run()
at.segmented_control(key="today_zoom_w").set_value("+").run(); ok(at, "zoom in at the limit")
assert at.session_state["today_zoom"] == "1W"
at.segmented_control(key="today_zoom_w").set_value("All").run(); ok(at, "zoom all")
assert any("Technical rating for" in m.value for m in at.markdown), "technical rating card missing"
assert any("Scalping: very short trades" in m.value for m in at.markdown), "scalping tab missing"
next(b for b in at.button if b.label == "Run the briefing now").click().run(); ok(at, "briefing run")
assert any("Today's signals: entry, take profit, stop loss" in m.value for m in at.markdown), "signals panel missing"
assert any("Market timing" in m.value for m in at.markdown), "market timing missing"
assert "TODAY'S SIGNALS" in at.code[0].value and "MARKET TIMING" in at.code[0].value, "signals not in the message"
# made-up scans rarely pass the checks, so show hand-made passing signals to exercise the cards
import briefing as _bf, signals as _sg, test_signals as _ts
_real_cards = _bf.signal_cards
_bf.signal_cards = lambda rows_, s_, market, market_up=None, model=None: _sg.build(_ts.rows(), market, 0.002, 100_000, True)
at.run(); ok(at, "signals: cards")
assert any("BUY DAY" in m.value and "Stop loss (SL)" in m.value and "Take profit (TP)" in m.value
           for m in at.markdown), "signal card missing"
assert any("TAKE TODAY" in m.value for m in at.markdown) and any("Needs to break even" in m.value for m in at.markdown)
assert any(x.value.startswith("RISK BUDGET: take") for x in at.success), "risk budget line missing"
at.toggle(key="sg_one").set_value(False).run(); ok(at, "signals: every plan")
at.toggle(key="sg_strong").set_value(True).run(); ok(at, "signals: strong only")
at.toggle(key="sg_strong").set_value(False).run()
at.multiselect(key="sg_kinds").set_value(["Swing"]).run(); ok(at, "signals: swing only")
at.multiselect(key="sg_kinds").set_value([]).run(); ok(at, "signals: no type chosen")
at.button(key="sc_psx_live").click().run(); ok(at, "PSX scalp live check")
assert any("ENTER" in str(v) for df_ in at.dataframe for v in df_.value.get("do", [])), "live check result missing"
at.multiselect(key="sg_kinds").set_value(list(_sg.KINDS)).run()
at.slider(key="br_rb").set_value(0.5).run(); at.slider(key="br_mt").set_value(1).run()
next(b for b in at.button if b.label == "Save briefing settings").click().run(); ok(at, "risk budget settings saved")
assert _bf.load()[0].max_trades == 1 and _bf.load()[0].max_risk_pct == 0.5
at.run(); ok(at, "signals: one trade a day")
assert sum("TAKE TODAY" in m.value for m in at.markdown) <= 1
at.slider(key="br_rb").set_value(2.0).run(); at.slider(key="br_mt").set_value(3).run()
next(b for b in at.button if b.label == "Save briefing settings").click().run()
_bf.signal_cards = _real_cards
# call tracker: paste, read, save, check, delete
assert any("Call tracker: are the group" in m.value for m in at.markdown), "call tracker tab missing"
at.text_area(key="ct_text").set_value(_ts.MSG).run(); ok(at, "call tracker: message read")
assert any("4 calls read" in m.value for m in at.markdown), "calls not read"
assert any("two times" in w.value for w in at.warning), "break-even warning missing"
at.text_input(key="ct_src").set_value("Group A").run()
at.button(key="ct_save").click().run(); ok(at, "call tracker: saved")
assert any("Saved 4 new calls" in x.value for x in at.success)
at.button(key="ct_save").click().run(); ok(at, "call tracker: saved twice")
assert any("Saved 0 new calls" in x.value for x in at.success)
at.button(key="ct_check").click().run(); ok(at, "call tracker: checked")
assert any(m.label == "Calls saved" and str(m.value) == "4" for m in at.metric), "scoreboard missing"
at.text_area(key="ct_text").set_value("hello\nno calls here").run(); ok(at, "call tracker: nothing to read")
at.text_area(key="ct_text").set_value("").run()
at.button(key="ct_del").click().run(); ok(at, "call tracker: deleted")
at.run()
assert not any(m.label == "Calls saved" for m in at.metric)
at.run(); ok(at, "signals: back to the real scan")
assert any("Briefing from" in m.value for m in at.markdown), "briefing view missing"
assert any("Order board" in m.value for m in at.markdown), "order board missing"
for plan_ in ("Quick trades (next session)", "Dip orders"):
    at.radio(key="bd_plan").set_value(plan_).run(); ok(at, f"board {plan_}")
    for show_ in ("Best right now", "Every symbol with an edge", "Everything"):
        at.radio(key="bd_show").set_value(show_).run(); ok(at, f"board {plan_} / {show_}")
    next(b for b in at.button if b.label == "Check today's live prices").click().run(); ok(at, f"board live {plan_}")
assert any("Symbols scanned" in m.label for m in at.metric), "board metrics missing"
at.slider(key="bd_near").set_value(6.0).run(); ok(at, "board dip slider")
bk = next(r.key for r in at.radio if (r.key or "").startswith("bd_rng_")).removeprefix("bd_rng_")   # list default changed to ALL
at.radio(key=f"bd_rng_{bk}").set_value("Penny stocks").run(); ok(at, "board penny default")
at.number_input(key=f"bd_penny_{bk}").set_value(500.0).run(); ok(at, "board penny 500")
assert any("Penny stocks list" in m.value for m in at.markdown), "penny list missing"
at.radio(key="bd_plan").set_value("Quick trades (next session)").run(); ok(at, "penny quick trades")
at.radio(key=f"bd_rng_{bk}").set_value("Custom range").run()
at.number_input(key=f"bd_lo_{bk}").set_value(50.0).run()
at.number_input(key=f"bd_hi_{bk}").set_value(5000.0).run(); ok(at, "board custom range")
at.number_input(key=f"bd_hi_{bk}").set_value(1.0).run(); ok(at, "board custom range empty")
at.checkbox(key=f"bd_thin_{bk}").check().run(); ok(at, "board hide thin")
at.radio(key=f"bd_rng_{bk}").set_value("All prices").run(); ok(at, "board all prices")
assert any("Validated signals" in m.label for m in at.metric), "validated metric missing"
at.radio(key="bd_plan").set_value("Quick trades (next session)").run()
at.selectbox(key=f"bd_tier_{bk}").set_value("Every signal with an edge").run(); ok(at, "board all edge signals")
at.selectbox(key=f"bd_tier_{bk}").set_value("Validated only").run(); ok(at, "board validated only")
at.selectbox(key=f"bd_tier_{bk}").set_value("Validated + momentum (high risk)").run(); ok(at, "board momentum")
assert any("Small-profit day trades" in m.value for m in at.markdown), "small-profit panel missing"
at.radio(key=f"sp_rng_{bk}").set_value("Penny only").run()
at.number_input(key=f"sp_max_{bk}").set_value(50.0).run(); ok(at, "small profit penny only")
at.radio(key=f"sp_rng_{bk}").set_value("All prices").run(); ok(at, "small profit all prices")
at.select_slider(key=f"sp_ex_{bk}").set_value("12:00").run(); ok(at, "small profit half day")
assert any("Market health" in m.value for m in at.markdown), "market health missing"
assert any("Circuit breaker" in m.value for m in at.markdown), "circuit breaker missing"
assert any("Analog engine" in str(x.value) for x in list(at.success) + list(at.warning) + list(at.caption)), \
    "analog engine line missing"
at.toggle(key=f"sp_grade_{bk}").set_value(True).run(); ok(at, "grade A+/A only")
at.toggle(key=f"sp_grade_{bk}").set_value(False).run()
at.toggle(key=f"sp_burst_{bk}").set_value(True).run(); ok(at, "small profit burst only")
at.toggle(key=f"sp_burst_{bk}").set_value(False).run()
at.toggle(key=f"sp_prot_{bk}").set_value(False).run(); ok(at, "protection off")
at.toggle(key=f"sp_prot_{bk}").set_value(True).run(); ok(at, "protection on")
for t_ in ("Most reliable (auto)", "+1%", "+3%", "+1.5%"):
    at.selectbox(key=f"sp_tgt_{bk}").set_value(t_).run(); ok(at, f"small profit target {t_}")
at.slider(key=f"sp_loss_{bk}").set_value(0.5).run(); ok(at, "safe penny loss 0.5%")
at.number_input(key=f"sp_comm_{bk}").set_value(0.05).run(); ok(at, "safe penny commission")
assert any("Track record" in m.value for m in at.markdown), "track record missing"
next(b for b in at.button if b.label == "Check results with real prices").click().run(); ok(at, "track record check")
at.radio(key="tr_who").set_value("All signals with an edge").run(); ok(at, "track record all signals")
at.radio(key="tr_who").set_value("Momentum (high risk)").run(); ok(at, "track record momentum")
at.radio(key="tr_who").set_value("Small-profit day trades").run(); ok(at, "track record small profit")
at.select_slider(key="tr_days").set_value(3650).run(); ok(at, "track record all time")
at.selectbox(key=f"bd_tier_{bk}").set_value("Every signal with an edge").run()
assert any("Live board" in m.value for m in at.markdown), "live board missing"
assert any("What to do now" in str(df.value.columns.tolist()) or "action" in df.value.columns
           for df in at.dataframe), "live board table missing"
assert any("In the buy zone" in m.label for m in at.metric), "live board metrics missing"
at.number_input(key=f"bd_goal_{bk}").set_value(1000.0).run(); ok(at, "board profit goal 1000")
at.checkbox(key=f"bd_goal_ok_{bk}").uncheck().run(); ok(at, "board goal, show all")
assert any(any(c in ("vs_tested", "goal_txt") for c in df.value.columns) for df in at.dataframe), \
    "goal column missing"
at.number_input(key=f"bd_goal_{bk}").set_value(0.0).run(); ok(at, "board goal off")
at.toggle(key=f"lb_on_{bk}").set_value(False).run(); ok(at, "live board auto-refresh off")
at.radio(key="bd_plan").set_value("Dip orders").run(); ok(at, "live board dip orders")
next(b for b in at.button if b.label == "Evening review + plan for tomorrow").click().run(); ok(at, "evening review")
assert any("TODAY'S RESULT" in str(c.value) for c in at.code), "evening review text missing"
at.toggle(key="br_ev_en").set_value(True).run()
at.selectbox(key="br_stp").set_value("+2%").run()
at.number_input(key="br_goal").set_value(500.0).run()
at.toggle(key="br_en").set_value(True).run()
next(b for b in at.button if b.label == "Save briefing settings").click().run(); ok(at, "briefing save")
assert any("News today" in m.value for m in at.markdown), "briefing news missing"
import briefing as _bf
_s, _ = _bf.load()
assert _s.evening_enabled and _s.profit_goal == 500.0, "evening / goal settings not saved"
assert _s.small_tp_pct == 2.0, "small-profit target not saved"
# live price strip at the top, and the all-PSX list with Shariah labels
assert any("LIVE " in m.value for m in at.markdown), "live price strip missing"
at.toggle(key="live_top").set_value(False).run(); ok(at, "live strip off")
at.toggle(key="live_top").set_value(True).run()
data.shariah_set = lambda: {"LUCK", "MEBL"}
at.radio(key="psx_list").set_value("All PSX stocks (Shariah + non-Shariah)").run(); ok(at, "all PSX list")
assert any("Shariah status of" in m.value for m in at.markdown), "Shariah label missing"
next(b for b in at.button if b.label == "Run the briefing now").click().run(); ok(at, "briefing all PSX")
at.radio(key="psx_list").set_value("KMI-30 (top 30 Shariah stocks)").run(); ok(at, "back to KMI-30")
assert any("Get Mizan on your phone" in e.label for e in at.expander), "phone setup missing"
next(b for b in at.button if b.label.startswith("Use this topic")).click().run(); ok(at, "ntfy test button")
at.radio(key="pl_style").set_value("Long term (months)").run(); ok(at, "planner long term")
at.radio(key="pl_goal").set_value("Sell price").run(); ok(at, "planner sell price")
next(b for b in at.button if b.label.startswith("Watch this trade")).click().run(); ok(at, "planner watch")
at.radio(key="pl_style").set_value("Repeat: buy dips, take profit").run(); ok(at, "repeat mode")
assert any("Your next move" in m.value for m in at.markdown), "repeat next move missing"
at.radio(key="rp_tpby").set_value("Amount").run(); ok(at, "repeat by amount")
at.radio(key="rp_entry").set_value("On a Buy signal").run(); ok(at, "repeat on signal")
at.radio(key="rp_entry").set_value("When it dips from its recent high").run()
for b in at.button:
    if b.label.startswith("Call me"):
        b.click().run(); ok(at, "repeat alert"); break
at.radio(key="pl_style").set_value("Quick profit (a few days)").run()
assert any("record profit" in m.value for m in at.markdown), "headlines missing"
assert any("Big events in the news" in m.value for m in at.markdown), "news not in readiness"
at.number_input(key="h_qty_MEBL").set_value(500).run(); ok(at, "holder: quantity")
at.number_input(key="h_buy_MEBL").set_value(float(at.number_input(key="h_buy_MEBL").value) * 0.97).run(); ok(at, "holder: in profit")
at.number_input(key="h_buy_MEBL").set_value(float(at.number_input(key="h_buy_MEBL").value) * 1.1).run(); ok(at, "holder: in loss")
hb = next(b for b in at.button if b.key == "h_watch")
hb.click().run(); ok(at, "holder: watch position")
at.radio(key="dt_style").set_value("Short swing").run(); ok(at, "day tab: short swing")
at.selectbox(key="dt_entry").set_value("Buy-stop above today's high").run(); ok(at, "day tab: buy-stop")
at.radio(key="dt_sample").set_value("Every day (baseline)").run(); ok(at, "day tab: baseline sample")
at.radio(key="dt_style").set_value("One-day (sell same day)").run(); ok(at, "day tab: one-day")
start = next(b for b in at.button if b.key == "w_start")
if not start.disabled:
    start.click().run(); ok(at, "start watching")
ws = next(b for b in at.button if b.key == "watch_swing")
if not ws.disabled:
    ws.click().run(); ok(at, "watch swing button")
for sym in ("LUCK", "SYS", "MEBL"):        # find a symbol whose swing plan is tradeable
    at.sidebar.text_input[0].set_value(sym).run(); ok(at, f"PSX {sym}")
    ws = next(b for b in at.button if b.key == "watch_swing")
    if not ws.disabled:
        ws.click().run(); ok(at, f"watch swing button ({sym})"); break
at.sidebar.text_input[0].set_value("").run()
for sym in ("YOUNG", "MID", "NEWCO"):
    at.sidebar.text_input[0].set_value(sym).run(); ok(at, f"PSX {sym} ({SIZES[sym]} bars)")
at.sidebar.text_input[0].set_value("").run()
next(b for b in at.button if b.label.startswith("Scan")).click().run(); ok(at, "PSX scan")
assert any("Pattern watch" in m.value for m in at.markdown), "pattern watch missing"
assert any("Are the patterns accurate" in m.value for m in at.markdown), "pattern accuracy missing"
assert len(at.dataframe) >= 1
at.sidebar.checkbox[0].set_value(False).run(); ok(at, "PSX without market filter")

at.sidebar.radio[0].set_value("Crypto (spot)").run(); ok(at, "crypto default view")
at.sidebar.text_input[0].set_value("pepeusdt").run(); ok(at, "crypto tiny-price coin")
at.sidebar.text_input[0].set_value("").run()
next(b for b in at.button if b.label.startswith("Scan")).click().run(); ok(at, "crypto scan")
at.button(key="sc_go").click().run(); ok(at, "crypto scalp scan")
assert any("live scalp signal" in m.value for m in at.markdown), "scalp result missing"
assert any(c.value.startswith("SCALP SIGNALS (15m candles") for c in at.code), "scalp message missing"
at.selectbox(key="sc_itv").set_value("5m").run(); ok(at, "scalp 5m candles")
at.button(key="sc_go").click().run(); ok(at, "crypto scalp scan 5m")
at.button(key="sc_one").click().run(); ok(at, "scalp setups on one coin")
at.selectbox(key="sc_itv").set_value("15m").run()
next(r for r in at.radio if r.label == "Show").set_value("Day-trade setups").run(); ok(at, "scanner day setups")
data.binance_spot_usdt = lambda min_volume=0: ["BTC", "ETH", "SOL", "AVAX", "LINK", "NEAR", "SUI"]
at.radio(key="crypto_list").set_value("All Binance spot (filtered)").run(); ok(at, "crypto all Binance list")
assert any("7 Binance spot coins" in c.value for c in at.sidebar.caption), "Binance list size missing"
next(b for b in at.button if b.label == "Run the briefing now").click().run(); ok(at, "briefing all Binance")
at.radio(key="crypto_list").set_value("Major coins (20)").run(); ok(at, "crypto major list")

assert any("Was each signal right" in m.value for m in at.markdown), "accuracy list view missing"
at.sidebar.select_slider[0].set_value(2).run(); ok(at, "accuracy before a scan")
next(b for b in at.button if b.label.startswith("Measure accuracy")).click().run(); ok(at, "accuracy scan button")
at.sidebar.radio[0].set_value("PSX Shariah shares").run()
for sec in ("Technical analysis", "Fundamentals", "Top investors", "Pattern quiz", "Candle patterns"):
    next(r for r in at.radio if r.key == "learn_section").set_value(sec).run(); ok(at, f"Learn: {sec}")
at.sidebar.text_input[0].set_value("YOUNG").run()
next(r for r in at.radio if r.key == "learn_section").set_value("Top investors").run(); ok(at, "Learn: investors on a new listing")
next(r for r in at.radio if r.key == "learn_section").set_value("Pattern quiz").run()
q = next(r for r in at.radio if (r.key or "").startswith("quiz_pick_"))
q.set_value(at.session_state["quiz"]["key"]).run()
next(b for b in at.button if b.label == "Check answer").click().run(); ok(at, "quiz answer")
next(b for b in at.button if b.label == "Next pattern").click().run(); ok(at, "quiz next")

os.environ["MIZAN_PASSWORD"] = "1234"
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
assert len(at.tabs) == 0, "PIN gate should hide the app"
at.text_input[0].set_value("9999").run(); assert at.error and len(at.tabs) == 0
at.text_input[0].set_value("1234").run(); ok(at, "PIN gate"); assert len(at.tabs) >= 18
del os.environ["MIZAN_PASSWORD"]
print("All app tests passed.")
