"""Full-app test of the 🎯 Pro signals view (v4.3), offline with made-up prices.

    python tests/test_prodesk_app.py
"""
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.chdir(ROOT)
for k, f in (("MIZAN_PORTFOLIO_FILE", "portfolio.json"), ("MIZAN_ALERTS_FILE", "alerts.json"),
             ("MIZAN_BRIEFING_FILE", "briefing.json"), ("MIZAN_JOURNAL", "signals.json")):
    os.environ[k] = os.path.join(tempfile.mkdtemp(), f)

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import data  # noqa: E402
import markets  # noqa: E402
import news  # noqa: E402
import sample_news  # noqa: E402
from test_engine import fake  # noqa: E402
from test_signals import intraday  # noqa: E402


def seed(s): return sum(map(ord, s)) % 97


def psx_hist(sym, years):
    df = fake(n=250 * years, seed=seed(sym)); df.attrs["source"] = "TEST"; return df


def crypto_hist(sym, years):
    base = data.crypto_base(sym)
    df = fake(n=365 * years, seed=seed(base), start=900, freq="D"); df.attrs.update(source="TEST", pair=f"{base}/USDT")
    return df


BASES = ["BTC", "ETH", "SOL", "NVDAB", "TSLAB", "SPYB", "PAXG"]


def _mini():
    df = pd.DataFrame(dict(base=BASES, symbol=[b + "USDT" for b in BASES], openPrice=10.0,
                           lastPrice=[10 + i * 0.1 - 0.3 for i in range(len(BASES))], highPrice=11.0 + pd.Series(
                               range(len(BASES))) * 0.2, lowPrice=9.0, volume=1e6,
                           quoteVolume=[2e7 * (i + 1) for i in range(len(BASES))]))
    df.attrs["at"] = time.time()
    return df.set_index("base")


CAT = pd.DataFrame(dict(symbol=[b + "USDT" for b in BASES], tick=0.001, quote_vol=5e7,
                        cls=[markets.classify(b) for b in BASES], tags=[[]] * len(BASES)), index=BASES)

data.psx_universe = lambda index: ["LUCK", "MEBL", "OGDC", "SYS", "HUBC", "PPL", "MARI", "FFC"]
data.shariah_set = lambda: {"LUCK", "MEBL", "OGDC", "SYS", "HUBC"}
data.psx_sectors = lambda: {"LUCK": "Cement", "MEBL": "Banks", "OGDC": "Oil", "SYS": "Tech", "HUBC": "Power",
                            "PPL": "Oil", "MARI": "Oil", "FFC": "Fertilizer"}
data.psx_history = psx_hist
data.psx_benchmark = lambda years: fake(n=250 * years, seed=5)[["date", "close"]]
data.psx_screener = lambda: pd.DataFrame(dict(market_cap=[9e9, 8e9, 7e9, 6e9, 5e9, 4e9, 3e9, 2e9],
                                              volume_avg_30d=1e5, free_float=[40, 10, 50, 50, 50, 50, 50, 50],
                                              pe_ratio=8.0), index=["LUCK", "MEBL", "OGDC", "SYS", "HUBC", "PPL",
                                                                    "MARI", "FFC"])
data.psx_board = lambda: pd.DataFrame(dict(ldcp=100.0, current=[110, 101, 99, 100, 102, 100, 100, 100],
                                           open=100.0, volume=[1e6, 9e5, 1e4, 1e4, 1e4, 1e4, 1e4, 1e4]),
                                      index=["LUCK", "MEBL", "OGDC", "SYS", "HUBC", "PPL", "MARI", "FFC"])
data.crypto_history = crypto_hist
data.crypto_benchmark = lambda years: crypto_hist("BTC", years)[["date", "close"]]
data.live_price = lambda mk, sym, since=None: dict(price=100.0, high=101.0, low=99.0, time=0, source="TEST")
data.crypto_intraday = lambda sym, interval="15m", limit=1000: intraday(seed=seed(data.crypto_base(sym)), drift=0.0006)
data.psx_intraday = lambda sym: pd.DataFrame(dict(time=[1.7e9 + i * 300 for i in range(40)],
                                                  price=[100 + i * 0.03 for i in range(40)], volume=1000.0))
data.crypto_tickers_mini = _mini
data.binance_catalog = lambda: CAT
data.live_prices = lambda mk, syms, **kw: {s: dict(price=100.0, high=101.0, low=99.0, open=100.0, chg_pct=0.0, time=0,
                                                   source="TEST bulk") for s in syms}
news.search = sample_news.fake_search
news.psx_company = lambda sym: (f"{sym} Company", "Test sector")


def check(at, what):
    assert not at.exception, (what, [e.value for e in at.exception])
    errs = [e.value for e in at.error]
    assert not errs, (what, errs)
    print("ok:", what)


def wait_scan(at, label):
    for _ in range(120):
        at.run()
        md = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
        if "scanned ·" in md:
            return md
        time.sleep(0.5)
    raise AssertionError(f"{label}: scan never finished")


TAB = "🎯  Pro signals"
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
check(at, "app starts")
at.session_state["mz_dash_nav"] = TAB
at.run()
check(at, "Pro signals tab opens (PSX)")
md = wait_scan(at, "PSX")
check(at, "PSX pro-signal scan finished")
assert "7 GATES" in md and "PRO BUY" in md
assert any("Sector rotation" in m.value for m in at.markdown), "sector rotation missing"
assert any("Volume shockers" in c.value for c in at.caption), "board scan missing"
print("ok: PSX: gates, counts, sector rotation, volume shockers / locks")
at.text_input(key="mz_lab_sym").set_value("LUCK")
next(b for b in at.button if b.label == "Run the lab").click().run()
check(at, "Strategy Lab on PSX")
assert any("LUCK:" in m.value for m in at.markdown), "lab header missing (PSX)"
print("ok: v4.12 Strategy Lab (PSX)")
at.text_input(key="mz_lp_syms_psx").set_value("LUCK, MEBL")
at.number_input(key="mz_lp_hi_psx").set_value(100000.0)
at.number_input(key="mz_lp_mt_psx").set_value(0.0)
at.toggle(key="mz_lp_all_psx").set_value(True)
next(b for b in at.button if b.label == "Check low-priced shares").click().run()
assert not at.exception, [e.value for e in at.exception]     # AVOID is shown in red on purpose
assert any("out of 2 symbols" in m.value for m in at.markdown), "low-price summary missing (PSX)"
assert any("Price in your band" in c.value for c in at.caption), "low-price checks missing (PSX)"
assert any("lower-lock" in c.value for c in at.caption), "PSX lock warning missing"
print("ok: v4.14 low-price desk (PSX): scan, checks, lock warning")

at.sidebar.radio[0].set_value("Crypto (spot)").run()
check(at, "switch to crypto")
at.session_state["mz_dash_nav"] = TAB
at.run()
at.selectbox(key="mz_ps_scope").set_value("Everything on Binance").run()
check(at, "scope: everything on Binance")
md = wait_scan(at, "crypto")
check(at, "crypto + bStocks + gold scan finished")
assert "US stock:" in md and "Gold:" in md and "Crypto:" in md, "regime chips per class missing"
assert "US market" in md, "US session chip missing"
print("ok: crypto/bStocks/gold regimes and US session")
assert any("TREND SYSTEM" in c.value for c in at.caption), "trend-system header missing"
assert any("Walk-forward back-test on REAL" in m.value for m in at.markdown), "back-test panel missing"
print("ok: trend system header, real-data back-test panel")
at.text_input(key="mz_ps_bo_sym").set_value("SOL")
next(b for b in at.button if b.label == "Check breakout").click().run()
assert not at.exception, [e.value for e in at.exception]
msgs = " ".join(m.value for m in list(at.success) + list(at.warning) + list(at.error) + list(at.info))
assert "SOL:" in msgs and any(x in msgs for x in ("HOLDING", "FAILED", "RETEST", "LOST", "NO BREAKOUT")), msgs[:200]
print("ok: breakout check")
at.text_input(key="mz_lab_sym").set_value("SOL")
next(b for b in at.button if b.label == "Run the lab").click().run()
check(at, "Strategy Lab on crypto")
assert any("SOL:" in m.value for m in at.markdown), "lab header missing (crypto)"
assert any(df.value.shape[0] >= 10 and "Verdict" in df.value.columns for df in at.dataframe), "lab table missing"
print("ok: v4.12 Strategy Lab (crypto): regime, grade, 9 strategies + router table")
at.text_input(key="mz_tk_sym").set_value("SOL")
next(b for b in at.button if b.label == "Make ticket").click().run()
check(at, "trade ticket (one symbol)")
msgs = " ".join(m.value for m in list(at.success) + list(at.warning) + list(at.info))
assert "SOL" in msgs and any(w in msgs for w in ("BUY", "WAIT")), msgs[:300]
next(b for b in at.button if b.label == "Make tickets for my list").click().run()
check(at, "trade tickets scan")
assert any("BUY ticket(s)" in m.value for m in at.markdown), "ticket scan summary missing"
at.text_input(key="mz_tk_msym").set_value("SOL")
at.number_input(key="mz_tk_men").set_value(100.0)
at.number_input(key="mz_tk_mst").set_value(90.0)
next(b for b in at.button if b.label == "What are my orders now?").click().run()
assert not at.exception, [e.value for e in at.exception]     # EXIT NOW is shown in red on purpose
assert any(w in " ".join(m.value for m in list(at.success) + list(at.warning) + list(at.error) + list(at.info))
           for w in ("HOLD", "RAISE STOP", "SELL", "EXIT NOW", "WAIT")), "open-trade orders missing"
print("ok: open-trade orders")
print("ok: v4.13 trade tickets: one symbol, scan, open-trade orders")
at.text_input(key="mz_lp_syms_crypto").set_value("SOL, ETH")
at.number_input(key="mz_lp_hi_crypto").set_value(1000000.0)
at.number_input(key="mz_lp_mt_crypto").set_value(0.0)
at.toggle(key="mz_lp_all_crypto").set_value(True)
next(b for b in at.button if b.label == "Check low-priced coins").click().run()
assert not at.exception, [e.value for e in at.exception]     # AVOID is shown in red on purpose
assert any("out of 2 symbols" in m.value for m in at.markdown), "low-price summary missing (crypto)"
print("ok: v4.14 low-price desk (crypto)")
assert any(df.value.shape[0] >= 5 for df in at.dataframe), "movers / full table missing"
at.segmented_control(key="mz_ps_show").set_value("Everything scanned").run()
cards = [m.value for m in at.markdown if 'class="mz-ts' in m.value]
assert cards, "no signal cards"
assert "Trend ride" in "".join(cards) and "This exit vs fixed target" in cards[0], "trend exit plan missing"
form_btn = next(b for b in at.button if b.label == "What should I do now?")
at.number_input(key="mz_ps_m_entry").set_value(0.0030)
at.number_input(key="mz_ps_m_stop").set_value(0.0027)
form_btn.click().run()
assert not at.exception, [e.value for e in at.exception]  # ACT NOW is shown in red on purpose
assert any(x in " ".join(m.value for m in (list(at.success) + list(at.warning) + list(at.error)))
           for x in ("HOLD", "RAISE STOP", "ACT NOW")), "open-trade advice missing"
print("ok: trend exit on cards, open-trade checker")
print("\nALL PRO-SIGNALS APP TESTS PASSED")

# v4.12: this file runs while pytest is still collecting; put the real data / news functions back so the patches
# above can't leak into test functions of other files (test_engine.test_binance_list saw the fake catalog).
import importlib  # noqa: E402
importlib.reload(data)
importlib.reload(news)
