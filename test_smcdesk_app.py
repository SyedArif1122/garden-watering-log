"""Full-app test of the ◈ Smart money (SMC) view (v4.15), offline with made-up prices.

    python tests/test_smcdesk_app.py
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


TAB = "◈  Smart money (SMC)"


def text(at):
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def wait_scan(at, label):
    for _ in range(120):
        at.run()
        md = text(at)
        if "scanned ·" in md:
            return md
        time.sleep(0.5)
    raise AssertionError(f"{label}: scan never finished")


at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180).run()
check(at, "app starts")
at.session_state["mz_dash_nav"] = TAB
at.run()
check(at, "SMC tab opens (PSX)")
md = text(at)
assert "Smart money desk" in md and "smc-hero" in md and "smc-rail" in md, "verdict panel missing (PSX)"
assert "PSX: daily candles" in md
at.session_state["smc_view"] = "Every coin"
at.run()
md = wait_scan(at, "PSX scan")
check(at, "PSX scan finished")
at.session_state["smc_view"] = "Small trades"
at.run()
check(at, "small trades on PSX explains itself")
assert any("only available for Binance spot" in i.value for i in at.info)

at.sidebar.radio[0].set_value("Crypto (spot)").run()
at.session_state["mz_dash_nav"] = TAB
for view in ("This coin", "Every coin", "Small trades", "Profit calculator", "Breakouts & targets", "Back-test", "Guide"):
    at.session_state["smc_view"] = view
    at.run()
    check(at, f"crypto view: {view}")
    if view in ("Every coin", "Small trades", "Breakouts & targets"):
        md = wait_scan(at, view)
    md = text(at)
    if view == "This coin":
        assert "smc-hero" in md and "What the candles show" in md
        assert "smc-live" in md and "Live price, USDT" in md, "live price strip missing"
    if view == "Every coin":
        at.session_state["smc_show_all"] = "Everything"
        at.run()
        md = text(at)
        assert "Live prices on" in md and "smc-card" in md, "live prices on the scan cards missing"
    if view == "Profit calculator":
        assert "sized for USDT 1,000" in md and "Every open setup you have scanned" in md
        at.number_input(key="smc_calc_cap").set_value(5000.0).run()
        check(at, "calculator with another capital")
        assert "sized for USDT 5,000" in text(at)
    if view == "Breakouts & targets":
        assert "About to break" in md and "Fake-outs" in md
    if view == "Back-test":
        assert "Bundled study" in md and "PORTAL, XAI, PIXEL" in md
    if view == "Guide":
        assert "Change of character (CHoCH)" in md and "Fair value gap (FVG)" in md
at.session_state["smc_view"] = "This coin"
at.session_state["smc_tf"] = "4-hour"
at.run()
check(at, "4-hour read with daily bias")
print("ok: v4.15 SMC desk: PSX + crypto, all seven views, scans, 4-hour")

# This file runs while pytest is still collecting: put the real data / news functions back so the patches above
# can't leak into test functions of other files (same as tests/test_prodesk_app.py).
import importlib  # noqa: E402
import smcdesk  # noqa: E402
smcdesk._SCANS.clear()
importlib.reload(data)
importlib.reload(news)
