"""Every market Mizan can scan on Binance spot (v4.3): crypto, US stocks (bStocks), gold, and high movers.

Binance spot now lists more than coins:

* **bStocks** — tokenized US stocks and ETFs (NVDAB/USDT, TSLAB/USDT, SPYB/USDT, ...), issued by a Binance
  affiliate in Abu Dhabi (ADGM), backed 1:1 and traded 24/7 against USDT. They are NOT available to people in
  the United States. The ticker is the US ticker + "B".
* **Gold** — PAXG (PAX Gold) and XAUT (Tether Gold): 1 token = 1 troy ounce of London gold, traded 24/7.
  Before v4.3 PAXG sat in the stablecoin list and was never scanned.
* **High movers** — coins that move a lot each day. NOTE: a LOW PRICE does not by itself mean more profit.
  100 USDT in a 0.001 coin that rises 5% earns 5 USDT, exactly like 100 USDT in BTC rising 5%. What matters
  is how many PERCENT a coin really moves (its volatility) and what a round trip costs (fees + the spread,
  which for very cheap coins can be one whole price tick = a big %). This list ranks by "usable move":
  typical daily move % minus the round-trip cost %.

Nothing here touches the network on import; the fetchers live in data.py.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------------
# Asset classes
# --------------------------------------------------------------------------------------------------
CRYPTO, STOCK, GOLD = "Crypto", "US stock", "Gold"
CLASSES = (CRYPTO, STOCK, GOLD)

GOLD_TOKENS = {"PAXG": "PAX Gold (1 token = 1 troy oz)", "XAUT": "Tether Gold (1 token = 1 troy oz)"}

# bStocks seen in Binance listing notices (June-November 2026). Ticker on Binance -> (US ticker, name).
# Binance adds new ones every few weeks: live detection in data.binance_catalog() adds any pair Binance tags as
# a tokenized security. A pair missing from both still scans fine, just labelled as crypto. Edit freely.
BSTOCKS = {
    "CRCLB": ("CRCL", "Circle"), "MUB": ("MU", "Micron"), "NVDAB": ("NVDA", "NVIDIA"),
    "SNDKB": ("SNDK", "Sandisk"), "TSLAB": ("TSLA", "Tesla"), "SPCXB": ("SPCX", "SpaceX"),
    "AMDB": ("AMD", "AMD"), "EWYB": ("EWY", "iShares MSCI South Korea ETF"), "INTCB": ("INTC", "Intel"),
    "MSTRB": ("MSTR", "Strategy"), "LITEB": ("LITE", "Lumentum"), "METAB": ("META", "Meta"),
    "MSFTB": ("MSFT", "Microsoft"), "PLTRB": ("PLTR", "Palantir"), "QQQB": ("QQQ", "Invesco QQQ (Nasdaq 100)"),
    "CBRSB": ("CBRS", "Cerebras"), "COINB": ("COIN", "Coinbase"), "DRAMB": ("DRAM", "Roundhill Memory ETF"),
    "GLWB": ("GLW", "Corning"), "GOOGLB": ("GOOGL", "Alphabet"), "NBISB": ("NBIS", "Nebius"),
    "QCOMB": ("QCOM", "Qualcomm"), "SOXLB": ("SOXL", "Semiconductor Bull 3X ETF"), "SPYB": ("SPY", "S&P 500 ETF"),
    "WDCB": ("WDC", "Western Digital"), "AAPLB": ("AAPL", "Apple"), "AMZNB": ("AMZN", "Amazon"),
    "AMATB": ("AMAT", "Applied Materials"), "BEB": ("BE", "Bloom Energy"), "DELLB": ("DELL", "Dell"),
    "FLNCB": ("FLNC", "Fluence Energy"), "GSB": ("GS", "Goldman Sachs"), "PYPLB": ("PYPL", "PayPal"),
    "ALABB": ("ALAB", "Astera Labs"), "ASMLB": ("ASML", "ASML"), "ASTSB": ("ASTS", "AST SpaceMobile"),
    "BMNRB": ("BMNR", "BitMine"), "COHRB": ("COHR", "Coherent"), "CRDOB": ("CRDO", "Credo"),
    "IRENB": ("IREN", "IREN"), "NFLXB": ("NFLX", "Netflix"), "SMCIB": ("SMCI", "Super Micro Computer"),
    "USARB": ("USAR", "USA Rare Earth"), "APPB": ("APP", "AppLovin"), "BSPB": ("BSP", "Bending Spoons"),
    "GEVB": ("GEV", "GE Vernova"), "SKDDB": ("SKDD", "2x Short SK Hynix ETF"),
    "SKUUB": ("SKUU", "2x Long SK Hynix ETF"), "ARTYB": ("ARTY", "iShares AI ETF"),
    "FRHCB": ("FRHC", "Freedom Holding"), "IBITB": ("IBIT", "iShares Bitcoin Trust"),
    "IGVB": ("IGV", "iShares Software ETF"), "SOXXB": ("SOXX", "iShares Semiconductor ETF"),
}
# Leveraged / inverse ETF tokens: they decay over time and swing 2-3x the market. Flagged, never ranked first.
LEVERAGED_ETF = {"SOXLB", "SKDDB", "SKUUB"}
# Benchmarks for the market regime of each class (first one that has data wins)
BENCH = {CRYPTO: ["BTC"], STOCK: ["SPYB", "QQQB", "NVDAB"], GOLD: ["PAXG", "XAUT"]}

_TAG_WORDS = ("stock", "securit", "equit")          # Binance product tags that mean "tokenized security"


def classify(base: str, tags=None, stock_set: set | None = None) -> str:
    """'Crypto' / 'US stock' / 'Gold' for a Binance base asset."""
    b = str(base).upper()
    if b in GOLD_TOKENS:
        return GOLD
    if b in BSTOCKS or (stock_set and b in stock_set):
        return STOCK
    if tags and any(w in str(t).lower() for t in tags for w in _TAG_WORDS):
        return STOCK
    return CRYPTO


def is_stock(base: str, stock_set: set | None = None) -> bool:
    return classify(base, stock_set=stock_set) == STOCK


def underlying(base: str) -> str:
    """NVDAB -> NVDA (the US ticker the token tracks)."""
    b = str(base).upper()
    if b in BSTOCKS:
        return BSTOCKS[b][0]
    return b[:-1] if b.endswith("B") else b


def name_of(base: str) -> str:
    b = str(base).upper()
    if b in BSTOCKS:
        return BSTOCKS[b][1]
    return GOLD_TOKENS.get(b, b)


# --------------------------------------------------------------------------------------------------
# US market hours (bStocks trade 24/7, but the REAL price is set when Nasdaq/NYSE is open)
# --------------------------------------------------------------------------------------------------
def _us_eastern(now_utc: datetime) -> datetime:
    """UTC -> US Eastern time with the US daylight-saving rule (2nd Sunday of March to 1st Sunday of November)."""
    y = now_utc.year
    mar = datetime(y, 3, 8, 7, tzinfo=timezone.utc)                       # 2 am EST = 7 am UTC
    dst_start = mar + timedelta(days=(6 - mar.weekday()) % 7)
    nov = datetime(y, 11, 1, 6, tzinfo=timezone.utc)                      # 2 am EDT = 6 am UTC
    dst_end = nov + timedelta(days=(6 - nov.weekday()) % 7)
    off = -4 if dst_start <= now_utc < dst_end else -5
    return now_utc + timedelta(hours=off)


def us_session(now: datetime | None = None) -> dict:
    """Where the US stock market is right now: OPEN / PRE-MARKET / AFTER-HOURS / CLOSED (weekend or night).

    Holidays are not known here: on a US holiday it says OPEN when the market is in fact shut."""
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    et = _us_eastern(now.astimezone(timezone.utc))
    mins = et.hour * 60 + et.minute
    if et.weekday() >= 5:
        state = "CLOSED"
    elif 9 * 60 + 30 <= mins < 16 * 60:
        state = "OPEN"
    elif 4 * 60 <= mins < 9 * 60 + 30:
        state = "PRE-MARKET"
    elif 16 * 60 <= mins < 20 * 60:
        state = "AFTER-HOURS"
    else:
        state = "CLOSED"
    note = {"OPEN": "US market open: bStock prices follow the real shares closely.",
            "PRE-MARKET": "US pre-market: thin trading, bStock prices can drift from the real shares.",
            "AFTER-HOURS": "US after-hours: thin trading, wider spreads on bStocks.",
            "CLOSED": "US market closed: bStocks still trade on Binance, but with no real-share price behind "
                      "them. Weekend moves can reverse at Monday's open. Prefer entries while the US is open."}[state]
    return dict(state=state, et=et.strftime("%a %H:%M ET"), note=note, open=state == "OPEN")


# --------------------------------------------------------------------------------------------------
# Costs and "usable move" (the honest answer to "cheap coins give more profit")
# --------------------------------------------------------------------------------------------------
FEE = 0.001                     # Binance spot taker fee per side (0.1%); lower with BNB or VIP
MAX_TICK_PCT = 0.30             # one price tick bigger than this % = too coarse to trade small moves
MIN_MOVER_VOLUME = 5_000_000.0  # USD in 24 h for the high-movers list (thin coins can't be exited fast)


def round_trip_pct(price: float, tick: float = np.nan, fee: float = FEE) -> float:
    """Fees both ways + about one tick of spread, in % of the price."""
    tick_pct = (tick / price * 100) if (np.isfinite(tick) and price > 0) else 0.02
    return 2 * fee * 100 + max(tick_pct, 0.01)


def movers(tickers: pd.DataFrame, catalog: pd.DataFrame | None = None, max_price: float | None = None,
           min_volume: float = MIN_MOVER_VOLUME, classes=(CRYPTO,), k: int = 60) -> pd.DataFrame:
    """Rank Binance spot pairs by how much they REALLY move per day after costs.

    tickers: data.crypto_tickers_mini() (index = base; openPrice/highPrice/lowPrice/lastPrice/quoteVolume).
    catalog: data.binance_catalog() (index = base; tick, cls). Optional.
    Returns base, price, range_pct (today's high-low %), chg24, cost_pct, usable_pct, tick_pct, cls, volume.
    """
    if tickers is None or tickers.empty:
        return pd.DataFrame()
    t = tickers.copy()
    last = pd.to_numeric(t["lastPrice"], errors="coerce")
    hi, lo = pd.to_numeric(t["highPrice"], errors="coerce"), pd.to_numeric(t["lowPrice"], errors="coerce")
    op = pd.to_numeric(t["openPrice"], errors="coerce")
    out = pd.DataFrame(index=t.index.rename("symbol"))
    out["price"] = last
    out["volume"] = pd.to_numeric(t["quoteVolume"], errors="coerce")
    out["range_pct"] = (hi - lo) / lo.where(lo > 0) * 100
    out["chg24"] = (last / op.where(op > 0) - 1) * 100
    tick = catalog["tick"].reindex(out.index) if catalog is not None and "tick" in catalog else np.nan
    out["tick_pct"] = tick / last * 100 if not np.isscalar(tick) else np.nan
    out["cost_pct"] = [round_trip_pct(p, tk) for p, tk in zip(out.price, pd.Series(tick, index=out.index))]
    if catalog is not None and "cls" in catalog:
        out["cls"] = catalog["cls"].reindex(out.index).fillna(CRYPTO)
    else:
        out["cls"] = [classify(b) for b in out.index]
    # Half the day's range is a fair "catchable" move; minus the round trip
    out["usable_pct"] = out.range_pct / 2 - out.cost_pct
    m = (out.volume >= min_volume) & out.cls.isin(classes) & np.isfinite(out.usable_pct) & (out.price > 0)
    m &= ~(out.tick_pct > MAX_TICK_PCT).fillna(False)
    if max_price:
        m &= out.price <= max_price
    return out[m].sort_values("usable_pct", ascending=False).head(k)


def profit_example(stake: float, move_pct: float, price_a: float, price_b: float, fee: float = FEE) -> str:
    """Plain-language proof that the price level doesn't change profit for the same % move."""
    def one(p):
        qty = stake / p
        return qty * p * (1 + move_pct / 100) * (1 - fee) - stake * (1 + fee)
    return (f"{stake:,.0f} USDT, {move_pct:+.1f}% move: coin at {price_a:g} → {one(price_a):+.2f} USDT; "
            f"coin at {price_b:g} → {one(price_b):+.2f} USDT. Same % move = same profit, whatever the price.")
