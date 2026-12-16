"""Price data for Mizan v2: PSX (via psxdata) and spot crypto (public APIs, no key).

Crypto tries several sources in turn because some are blocked in some regions
(Binance, for example, refuses many US-based cloud servers, including Colab):
    Binance market-data mirror -> Binance -> Coinbase -> Yahoo Finance.

Everything goes through a small thread-safe cache so the scanner can download
in parallel and repeat views are instant.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import markets

_CACHE: dict = {}
_LOCK = threading.Lock()
_PSX_IMPORT_LOCK = threading.Lock()


def load_psxdata():
    """Import psxdata and every submodule this app uses ONCE, under a lock.

    The app downloads several PSX pieces in parallel threads. When two threads did the first
    `import psxdata...` at the same moment, Python's import system could report
    "deadlock detected by _ModuleLock('psxdata.constants')" and one download (e.g. the ALL list) failed.
    Importing everything here first, one thread at a time, removes that race."""
    with _PSX_IMPORT_LOCK:
        import psxdata
        import psxdata.constants              # noqa: F401
        import psxdata.scrapers.base          # noqa: F401
        import psxdata.scrapers.realtime      # noqa: F401
    return psxdata


_INFLIGHT: dict = {}        # key -> lock, so parallel callers wait for ONE fetch instead of each fetching
_ERRORS: dict = {}          # key -> (time, exception): a failing source is not retried on every rerun
_STALE: set = set()         # keys currently served from an older copy because the refresh failed
ERROR_TTL = 45.0            # seconds before a failed fetch is tried again
UA = {"User-Agent": "Mozilla/5.0 (Mizan trading assistant)"}
TIMEOUT = (4, 12)           # (connect, read) seconds: a dead host fails fast instead of hanging the page
INFLIGHT_WAIT = 40.0        # most seconds a page waits for another thread's download of the same data


class _Held:
    """Release an already-acquired lock at the end of a `with` block."""
    def __init__(self, lk):
        self.lk = lk

    def __enter__(self):
        return self.lk

    def __exit__(self, *exc):
        self.lk.release()
        return False


# The last full Scanner run, kept on the server so a page reload doesn't lose it.
_LAST_SCAN: dict = {}
SCAN_KEEP_S = 6 * 3600


def remember_scan(scan) -> None:
    _LAST_SCAN["v"] = (time.time(), scan)


def recall_scan():
    v = _LAST_SCAN.get("v")
    return v[1] if v and time.time() - v[0] < SCAN_KEEP_S else None


def cached(key, ttl: float, fn, error_ttl: float = ERROR_TTL, stale_ok: bool = True):
    """Thread-safe cache with three speed-ups over a plain dict:

    * single flight: when several threads want the same key, one fetches and the others wait for it;
    * error memory: a fetch that failed is not retried for `error_ttl` seconds (a blocked host used to
      cost its full timeout on every click);
    * stale-if-error: if a refresh fails, the last good value is returned (its fetch time stays the
      original one, so the UI shows how old it really is) and the key is listed in `_STALE`.
    """
    now = time.time()
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
        err = _ERRORS.get(key)
        if err and now - err[0] < error_ttl:
            if hit and stale_ok:
                return hit[1]
            raise err[1]
        lk = _INFLIGHT.setdefault(key, threading.Lock())
    # Wait for another thread's download of the same key, but never forever: a hung data source used
    # to freeze every new page (and every reload) that needed this key behind it.
    if not lk.acquire(timeout=INFLIGHT_WAIT):
        with _LOCK:
            hit3 = _CACHE.get(key)
        if hit3 and stale_ok:
            return hit3[1]
        raise TimeoutError(f"data source is slow to answer ({key[0] if isinstance(key, tuple) else key}); "
                           "try again in a minute")
    with _Held(lk):
        with _LOCK:                                  # filled by another thread while we waited?
            hit2 = _CACHE.get(key)
            if hit2 and time.time() - hit2[0] < ttl:
                return hit2[1]
            err = _ERRORS.get(key)
            if err and time.time() - err[0] < error_ttl and not (hit2 and stale_ok):
                raise err[1]
        try:
            val = fn()
        except Exception as e:
            with _LOCK:
                _ERRORS[key] = (time.time(), e)
                if hit and stale_ok:
                    _STALE.add(key)
            if hit and stale_ok:
                return hit[1]
            raise
        with _LOCK:
            _CACHE[key] = (time.time(), val)
            _ERRORS.pop(key, None)
            _STALE.discard(key)
        return val


def cache_age(key) -> float:
    """Seconds since `key` was fetched (inf if never)."""
    hit = _CACHE.get(key)
    return time.time() - hit[0] if hit else float("inf")


def is_stale(key) -> bool:
    return key in _STALE


def memo(key, fn, size: int = 64):
    """Keep the result of a pure computation (no TTL: put the data's fetch time in the key)."""
    with _LOCK:
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
            return hit
    val = fn()
    with _LOCK:
        _MEMO[key] = val
        while len(_MEMO) > size:
            _MEMO.popitem(last=False)
    return val


from collections import OrderedDict  # noqa: E402

_MEMO: "OrderedDict" = OrderedDict()


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _ERRORS.clear()
        _STALE.clear()
        _MEMO.clear()
        _BAD_HOST.clear()


# Background loading: slow, optional data (news, radar batches) is fetched in a worker thread so
# the page paints immediately; the next rerun / live refresh picks the result up.
from concurrent.futures import ThreadPoolExecutor as _TPE  # noqa: E402

_BG = _TPE(max_workers=8, thread_name_prefix="mizan-bg")
_BG_JOBS: dict = {}


def background(key, ttl: float, fn, wait: float = 0.0):
    """Return the cached value for `key` if fresh; otherwise start `fn` in the background and return
    None (after waiting up to `wait` seconds for it). Errors are remembered like `cached` does."""
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        job = _BG_JOBS.get(key)
        if job is None or job.done():
            job = _BG_JOBS[key] = _BG.submit(cached, key, ttl, fn)
    if wait > 0:
        try:
            return job.result(timeout=wait)            # a failed fetch raises here, like `cached`
        except TimeoutError:
            return None
    return job.result() if job.done() else None


def prefetch(*jobs) -> list:
    """Start downloads in the background so they run at the same time; returns the futures.
    Each job is (fn, *args). Errors are kept in the future (and in the cache's error memory)."""
    return [_BG.submit(_quiet, fn, *args) for fn, *args in jobs]


def _quiet(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


_WARMED: set = set()


def warm_up(market_key: str, symbol: str, years: int, use_market: bool) -> None:
    """Start everything the first screen needs in parallel, once per (market, symbol, years).
    The page then picks each piece up from the cache (or waits for the download already running)."""
    k = (market_key, symbol, years, use_market)
    if k in _WARMED:
        return
    _WARMED.add(k)
    if market_key != "crypto":
        try:
            load_psxdata()      # import once on this thread, before the parallel downloads start
        except Exception:
            pass
    if market_key == "crypto":
        jobs = [(crypto_history, symbol, years)] + ([(crypto_benchmark, years)] if use_market else [])
    else:
        jobs = [(psx_universe, ALL_PSX), (psx_universe, "KMIALLSHR"), (psx_history, symbol, years),
                (psx_intraday, symbol)] \
            + ([(psx_benchmark, years)] if use_market else [])
    prefetch(*jobs)


def wait_for(key, timeout: float) -> None:
    job = _BG_JOBS.get(key)
    if job is not None:
        try:
            job.result(timeout=timeout)
        except Exception:
            pass


# Hosts that just failed are skipped for a few minutes (unless every host is down).
_BAD_HOST: dict = {}
BAD_HOST_S = 300.0


def _hosts(hosts: list[str]) -> list[str]:
    now = time.time()
    good = [h for h in hosts if _BAD_HOST.get(h, 0) < now]
    return good or list(hosts)


def _mark_bad(host: str, e: Exception) -> None:
    if isinstance(e, (requests.ConnectionError, requests.Timeout)) or (
            isinstance(e, requests.HTTPError) and getattr(e.response, "status_code", 0) in (403, 418, 429, 451)):
        _BAD_HOST[host] = time.time() + BAD_HOST_S


# ----------------------------------------------------------------------------
# PSX
# ----------------------------------------------------------------------------
PSX_UNIVERSES = {
    "KMI-30 (top 30 Shariah stocks)": "KMI30",
    "KMI All Share (every Shariah stock)": "KMIALLSHR",
    "All PSX stocks (Shariah + non-Shariah)": "ALL",
}
ALL_PSX = "ALL"
PSX_BENCH_FALLBACK = ["LUCK", "MEBL", "HUBC", "OGDC", "PPL", "SYS", "MARI", "FFC"]


# ---- v4.17: the PSX stock lists survive a PSX outage --------------------------------------------------
# Until v4.16 one failed download of the list ("PSX unreachable after 3 attempts") left the sidebar empty. Now:
#   1. the psxdata library (as before);
#   2. a second, direct download of the same PSX page with browser-style headers and a longer wait;
#   3. the last list that downloaded successfully, kept on disk (mizan_data/psx_lists.json) and labelled with
#      its date. Index membership changes a few times a year, so a saved list is a safe stand-in for some days.
# psx_list_info(index) tells the page which of the three it got, so nothing stale is shown as fresh.
PSX_LISTS_FILE = os.environ.get("MIZAN_PSX_LISTS") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "mizan_data", "psx_lists.json")
PSX_BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                             "Chrome/131.0 Safari/537.36",
               "Accept": "text/html,application/json;q=0.9,*/*;q=0.8", "Accept-Language": "en-US,en;q=0.9",
               "Referer": "https://dps.psx.com.pk/"}
_PSX_LIST_INFO: dict = {}
_PSX_LIST_LOCK = threading.Lock()


def _psx_lists_read() -> dict:
    try:
        with open(PSX_LISTS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _psx_list_save(index: str, syms: list) -> None:
    try:
        with _PSX_LIST_LOCK:
            d = _psx_lists_read()
            d[index] = dict(at=time.time(), symbols=list(syms))
            os.makedirs(os.path.dirname(PSX_LISTS_FILE), exist_ok=True)
            tmp = PSX_LISTS_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(d, f)
            os.replace(tmp, PSX_LISTS_FILE)
    except Exception:
        pass                                    # a read-only disk must never break the list itself


def _psx_list_library(index: str) -> list:
    psxdata = load_psxdata()
    return sorted(set(psxdata.tickers(index=None if index == ALL_PSX else index)))


def _psx_list_direct(index: str) -> list:
    """The same PSX page the browser opens, read without the library."""
    if index == ALL_PSX:
        r = requests.get("https://dps.psx.com.pk/symbols", headers=PSX_BROWSER, timeout=(8, 30))
        r.raise_for_status()
        syms = [str(x.get("symbol", "")).upper().strip() for x in r.json() if not x.get("isDebt")]
    else:
        r = requests.get(f"https://dps.psx.com.pk/indices/{index}", headers=PSX_BROWSER, timeout=(8, 30))
        r.raise_for_status()
        syms = re.findall(r'href="/company/([A-Za-z0-9.&\-]{1,15})"', r.text)
        if not syms:
            syms = re.findall(r"<td[^>]*>\s*<a[^>]*>\s*(?:<strong>)?\s*([A-Z0-9][A-Z0-9.&\-]{0,14})\s*<", r.text)
        syms = [x.upper() for x in syms]
    syms = sorted({x for x in syms if x})
    if len(syms) < 5:
        raise ValueError(f"PSX answered, but only {len(syms)} symbols could be read from the page")
    return syms


def _why(e: Exception) -> str:
    """The real reason behind a failed PSX download, in plain words."""
    chain, x = [], e
    while x is not None and len(chain) < 5:
        chain.append(x)
        x = x.__cause__ or x.__context__
    names = " ".join(type(c).__name__ for c in chain) + " " + " ".join(str(c)[:200] for c in chain)
    low = names.lower()
    if "ssl" in low or "certificate" in low:
        return ("the secure connection was refused (an antivirus, office network or VPN is inspecting HTTPS, or the "
                "computer's clock is wrong)")
    if "proxy" in low:
        return "a proxy setting on this computer blocked the connection"
    if "nameresolution" in low or "getaddrinfo" in low or "name or service" in low:
        return "the address dps.psx.com.pk could not be looked up (no internet, or DNS is blocked)"
    if "timeout" in low or "timed out" in low:
        return ("PSX did not answer in time (the site is slow, or it does not answer this machine: common on "
                "servers outside Pakistan such as Colab, and with a VPN)")
    if "403" in low or "auth" in low:
        return "PSX refused this machine (HTTP 403): common on servers outside Pakistan and with a VPN"
    if "connection" in low or "unreachable" in low:
        return ("the connection to PSX failed (the site does not answer this machine: common on servers outside "
                "Pakistan such as Colab, and with a VPN)")
    return f"{type(e).__name__}: {str(e)[:140]}"


def psx_list_info(index: str) -> dict:
    """How the current list was obtained: source 'psx' / 'direct' / 'saved' (with `saved` time and `why`)."""
    return dict(_PSX_LIST_INFO.get(index, {}))


def psx_universe(index: str) -> list[str]:
    """Symbols of a KMI index, or every listed PSX symbol for "ALL". Falls back to a direct download and then to
    the last list saved on disk; raises only when all three fail."""
    def go():
        first = None
        for source, fn in (("psx", _psx_list_library), ("direct", _psx_list_direct)):
            try:
                syms = fn(index)
                if syms:
                    _psx_list_save(index, syms)
                    _PSX_LIST_INFO[index] = dict(source=source, at=time.time())
                    return syms
            except Exception as e:
                first = first or e
        why = _why(first) if first is not None else "PSX returned an empty list"
        saved = _psx_lists_read().get(index) or {}
        if saved.get("symbols"):
            _PSX_LIST_INFO[index] = dict(source="saved", saved=float(saved.get("at", 0)), why=why, at=time.time())
            return list(saved["symbols"])
        _PSX_LIST_INFO[index] = dict(source="none", why=why, at=time.time())
        raise RuntimeError(why)
    info = _PSX_LIST_INFO.get(index, {})
    ttl = 300 if info.get("source") == "saved" else 6 * 3600          # a saved copy is re-checked every 5 minutes
    return cached(("psx_uni", index), ttl, go)


def shariah_set() -> set[str]:
    """Every Shariah-compliant PSX symbol (KMI All Share). Empty set if PSX can't be reached."""
    try:
        return set(psx_universe("KMIALLSHR"))
    except Exception:
        return set()


def shariah_label(symbol: str, known: set[str] | None = None) -> str:
    """'Shariah' / 'Non-Shariah' / 'Unknown' (when the KMI list couldn't be loaded)."""
    known = shariah_set() if known is None else known
    if not known:
        return "Unknown"
    return "Shariah" if symbol.upper() in known else "Non-Shariah"


def psx_sectors() -> dict:
    """{symbol: sector name} for every PSX listing (psxdata symbol list), cached a day. Empty if unavailable."""
    def go():
        psxdata = load_psxdata()
        s = psxdata.symbols()
        if s is None or s.empty or "sector_name" not in s.columns:
            return {}
        return {str(a).upper().strip(): str(b or "").strip() for a, b in zip(s["symbol"], s["sector_name"])}
    try:
        return cached(("psx_sectors",), 24 * 3600, go, error_ttl=600)
    except Exception:
        return {}


def psx_screener() -> pd.DataFrame:
    """PSX screener (every listed stock: sector, market cap, price, P/E, dividend yield, free float, 30-day average
    volume, 1-year change), index = symbol. Cached 15 minutes. Empty if PSX can't be reached."""
    def go():
        psxdata = load_psxdata()
        s = psxdata.screener()
        if s is None or s.empty:
            raise ValueError("empty screener")
        s = s.copy()
        s["symbol"] = s["symbol"].astype(str).str.upper().str.strip()
        for c in ("market_cap", "price", "pe_ratio", "dividend_yield", "free_float", "volume_avg_30d",
                  "change_1y_pct"):
            if c in s.columns:
                s[c] = pd.to_numeric(s[c].astype(str).str.replace(",", "", regex=False)
                                     .str.replace("%", "", regex=False).str.strip(), errors="coerce")
        return s.drop_duplicates("symbol").set_index("symbol")
    try:
        return cached(("psx_screener",), 900, go, error_ttl=300)
    except Exception:
        return pd.DataFrame()


def psx_sector_summary() -> pd.DataFrame:
    """Today's PSX sector table: advance, decline, unchanged, turnover, market cap. Empty if unavailable."""
    def go():
        psxdata = load_psxdata()
        s = psxdata.sectors()
        if s is None or s.empty:
            raise ValueError("empty sector table")
        return s
    try:
        return cached(("psx_sector_sum",), 120, go, error_ttl=120)
    except Exception:
        return pd.DataFrame()


def psx_history(symbol: str, years: int) -> pd.DataFrame:
    def go():
        psxdata = load_psxdata()
        start = (pd.Timestamp.today() - pd.DateOffset(years=years)).date()
        df = psxdata.stocks(symbol, start=start)
        if df is not None and not df.empty:
            df.attrs["source"] = "PSX (psxdata), end of day"
        return df
    return cached(("psx", symbol, years), 900, go)


def psx_benchmark(years: int, size: int = 6) -> pd.DataFrame | None:
    """An equal-weight basket of the largest KMI-30 names, used as 'the market'.

    PSX's data portal doesn't publish index price history through psxdata, so
    this basket stands in for the KMI-30 when judging market trend and
    relative strength.
    """
    def go():
        names: list[str] = []
        try:
            psxdata = load_psxdata()
            w = psxdata.indices("KMI30")
            names = w.nlargest(size, "idx_weight")["symbol"].astype(str).tolist()
        except Exception:
            pass
        rets = []
        members = names or PSX_BENCH_FALLBACK

        def one(sym_):
            try:
                return psx_history(sym_, years)
            except Exception:
                return None
        # Download the basket together instead of one stock after another (was the slowest part of
        # opening the app: six PSX downloads in a row before anything appeared).
        with _TPE(max_workers=len(members)) as pool:
            frames = dict(zip(members, pool.map(one, members)))
        for sym in members:
            try:
                df = frames.get(sym)
                if df is None or len(df) < 60:
                    continue
                s = df.assign(date=pd.to_datetime(df["date"])).drop_duplicates("date")
                s = s.set_index("date")["close"].astype(float).sort_index()
                rets.append(s.pct_change().clip(-0.2, 0.2).rename(sym))
            except Exception:
                continue
            if len(rets) >= size:
                break
        if len(rets) < 3:
            return None
        r = pd.concat(rets, axis=1).mean(axis=1, skipna=True).fillna(0)
        out = (100 * (1 + r).cumprod()).rename("close").reset_index()
        out.attrs["members"] = [x.name for x in rets]
        return out
    return cached(("psx_bench", years), 3600, go)


# ----------------------------------------------------------------------------
# Crypto (spot, daily candles, UTC)
# ----------------------------------------------------------------------------
# Large, liquid spot coins. Lending/interest protocols, gambling tokens and meme
# coins are deliberately left out. This is NOT a Shariah ruling: scholars differ
# on crypto, so check each coin with a scholar or screening service you trust.
CRYPTO_UNIVERSE = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "AVAX", "DOT", "LINK", "LTC",
                   "TRX", "NEAR", "ATOM", "XLM", "ALGO", "HBAR", "ICP", "FIL", "APT", "ARB"]
CRYPTO_LISTS = {
    "Major coins (20)": "MAJOR",
    "All Binance spot (filtered)": "BINANCE_ALL",
    "US stocks on Binance (bStocks)": "BSTOCKS",
    "Gold (PAXG / XAUT)": "GOLD",
    "High movers (biggest real % moves)": "MOVERS",
    "Everything on Binance (crypto + stocks + gold)": "EVERYTHING",
}
CRYPTO_LIST_NAMES = {"MAJOR": "Major coins", "BINANCE_ALL": "All Binance spot", "BSTOCKS": "US stocks (bStocks)",
                     "GOLD": "Gold", "MOVERS": "High movers", "EVERYTHING": "Everything on Binance"}
STABLECOINS = {"USDT", "USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "PAX", "USDD", "EUR", "EURI", "AEUR",
               "GBP", "TRY", "BRL", "PAXG", "XUSD", "USD1", "BFUSD", "RLUSD", "USDE", "PYUSD", "U"}
# Left out of the scan list on purpose (edit freely). Meme coins, and tokens built around lending,
# interest, betting or leverage. This is a starting filter, NOT a Shariah ruling.
CRYPTO_EXCLUDE = {"DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "WIF", "MEME", "BOME", "1000SATS", "1000CAT",
                  "TURBO", "NEIRO", "PNUT", "ACT", "DOGS", "PEOPLE", "TRUMP", "MUBARAK", "BROCCOLI714",
                  "AAVE", "COMP", "MKR", "SKY", "VENUS", "XVS", "JST", "CREAM", "ALPACA", "MORPHO",
                  "ENA", "PENDLE", "RDNT", "LISTA", "KAVA", "QI", "CHZ", "WIN", "BTTC", "FUN", "WINK"}
LEVERAGED_SUFFIX = ("UP", "DOWN", "BULL", "BEAR")
MIN_CRYPTO_VOLUME = 1_000_000.0    # USD traded in 24 h: below this a coin is too thin to trade
COIN_LIST_TTL = 15 * 60            # seconds the Binance coin list is cached (was 6 h before v4.2)


PRODUCTS_URL = "https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products"


def _product_tags() -> dict:
    """{base: [tags]} from Binance's public product list (the one its website uses). Best effort: this list is
    not part of the official API, so if it fails the curated bStocks list in markets.py is used alone."""
    def go():
        r = requests.get(PRODUCTS_URL, headers=UA, timeout=(4, 15), params={"includeEtf": "true"})
        r.raise_for_status()
        out = {}
        for x in r.json().get("data") or []:
            if str(x.get("q", "")) == "USDT":
                out[str(x.get("b", "")).upper()] = list(x.get("tags") or [])
        return out
    try:
        return cached(("bn_tags",), 6 * 3600, go, error_ttl=900)
    except Exception:
        return {}


def binance_catalog() -> pd.DataFrame:
    """Every TRADING Binance spot USDT pair, one row per base asset: symbol, tick (price step), quote_vol (USD in
    24 h), cls (Crypto / US stock / Gold) and tags. Cached 15 minutes."""
    def go():
        last = None
        tags = _product_tags()
        for host in _hosts(BINANCE_HOSTS):
            try:
                info = requests.get(f"{host}/api/v3/exchangeInfo", headers=UA, timeout=(4, 20),
                                    params={"permissions": "SPOT"}).json()
                tick = requests.get(f"{host}/api/v3/ticker/24hr", headers=UA, timeout=(4, 20),
                                    params={"type": "MINI"}).json()
                vol = {t["symbol"]: float(t.get("quoteVolume") or 0) for t in tick}
                rows = []
                for x in info.get("symbols", []):
                    if (x.get("quoteAsset") != "USDT" or x.get("status") != "TRADING"
                            or not x.get("isSpotTradingAllowed", True)):
                        continue
                    base = x.get("baseAsset", "")
                    step = np.nan
                    for f in x.get("filters", []):
                        if f.get("filterType") == "PRICE_FILTER":
                            step = float(f.get("tickSize") or "nan")
                    tg = tags.get(base, [])
                    rows.append(dict(base=base, symbol=x["symbol"], tick=step, quote_vol=vol.get(x["symbol"], 0.0),
                                     cls=markets.classify(base, tg), tags=tg))
                if rows:
                    df = pd.DataFrame(rows).drop_duplicates("base").set_index("base")
                    df.attrs["at"] = time.time()
                    return df.sort_values("quote_vol", ascending=False)
            except Exception as e:
                _mark_bad(host, e)
                last = e
        raise RuntimeError(f"Binance list unavailable: {last}")
    return cached(("binance_catalog",), COIN_LIST_TTL, go)


def _tradable_crypto(base: str) -> bool:
    if base in STABLECOINS or base in CRYPTO_EXCLUDE:
        return False
    return not (base.endswith(LEVERAGED_SUFFIX) and len(base) > 4)


def binance_spot_usdt(min_volume: float = MIN_CRYPTO_VOLUME, classes=(markets.CRYPTO,)) -> list[str]:
    """Every pair trading against USDT on Binance spot, most traded first.

    classes: which asset classes to keep (default: crypto only, so tokenized stocks and gold never mix into the
    coin scans). Stablecoins, leveraged tokens, the CRYPTO_EXCLUDE list and pairs with under `min_volume` USD of
    24-hour volume are dropped (gold and stocks have their own, lower volume floor: MIN_STOCK_VOLUME)."""
    cat = binance_catalog()
    out = []
    for base, r in cat.iterrows():
        cls = r.cls
        if cls not in classes:
            continue
        if cls == markets.CRYPTO and (not _tradable_crypto(base) or r.quote_vol < min_volume):
            continue
        if cls != markets.CRYPTO and r.quote_vol < MIN_STOCK_VOLUME:
            continue
        out.append(base)
    if not out:
        raise RuntimeError("no Binance pairs matched")
    return out


MIN_STOCK_VOLUME = 100_000.0       # bStocks and gold tokens are newer and thinner: lower floor (USD in 24 h)


def stock_set() -> set:
    """bStock tickers Binance lists right now (curated list + live tags); curated list alone if offline."""
    try:
        cat = binance_catalog()
        return set(cat.index[cat.cls == markets.STOCK]) | set(markets.BSTOCKS)
    except Exception:
        return set(markets.BSTOCKS)


def crypto_universe(key: str = "MAJOR") -> list[str]:
    """The symbols to scan. Falls back to a fixed list if Binance can't be reached."""
    try:
        if key == "BINANCE_ALL":
            return binance_spot_usdt()
        if key == "BSTOCKS":
            return binance_spot_usdt(classes=(markets.STOCK,))
        if key == "GOLD":
            return binance_spot_usdt(classes=(markets.GOLD,))
        if key == "EVERYTHING":
            return binance_spot_usdt(classes=markets.CLASSES)
        if key == "MOVERS":
            mv = markets.movers(crypto_tickers_mini(), binance_catalog())
            mv = mv[[_tradable_crypto(b) for b in mv.index]]
            if len(mv):
                return mv.index.tolist()
    except Exception:
        pass
    if key == "BSTOCKS":
        return sorted(set(markets.BSTOCKS) - markets.LEVERAGED_ETF)
    if key == "GOLD":
        return list(markets.GOLD_TOKENS)
    return list(CRYPTO_UNIVERSE)


BINANCE_HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
COLS = ["date", "open", "high", "low", "close", "volume"]


def crypto_base(text: str) -> str:
    """'btc', 'BTCUSDT', 'BTC/USDT', 'btc-usd' -> 'BTC'."""
    s = text.upper().replace(" ", "")
    for sep in ("/", "-", "_"):
        if sep in s:
            return s.split(sep)[0]
    for q in ("USDT", "USDC", "USD"):
        if s.endswith(q) and len(s) > len(q):
            return s[: -len(q)]
    return s


def _binance(base: str, days: int) -> pd.DataFrame:
    last_err: Exception | None = None
    for host in _hosts(BINANCE_HOSTS):
        try:
            rows, end = [], None
            while len(rows) < days:
                p = {"symbol": f"{base}USDT", "interval": "1d", "limit": 1000}
                if end:
                    p["endTime"] = end
                r = requests.get(f"{host}/api/v3/klines", params=p, headers=UA, timeout=TIMEOUT)
                r.raise_for_status()
                chunk = r.json()
                if not chunk:
                    break
                rows = chunk + rows
                end = chunk[0][0] - 1
                if len(chunk) < 1000:
                    break
            if not rows:
                raise ValueError("no candles returned")
            df = pd.DataFrame([x[:6] for x in rows], columns=COLS)
            df["date"] = pd.to_datetime(df["date"], unit="ms")
            df.attrs.update(source="Binance spot", pair=f"{base}/USDT")
            return df
        except Exception as e:
            _mark_bad(host, e)
            last_err = e
    raise last_err or RuntimeError("Binance unavailable")


def _coinbase(base: str, days: int) -> pd.DataFrame:
    url = f"https://api.exchange.coinbase.com/products/{base}-USD/candles"
    end = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    rows: list = []
    while len(rows) < days:
        start = end - timedelta(days=299)
        r = requests.get(url, headers=UA, timeout=TIMEOUT, params={
            "granularity": 86400, "start": start.isoformat(), "end": end.isoformat()})
        r.raise_for_status()
        chunk = r.json()
        if not chunk:
            break
        rows += chunk
        end = start - timedelta(days=1)
        time.sleep(0.15)
    if not rows:
        raise ValueError("no candles returned")
    df = pd.DataFrame(rows, columns=["date", "low", "high", "open", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], unit="s")
    df.attrs.update(source="Coinbase spot", pair=f"{base}/USD")
    return df[COLS]


def _yahoo(base: str, days: int) -> pd.DataFrame:
    import yfinance as yf
    raw = yf.download(f"{base}-USD", period=f"{max(1, round(days / 365))}y", interval="1d",
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("no candles returned")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(columns=str.lower)
    df = df.rename(columns={"datetime": "date", "index": "date"})
    df.attrs.update(source="Yahoo Finance", pair=f"{base}/USD")
    return df[COLS]


def _yahoo_stock(base: str, days: int) -> pd.DataFrame:
    """Fallback for a bStock: the real US share's daily candles (weekdays only), clearly labelled."""
    import yfinance as yf
    tk = markets.underlying(base)
    raw = yf.download(tk, period=f"{max(1, round(days / 365))}y", interval="1d",
                      auto_adjust=False, progress=False, threads=False)
    if raw is None or raw.empty:
        raise ValueError("no candles returned")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(columns=str.lower)
    df = df.rename(columns={"datetime": "date", "index": "date"})
    df.attrs.update(source=f"Yahoo Finance: real {tk} share (weekdays only)", pair=f"{tk} (for {base}/USDT)")
    return df[COLS]


def crypto_history(symbol: str, years: int) -> pd.DataFrame:
    base = crypto_base(symbol)

    def go():
        days = years * 365 + 5
        errors = []
        chain = (("Binance", _binance), ("Coinbase", _coinbase), ("Yahoo", _yahoo))
        if markets.is_stock(base, stock_set()):          # a bStock: no Coinbase/crypto-Yahoo twin exists
            chain = (("Binance", _binance), ("Yahoo (real US share)", _yahoo_stock))
        for name, fn in chain:
            try:
                df = fn(base, days)
                attrs = dict(df.attrs)
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
                for col in COLS[1:]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["close"]).drop_duplicates("date").sort_values("date")
                # Drop today's unfinished candle: signals must not repaint intraday.
                today = pd.Timestamp(datetime.now(timezone.utc).date())
                df = df[df["date"] < today].tail(days).reset_index(drop=True)
                if len(df) < 2:
                    raise ValueError("too little history")
                df.attrs.update(attrs)
                return df
            except Exception as e:
                errors.append(f"{name}: {type(e).__name__} {str(e)[:80]}")
        raise RuntimeError(f"No crypto source returned {base}. Tried " + " | ".join(errors))
    return cached(("crypto", base, years), 600, go)


def crypto_benchmark(years: int) -> pd.DataFrame | None:
    try:
        return crypto_history("BTC", years)[["date", "close"]]
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Live prices (used by the trade watcher). Each returns
#   dict(price, high, low, time, source)
# where high/low cover the period since `since` (a UTC timestamp in seconds),
# so a target touched between two checks is still caught.
# ----------------------------------------------------------------------------
def _crypto_live(base: str, since: float) -> dict:
    start_ms = int(since * 1000)
    for host in _hosts(BINANCE_HOSTS):
        try:
            r = requests.get(f"{host}/api/v3/klines", headers=UA, timeout=(3, 8), params={
                "symbol": f"{base}USDT", "interval": "1m", "startTime": start_ms, "limit": 1000})
            r.raise_for_status()
            k = r.json()
            if k:
                return dict(price=float(k[-1][4]), high=max(float(x[2]) for x in k),
                            low=min(float(x[3]) for x in k), time=time.time(), source="Binance 1m")
        except Exception as e:
            _mark_bad(host, e)
            continue
    r = requests.get(f"https://api.exchange.coinbase.com/products/{base}-USD/ticker", headers=UA, timeout=(3, 8))
    r.raise_for_status()
    p = float(r.json()["price"])
    return dict(price=p, high=p, low=p, time=time.time(), source="Coinbase ticker")


def psx_board() -> pd.DataFrame:
    """The whole PSX regular-market trading board (every symbol's current price) in ONE request, cached
    10 s. Used for bulk live prices so a radar batch doesn't download the board once per symbol."""
    def go():
        load_psxdata()
        from psxdata.scrapers.realtime import RealtimeScraper
        b = RealtimeScraper().fetch("REG", "main")
        if b is None or b.empty:
            raise ValueError("empty trading board")
        b = b.copy()
        b["symbol"] = b["symbol"].astype(str).str.upper().str.strip()
        # psxdata only converts ldcp/current/change/volume to numbers; open/high/low arrive as TEXT
        # such as "1,234.50" or "-". float() on that text crashed live_prices for the WHOLE batch
        # (every row lost its live price) and today's candle for any stock priced 1,000 or more.
        for c in ("ldcp", "open", "high", "low", "current", "change", "change_pct", "volume"):
            if c in b.columns:
                b[c] = pd.to_numeric(b[c].astype(str).str.replace(",", "", regex=False)
                                     .str.replace("%", "", regex=False).str.strip(), errors="coerce")
        b.attrs["at"] = time.time()
        return b.drop_duplicates("symbol").set_index("symbol")
    return cached(("psx_board",), 10, go, error_ttl=30)


def _psx_live(symbol: str, since: float) -> dict:
    sym = symbol.upper()
    # 1) Intraday ticks from the PSX data portal (same site psxdata uses, with its request token).
    try:
        t = psx_intraday(sym)
        if not t.empty:
            ticks = list(zip(t.time.astype(float), t.price.astype(float)))
            recent = [p for ts, p in ticks if ts >= since - 60] or [ticks[-1][1]]
            return dict(price=ticks[-1][1], high=max(recent), low=min(recent), time=ticks[-1][0],
                        source="PSX intraday")
    except Exception:
        pass
    # 2) The live trading board (current price only), shared by every symbol for 10 s.
    try:
        b = psx_board()
        if sym in b.index and not pd.isna(b.at[sym, "current"]):
            p = float(b.at[sym, "current"])
            return dict(price=p, high=p, low=p, time=b.attrs.get("at", time.time()), source="PSX trading board")
    except Exception:
        pass
    # 3) Screener snapshot (can be ~15 minutes old).
    psxdata = load_psxdata()
    q = psxdata.quote(sym, cache=False)
    # The screener names its price column "price" (it never has "current"), so the old lookup
    # always failed here and this last fallback never gave a price.
    col = None if q is None or q.empty else next((c for c in ("current", "price", "ldcp", "close")
                                                   if c in q.columns), None)
    if col is None or pd.isna(q[col].iloc[0]):
        raise ValueError(f"no live PSX price for {sym} (intraday, trading board and screener all empty)")
    p = float(q[col].iloc[0])
    return dict(price=p, high=p, low=p, time=time.time(), source="PSX screener (may lag)")


def crypto_tickers_mini() -> pd.DataFrame:
    """Every Binance spot USDT pair's 24 h mini ticker (last, open, high, low, volumes), ONE request, cached 8 s."""
    def go():
        last = None
        for host in _hosts(BINANCE_HOSTS):
            try:
                r = requests.get(f"{host}/api/v3/ticker/24hr", headers=UA, timeout=(3, 10), params={"type": "MINI"})
                r.raise_for_status()
                df = pd.DataFrame(r.json())
                df = df[df.symbol.str.endswith("USDT")].copy()
                for c in ("openPrice", "highPrice", "lowPrice", "lastPrice", "volume", "quoteVolume"):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                df["base"] = df.symbol.str[:-4]
                df.attrs["at"] = time.time()
                return df.drop_duplicates("base").set_index("base")
            except Exception as e:
                _mark_bad(host, e)
                last = e
        raise RuntimeError(f"Binance tickers unavailable: {last}")
    return cached(("crypto_mini",), 8, go, error_ttl=30)


LIVE_STALE_S = 45.0          # a bulk board older than this is frozen (its refresh keeps failing)


def _one_live(market_key: str, symbol: str) -> dict:
    """Per-symbol live quote used when the bulk source is missing, failing or frozen.

    PSX: today's intraday ticks (full-day open/high/low/volume), else the single-symbol chain
    (board, then screener). Crypto: Binance 1m klines, else Coinbase."""
    if market_key != "crypto":
        t = psx_intraday(symbol)
        if t is not None and not t.empty:
            return dict(price=float(t.price.iloc[-1]), high=float(t.price.max()), low=float(t.price.min()),
                        open=float(t.price.iloc[0]), volume=float(t.volume.sum()), chg_pct=np.nan,
                        time=float(t.time.iloc[-1]), source="PSX intraday")
    lv = dict(live_price(market_key, symbol))
    lv.setdefault("open", np.nan)
    lv.setdefault("chg_pct", np.nan)
    return lv


def _bulk_live(market_key: str, symbols: list[str]) -> dict:
    out: dict = {}
    if market_key == "crypto":
        t = crypto_tickers_mini()
        at = t.attrs.get("at", time.time())
        for s in symbols:
            b = crypto_base(s)
            if b in t.index:
                r = t.loc[b]
                o = float(r.openPrice)
                out[s] = dict(price=float(r.lastPrice), high=float(r.highPrice), low=float(r.lowPrice), open=o,
                              chg_pct=(float(r.lastPrice) / o - 1) * 100 if o else np.nan, time=at,
                              source="Binance 24h ticker")
        return out
    b = psx_board()
    at = b.attrs.get("at", time.time())
    for s in symbols:
        k = s.upper()
        if k in b.index and not pd.isna(b.at[k, "current"]):
            r = b.loc[k]
            p = float(r["current"])
            ld = float(r["ldcp"]) if "ldcp" in b.columns and not pd.isna(r["ldcp"]) else np.nan
            out[s] = dict(price=p, high=float(r["high"]) if "high" in b.columns and not pd.isna(r.get("high")) else p,
                          low=float(r["low"]) if "low" in b.columns and not pd.isna(r.get("low")) else p,
                          open=float(r["open"]) if "open" in b.columns and not pd.isna(r.get("open")) else np.nan,
                          chg_pct=(p / ld - 1) * 100 if ld and np.isfinite(ld) else np.nan, ldcp=ld,
                          volume=float(r["volume"]) if "volume" in b.columns and not pd.isna(r.get("volume")) else np.nan,
                          time=at, source="PSX trading board")
    return out


def live_prices(market_key: str, symbols: list[str], fallback: list[str] | None = None,
                wait: float = 4.0) -> dict:
    """Bulk live prices: {symbol: dict(price, high, low, open, chg_pct, time, source, stale)}.

    One request covers every symbol (PSX trading board / Binance 24 h tickers). Symbols in `fallback`
    that the bulk source is missing, or that it only has as a FROZEN copy (its refresh has been failing
    for over LIVE_STALE_S), are fetched one by one in the background, waiting at most `wait` seconds;
    stragglers land in the cache for the next refresh. Nothing is guessed: a symbol no source has is
    left out, and a frozen bulk price is kept only with stale=True."""
    out: dict = {}
    if not symbols:
        return out
    try:
        out = _bulk_live(market_key, symbols)
    except Exception:
        if not fallback:
            raise
    now = time.time()
    for v in out.values():
        v["stale"] = bool(now - _f0(v.get("time")) > LIVE_STALE_S)
    need = [s for s in dict.fromkeys(fallback or []) if s not in out or out[s].get("stale")]
    if need:
        futs = {s: _BG.submit(_one_live, market_key, s) for s in need}
        deadline = time.time() + wait
        for s, fu in futs.items():
            try:
                lv = fu.result(timeout=max(0.0, deadline - time.time()))
            except Exception:
                continue                     # timed out (finishes in the background) or no source has it
            if np.isfinite(_f0(lv.get("price"))):
                lv["stale"] = False
                out[s] = lv
    return out


def _f0(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


# ----------------------------------------------------------------------------
# Intraday candles (scalping)
# ----------------------------------------------------------------------------
INTRADAY_MINUTES = {"5m": 5, "15m": 15, "1h": 60, "4h": 240}


def crypto_intraday(symbol: str, interval: str = "15m", limit: int = 1000) -> pd.DataFrame:
    """The last `limit` COMPLETED intraday candles from Binance spot (UTC). The candle still forming is dropped."""
    base = crypto_base(symbol)
    if interval not in INTRADAY_MINUTES:
        raise ValueError(f"interval must be one of {', '.join(INTRADAY_MINUTES)}")

    def go():
        last_err: Exception | None = None
        for host in _hosts(BINANCE_HOSTS):
            try:
                r = requests.get(f"{host}/api/v3/klines", headers=UA, timeout=TIMEOUT,
                                 params={"symbol": f"{base}USDT", "interval": interval, "limit": min(limit + 1, 1000)})
                r.raise_for_status()
                k = r.json()
                if not k:
                    raise ValueError("no candles returned")
                now_ms = time.time() * 1000
                k = [x for x in k if float(x[6]) < now_ms]          # x[6] = close time: keep finished candles only
                df = pd.DataFrame([x[:6] for x in k], columns=COLS)
                df["date"] = pd.to_datetime(df["date"], unit="ms")
                for col in COLS[1:]:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["close"]).reset_index(drop=True)
                df.attrs.update(source=f"Binance spot {interval}", pair=f"{base}/USDT")
                return df
            except Exception as e:
                _mark_bad(host, e)
                last_err = e
        raise last_err or RuntimeError("Binance unavailable")
    return cached(("crypto_intra", base, interval, limit), min(60, INTRADAY_MINUTES[interval] * 20), go)


def psx_intraday(symbol: str) -> pd.DataFrame:
    """Today's ticks from the PSX data portal: columns time (UTC seconds), price, volume. Empty if unavailable."""
    sym = symbol.upper()

    def go():
        try:
            load_psxdata()
            from psxdata.constants import BASE_URL
            from psxdata.scrapers.base import BaseScraper
            resp = BaseScraper()._request("GET", f"{BASE_URL}/timeseries/int/{sym}")
            rows = (resp.json() or {}).get("data") or []
            t = pd.DataFrame([(float(x[0]), float(x[1]), float(x[2]) if len(x) > 2 and x[2] is not None else 0.0)
                              for x in rows if len(x) >= 2], columns=["time", "price", "volume"])
            if t.empty:
                return t
            day = pd.to_datetime(t.time, unit="s") + pd.Timedelta(hours=5)
            return t[day.dt.normalize() == day.max().normalize()].sort_values("time").reset_index(drop=True)
        except Exception:
            return pd.DataFrame(columns=["time", "price", "volume"])
    return cached(("psx_intra", sym), 10, go)


def today_bar(market_key: str, symbol: str) -> dict | None:
    """Today's still-forming daily candle from live data: dict(date, open, high, low, close, volume, source),
    or None when there is no trading today / no live feed. Shares the 10 s intraday caches."""
    try:
        if market_key == "crypto":
            today = pd.Timestamp(datetime.now(timezone.utc).date())
            fr = crypto_intraday(symbol, "1h")
            fr = fr[pd.to_datetime(fr.date) >= today]
            try:
                p = float(live_price("crypto", symbol).get("price", np.nan))
            except Exception:
                p = np.nan
            if fr.empty and not np.isfinite(p):
                return None
            hs = ([float(fr.high.max())] if len(fr) else []) + ([p] if np.isfinite(p) else [])
            ls = ([float(fr.low.min())] if len(fr) else []) + ([p] if np.isfinite(p) else [])
            return dict(date=today, open=float(fr.open.iloc[0]) if len(fr) else p, high=max(hs), low=min(ls),
                        close=p if np.isfinite(p) else float(fr.close.iloc[-1]),
                        volume=float(fr.volume.sum()) if len(fr) else 0.0, source="Binance 1h + live price")
        sym = symbol.upper()
        t = psx_intraday(sym)
        if t is not None and not t.empty:
            day = (pd.to_datetime(t.time.max(), unit="s") + pd.Timedelta(hours=5)).normalize()
            return dict(date=day, open=float(t.price.iloc[0]), high=float(t.price.max()),
                        low=float(t.price.min()), close=float(t.price.iloc[-1]), volume=float(t.volume.sum()),
                        source="PSX intraday ticks")
        # No ticks: fall back to the live trading board (today's open/high/low/current), weekdays only.
        now = pd.Timestamp.now(tz="Asia/Karachi")
        if now.weekday() >= 5:
            return None
        b = psx_board()
        if sym not in b.index or pd.isna(b.at[sym, "current"]):
            return None
        r = b.loc[sym]
        c = float(r["current"])

        def g(col):
            v = r.get(col) if col in b.columns else None
            return float(v) if v is not None and not pd.isna(v) and float(v) > 0 else c
        vol = r.get("volume") if "volume" in b.columns else 0.0
        if not vol or pd.isna(vol) or float(vol) <= 0:
            return None                                  # nothing traded today (holiday / pre-open)
        return dict(date=now.tz_localize(None).normalize(), open=g("open"), high=max(g("high"), c),
                    low=min(g("low"), c), close=c, volume=float(vol), source="PSX trading board")
    except Exception:
        return None


def with_today(raw: pd.DataFrame, bar: dict | None) -> pd.DataFrame:
    """`raw` daily history with today's live candle added (or replacing a partial row for today).

    Returns `raw` itself when there's nothing newer. The result carries attrs live_bar (the bar) and
    prev_close (the last completed close), and is memoised on the bar so reruns reuse one frame."""
    if bar is None or raw is None or raw.empty or not np.isfinite(bar.get("close", np.nan)):
        return raw
    day = pd.Timestamp(bar["date"]).tz_localize(None) if pd.Timestamp(bar["date"]).tzinfo else pd.Timestamp(bar["date"])
    dates = pd.to_datetime(raw["date"])
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    last = dates.iloc[-1].normalize()
    if day < last or (day - last).days > 10:
        return raw                                       # older than history, or history is out of date
    ref = float(raw["close"].iloc[-2 if day == last and len(raw) > 1 else -1])
    if ref > 0 and not 0.5 < float(bar["close"]) / ref < 1.5:
        return raw                                       # implausible jump: a bad feed, not a real move
    vals = tuple(round(float(bar[k]), 6) for k in ("open", "high", "low", "close", "volume"))
    if day == last:
        row = raw.iloc[-1]
        if all(abs(float(row[k]) - v) < 1e-9 for k, v in zip(("open", "high", "low", "close", "volume"), vals)):
            return raw                                   # end-of-day file already has exactly this bar
    key = ("with_today", id(raw), len(raw), str(raw["date"].iloc[-1]), str(day.date()), vals)

    def go():
        base = raw.iloc[:-1] if day == last else raw
        new = dict(zip(COLS, (day,) + vals))
        if pd.api.types.is_datetime64_any_dtype(raw["date"]) and getattr(raw["date"].dt, "tz", None) is not None:
            new["date"] = day.tz_localize(raw["date"].dt.tz)
        elif not pd.api.types.is_datetime64_any_dtype(raw["date"]):
            new["date"] = type(raw["date"].iloc[-1])(day.date()) if hasattr(raw["date"].iloc[-1], "year") else day
        out = pd.concat([base, pd.DataFrame([new])], ignore_index=True)
        out.attrs.update(raw.attrs)
        out.attrs["source"] = f"{raw.attrs.get('source', '')} + today live ({bar.get('source', 'live')})".strip()
        out.attrs["live_bar"] = dict(bar)
        out.attrs["prev_close"] = float(base["close"].iloc[-1])
        return out
    return memo(key, go, size=32)


def live_price(market_key: str, symbol: str, since: float | None = None) -> dict:
    """Live price of one symbol. Cached for 5 s (per minute of `since`), so the top strip, the cockpit,
    the watcher and portfolio valuation share one request instead of each making their own."""
    since = since or (time.time() - 300)
    key = ("live", market_key, symbol.upper(), int(since // 60))
    if market_key == "crypto":
        return cached(key, 5, lambda: _crypto_live(crypto_base(symbol), since), error_ttl=15, stale_ok=False)
    return cached(key, 5, lambda: _psx_live(symbol, since), error_ttl=15, stale_ok=False)


def open_trade_bars(market_key: str, symbol: str, since) -> pd.DataFrame:
    """Candles since a trade was opened, for live trade management (manage.advise): crypto = 1-hour candles,
    PSX = daily candles; plus the live price as a last row so a pump happening NOW counts. Oldest first."""
    since = pd.Timestamp(since)
    if since.tzinfo is not None:
        since = since.tz_convert("UTC").tz_localize(None)
    if market_key == "crypto":
        b = crypto_intraday(symbol, "1h", 1000)
        b = b[pd.to_datetime(b["date"]) >= since.floor("h")]
    else:
        b = psx_history(symbol, 1)
        b = b[pd.to_datetime(b["date"]).dt.normalize() >= since.normalize()]
    b = b[["date", "open", "high", "low", "close"]].copy()
    try:
        lp = live_price(market_key, symbol)
        p = float(lp.get("price") or np.nan)
        if np.isfinite(p):
            b = pd.concat([b, pd.DataFrame([dict(date=pd.Timestamp.now("UTC").tz_localize(None), open=p, high=p,
                                                 low=p, close=p)])], ignore_index=True)
    except Exception:
        pass
    return b.reset_index(drop=True)
