"""Crypto sentiment and catalysts for the pre-move watchlist (v4.2).

Two free sources, each optional and each failing quietly (the watchlist still runs on price/volume alone):

1. Binance announcements  - the public list behind binance.com/en/support/announcement.
   Catalysts that often come BEFORE a spot move: Binance Futures launching a perpetual for the coin,
   HODLer Airdrops / Launchpool / Megadrop, Binance Alpha, Margin or Earn adding the coin, a new spot
   pair. Warnings: delisting, Monitoring Tag, "will cease"/"remove" notices.
   NOTE: this endpoint is not part of Binance's official trading API. It is widely used and free, but
   Binance may change or block it; if it does, the watchlist shows "announcements unavailable".
2. CoinGecko trending     - the 15 coins people search for most on CoinGecko in the last 24 h: a
   practical, free proxy for a social/attention spike. Works without a key (about 5 calls a minute);
   set COINGECKO_API_KEY (free "Demo" key) for steadier limits.

Pure parsing functions (parse_announcements, parse_trending, combine) have no network and are unit-tested.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field

import requests

import data

# ---------------------------------------------------------------------------
# Settings (edit here)
# ---------------------------------------------------------------------------
ANN_URL = "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"
TRENDING_URL = "https://api.coingecko.com/api/v3/search/trending"
ANN_PAGE_SIZE = 30                 # newest announcements per category
ANN_FRESH_H = 72                   # an announcement counts as a catalyst for this many hours
CACHE_S = 600                      # sentiment is refreshed at most every 10 minutes

# (pattern in the title, kind, points, short label). First match wins, so specific patterns go first.
RULES = [
    (r"delist|will remove|cease|suspend trading|monitoring tag|removal of", "warn", -100, "Delisting / monitoring notice"),
    (r"hodler airdrop", "pos", 15, "HODLer Airdrop"),
    (r"launchpool|megadrop|launchpad", "pos", 15, "Launchpool / Megadrop"),
    (r"futures will launch|perpetual contract|usd[sⓢ]?-?m .*perpetual", "pos", 12, "Futures listing"),
    (r"binance alpha", "pos", 8, "Binance Alpha"),
    (r"will list|adds? .* on binance spot|new trading pair|opens trading", "pos", 12, "New spot listing / pair"),
    (r"margin will add|cross margin|isolated margin", "pos", 6, "Added to Margin"),
    (r"simple earn|earn will|convert", "pos", 4, "Added to Earn / Convert"),
]
TRENDING_POINTS = 8                # CoinGecko trending top 15
TRENDING_TOP7_POINTS = 10          # top 7 of the list
MAX_POINTS = 20                    # sentiment adds at most this many points to the Loading score

_TICKER_RE = re.compile(r"\(([A-Z0-9]{2,12})\)")
_STOP_WORDS = {"USDT", "USDC", "BTC", "ETH", "BNB", "FDUSD", "TRY", "EUR", "BRL", "USD", "AI", "UTC", "API"}


@dataclass
class Item:
    symbol: str
    kind: str                      # pos / warn / trend
    points: float
    label: str
    title: str = ""
    when: float = 0.0              # unix seconds
    source: str = ""


@dataclass
class Feed:
    items: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    at: float = 0.0


# ---------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------
def tickers_in(title: str) -> list[str]:
    """Coin tickers written in brackets in an announcement title, e.g. 'Binance Will List APRO (AT)'."""
    out = []
    for t in _TICKER_RE.findall(title or ""):
        if t not in _STOP_WORDS and not t.isdigit() and t not in out:
            out.append(t)
    return out


def classify(title: str) -> tuple[str, float, str] | None:
    t = (title or "").lower()
    for pat, kind, pts, label in RULES:
        if re.search(pat, t):
            return kind, pts, label
    return None


def parse_announcements(js: dict, now: float | None = None, fresh_h: float = ANN_FRESH_H) -> list[Item]:
    """Binance CMS list JSON -> catalyst items for coins named in fresh announcement titles."""
    now = time.time() if now is None else now
    out = []
    cats = ((js or {}).get("data") or {}).get("catalogs") or []
    for c in cats:
        for a in c.get("articles") or []:
            title = str(a.get("title") or "")
            when = float(a.get("releaseDate") or 0) / 1000
            if when and now - when > fresh_h * 3600:
                continue
            cl = classify(title)
            if cl is None:
                continue
            kind, pts, label = cl
            for sym in tickers_in(title):
                out.append(Item(sym, kind, pts, label, title, when, "Binance announcement"))
    return out


def parse_trending(js: dict) -> list[Item]:
    out = []
    for i, c in enumerate((js or {}).get("coins") or []):
        it = c.get("item") or {}
        sym = str(it.get("symbol") or "").upper()
        if sym:
            pts = TRENDING_TOP7_POINTS if i < 7 else TRENDING_POINTS
            out.append(Item(sym, "trend", pts, f"Trending #{i + 1} on CoinGecko", it.get("name", ""), 0.0, "CoinGecko"))
    return out


def combine(items: list[Item]) -> dict:
    """{symbol: dict(points, warn, labels, items)} - points capped at MAX_POINTS, one rule counted once."""
    out: dict = {}
    for it in items:
        d = out.setdefault(it.symbol, dict(points=0.0, warn=False, labels=[], items=[]))
        if it.label in d["labels"]:
            continue
        d["labels"].append(it.label)
        d["items"].append(it)
        if it.kind == "warn":
            d["warn"] = True
        else:
            d["points"] += it.points
    for d in out.values():
        d["points"] = 0.0 if d["warn"] else min(MAX_POINTS, d["points"])
    return out


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def fetch_announcements() -> list[Item]:
    def go():
        r = requests.get(ANN_URL, headers=data.UA, timeout=data.TIMEOUT,
                         params={"type": 1, "pageNo": 1, "pageSize": ANN_PAGE_SIZE})
        r.raise_for_status()
        return parse_announcements(r.json())
    return data.cached(("sent_ann",), CACHE_S, go, error_ttl=300)


def fetch_trending() -> list[Item]:
    def go():
        key = data_key()
        h = dict(data.UA, **({"x-cg-demo-api-key": key} if key else {}))
        r = requests.get(TRENDING_URL, headers=h, timeout=data.TIMEOUT)
        r.raise_for_status()
        return parse_trending(r.json())
    return data.cached(("sent_trend",), CACHE_S, go, error_ttl=300)


def data_key() -> str:
    v = os.environ.get("COINGECKO_API_KEY", "").strip()
    if not v:
        try:
            import streamlit as st
            v = str(st.secrets.get("COINGECKO_API_KEY", "")).strip()
        except Exception:
            v = ""
    return v


def feed() -> Feed:
    """Every source that answers; the ones that don't are listed in .errors (never raises)."""
    f = Feed(at=time.time())
    for name, fn in (("Binance announcements", fetch_announcements), ("CoinGecko trending", fetch_trending)):
        try:
            f.items.extend(fn())
        except Exception as e:
            f.errors.append(f"{name} unavailable ({type(e).__name__})")
    return f
