"""News check for Mizan: recent headlines, whether they are good or bad, and how price reacted.

Sources (free, no key): Google News RSS search, with Bing News RSS as a fallback. Google News
collects Business Recorder, Dawn, The Express Tribune, Profit, Mettis and many others.

How news is used (and how it isn't):
- News is mostly a RISK FILTER. By the time a headline is public, much of the move has often
  happened. So fresh bad news or a big event (results, policy rate, IMF, budget) is a reason
  to be careful or wait; good news alone is never a reason to buy.
- The price reaction tells you what the market thought: good news with a falling price
  ("sold on the news") is a warning; bad news that price shrugs off is a sign of strength.
- Ratings come from a finance word list (works offline, no key), or from the AI provider in the
  sidebar when you ask for it. Both can misread a headline; open the link before acting.
"""
from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Mizan trading assistant)"}

CRYPTO_NAMES = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "BNB": "BNB", "XRP": "XRP",
    "ADA": "Cardano", "DOGE": "Dogecoin", "AVAX": "Avalanche", "DOT": "Polkadot",
    "LINK": "Chainlink", "LTC": "Litecoin", "TRX": "Tron", "TON": "Toncoin", "MATIC": "Polygon",
    "POL": "Polygon", "ATOM": "Cosmos", "NEAR": "NEAR Protocol", "XLM": "Stellar",
    "BCH": "Bitcoin Cash", "UNI": "Uniswap", "APT": "Aptos", "ARB": "Arbitrum", "OP": "Optimism",
    "SUI": "Sui", "SHIB": "Shiba Inu", "PEPE": "Pepe", "FIL": "Filecoin", "ICP": "Internet Computer",
}

# ----------------------------------------------------------------------------
# Word list: (phrase, weight). Longer phrases are matched first and their words removed, so
# "rate cut" counts once as positive and isn't also caught by a negative word.
# ----------------------------------------------------------------------------
POSITIVE = [
    ("record profit", 3), ("profit rises", 2), ("profit up", 2), ("profit jumps", 3), ("profit surges", 3),
    ("earnings rise", 2), ("earnings up", 2), ("beats estimates", 3), ("higher dividend", 2),
    ("interim dividend", 2), ("final dividend", 2), ("cash dividend", 2), ("bonus shares", 2),
    ("rate cut", 3), ("cuts policy rate", 3), ("cuts interest rate", 3), ("cuts rate", 3),
    ("eases rate", 2), ("imf approves", 3), ("staff level agreement", 3), ("staff-level agreement", 3),
    ("tranche approved", 2), ("rating upgrade", 3), ("upgrades rating", 3), ("upgraded", 2),
    ("all-time high", 2), ("record high", 2), ("wins contract", 2), ("bags order", 2),
    ("share buyback", 2), ("buyback", 2), ("inflows", 1), ("foreign buying", 2), ("rally", 2),
    ("rallies", 2), ("surge", 2), ("surges", 2), ("soars", 2), ("jumps", 1), ("gains", 1),
    ("rises", 1), ("climbs", 1), ("bullish", 2), ("recovery", 1), ("rebound", 1), ("rebounds", 1),
    ("expansion", 1), ("expands", 1), ("approval", 1), ("approved", 1), ("growth", 1), ("profit", 1),
    ("dividend", 1), ("payout", 1), ("etf inflows", 2), ("adoption", 1), ("upgrade", 2), ("beat", 1),
    ("inflation eases", 2), ("inflation falls", 2), ("inflation slows", 2), ("reserves rise", 2),
    ("surplus", 1), ("green", 1), ("positive", 1), ("strong", 1),
]
NEGATIVE = [
    ("loss widens", 3), ("posts loss", 3), ("net loss", 3), ("profit falls", 2), ("profit drops", 2),
    ("profit down", 2), ("profit declines", 2), ("earnings fall", 2), ("misses estimates", 3),
    ("no dividend", 2), ("skips dividend", 2), ("rate hike", 3), ("raises policy rate", 3),
    ("hikes rate", 3), ("raises interest rate", 3), ("rating downgrade", 3), ("downgrades", 3),
    ("downgraded", 3), ("default", 3), ("circular debt", 2), ("plant shutdown", 3), ("shutdown", 2),
    ("suspends", 2), ("suspended", 2), ("halted", 2), ("halts", 2), ("trading halt", 3),
    ("delisting", 3), ("delisted", 3), ("fraud", 3), ("scam", 3), ("probe", 2), ("investigation", 2),
    ("lawsuit", 2), ("penalty", 2), ("fined", 2), ("ban", 2), ("hack", 3), ("hacked", 3),
    ("exploit", 3), ("outflows", 1), ("foreign selling", 2), ("sell-off", 2), ("selloff", 2),
    ("plunge", 3), ("plunges", 3), ("crash", 3), ("crashes", 3), ("tumbles", 2), ("slumps", 2),
    ("slump", 2), ("falls", 1), ("drops", 1), ("declines", 1), ("slides", 1), ("loses", 1), ("loss", 2),
    ("bearish", 2), ("red", 1), ("deficit widens", 2), ("inflation rises", 2), ("inflation jumps", 2),
    ("rupee falls", 2), ("devaluation", 2), ("new tax", 2), ("super tax", 2), ("tax hike", 2),
    ("strike", 1), ("protest", 1), ("uncertainty", 1), ("concerns", 1), ("pressure", 1), ("weak", 1),
    ("negative", 1), ("liquidation", 2), ("liquidations", 2), ("sec sues", 3), ("rejects", 2),
]
# Big scheduled or price-moving events: trade smaller (or wait) around these.
EVENTS = [
    ("results", "results"), ("financial results", "results"), ("earnings", "results"),
    ("board meeting", "board meeting"), ("quarterly", "results"), ("half-year", "results"),
    ("annual accounts", "results"), ("eps", "results"), ("dividend", "dividend"), ("book closure", "dividend"),
    ("right issue", "rights issue"), ("rights issue", "rights issue"), ("merger", "merger"),
    ("acquisition", "takeover"), ("takeover", "takeover"), ("delist", "delisting"),
    ("policy rate", "SBP policy rate"), ("monetary policy", "SBP policy rate"), ("mpc", "SBP policy rate"),
    ("imf", "IMF"), ("budget", "budget"), ("election", "election"), ("fomc", "US Fed decision"),
    ("fed ", "US Fed decision"), ("cpi", "inflation data"), ("halving", "halving"), ("etf", "ETF decision"),
    ("hack", "hack"), ("lawsuit", "legal action"), ("sec ", "regulator action"),
]


def _norm(t: str) -> str:
    return " " + re.sub(r"[^a-z0-9%\-\s]", " ", t.lower()) + " "


def rate_headline(title: str) -> tuple[str, float, str, list[str]]:
    """Word-list rating: (sentiment, score, impact, events)."""
    text = _norm(title)
    score = 0.0
    # match longest phrases first, across both lists, and blank them out once used
    phrases = sorted([(p, w) for p, w in POSITIVE] + [(p, -w) for p, w in NEGATIVE],
                     key=lambda x: -len(x[0]))
    for p, w in phrases:
        pat = f" {p} "
        while pat in text:
            score += w
            text = text.replace(pat, " # ", 1)
    full = _norm(title)
    events = sorted({name for key, name in EVENTS if f" {key.strip()} " in full})
    sentiment = "positive" if score >= 1.5 else "negative" if score <= -1.5 else "neutral"
    strong = abs(score) >= 3
    impact = "high" if events or strong else "medium" if sentiment != "neutral" else "low"
    return sentiment, score, impact, events


# ----------------------------------------------------------------------------
# Fetching
# ----------------------------------------------------------------------------
def parse_rss(xml_text: str) -> list[dict]:
    """Items from an RSS 2.0 feed: title, link, source, published (UTC)."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        src_el = it.find("source")
        source = (src_el.text or "").strip() if src_el is not None and src_el.text else ""
        if not source and " - " in title:
            source = title.rsplit(" - ", 1)[1].strip()
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3].strip()
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate") or "")
            pub = pub.astimezone(timezone.utc) if pub.tzinfo else pub.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            pub = None
        if title and link:
            out.append(dict(title=title, link=link, source=source or "News", published=pub))
    return out


def _get(url: str) -> list[dict]:
    r = requests.get(url, headers=UA, timeout=6)
    r.raise_for_status()
    return parse_rss(r.text)


def search(query: str, days: int = 14) -> tuple[list[dict], str]:
    """Search news. Returns (items, source used or error message)."""
    q = quote_plus(f"{query} when:{days}d")
    tries = [
        ("Google News", f"https://news.google.com/rss/search?q={q}&hl=en-PK&gl=PK&ceid=PK:en"),
        ("Bing News", f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss&setlang=en"),
    ]
    errors = []
    for name, url in tries:
        try:
            items = _get(url)
            if items:
                return items, name
        except Exception as e:                                   # network, blocked, bad feed
            errors.append(f"{name}: {type(e).__name__}")
    return [], ("; ".join(errors) or "no results")


def psx_company(symbol: str) -> tuple[str, str]:
    """(short company name, sector) from psxdata; falls back to the ticker."""
    try:
        import data as _data
        psxdata = _data.load_psxdata()
        s = psxdata.symbols()
        row = s[s.symbol.astype(str).str.upper() == symbol.upper()]
        if len(row):
            name = str(row.iloc[0]["name"])
            sector = str(row.iloc[0].get("sector_name", "") or "")
            short = re.sub(r"\b(limited|ltd\.?|company|co\.?|corporation|\(pakistan\)|pakistan\s*$)\b", "",
                           name, flags=re.I)
            short = re.sub(r"\s+", " ", short).strip(" .,-") or name
            return short, sector
    except Exception:
        pass
    return symbol.upper(), ""


def queries(market_key: str, symbol: str, name: str) -> dict[str, str]:
    if market_key == "crypto":
        base = symbol.split("/")[0].split("-")[0].upper()
        coin = CRYPTO_NAMES.get(base, base)
        return {"company": f'"{coin}" crypto' if coin != base else f"{base} crypto",
                "market": '"crypto market" OR "bitcoin price"',
                "economy": '"Federal Reserve" OR "US inflation" OR "crypto regulation"'}
    company = f'"{name}"' if name.upper() != symbol.upper() else f'"{symbol}" PSX'
    return {"company": f"{company} OR \"{symbol.upper()}\" PSX",
            "market": '"Pakistan Stock Exchange" OR "KSE-100" OR "PSX"',
            "economy": '"State Bank of Pakistan" OR "policy rate" OR "IMF Pakistan" OR "Pakistan budget"'}


# ----------------------------------------------------------------------------
# Rating, reaction and summary
# ----------------------------------------------------------------------------
def item_id(it: dict) -> str:
    return hashlib.sha1((it["title"] + it["link"]).encode()).hexdigest()[:12]


def price_reaction(d: pd.DataFrame, published) -> dict:
    """Close before the headline vs the next close and the latest close (both in %)."""
    if published is None or d.empty:
        return dict(next_pct=np.nan, since_pct=np.nan, bars_since=np.nan)
    pub = pd.Timestamp(published).tz_convert("Asia/Karachi").tz_localize(None).normalize()
    dates = pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize()
    before = np.flatnonzero((dates < pub).to_numpy())
    if not len(before):
        return dict(next_pct=np.nan, since_pct=np.nan, bars_since=np.nan)
    b = before[-1]
    ref = float(d["close"].iloc[b])
    nxt = float(d["close"].iloc[b + 1]) if b + 1 < len(d) else np.nan
    last = float(d["close"].iloc[-1])
    return dict(next_pct=(nxt / ref - 1) * 100 if ref > 0 else np.nan,
                since_pct=(last / ref - 1) * 100 if ref > 0 and b + 1 < len(d) else np.nan,
                bars_since=len(d) - 1 - b)


def reaction_label(sentiment: str, since: float) -> str:
    if np.isnan(since):
        return "Not traded yet"
    if sentiment == "positive":
        return "Market agrees" if since > 1 else "Sold on the news" if since < -1 else "Little reaction"
    if sentiment == "negative":
        return "Market agrees" if since < -1 else "Shrugged off" if since > 1 else "Little reaction"
    return "Up since" if since > 1 else "Down since" if since < -1 else "Little reaction"


@dataclass
class Mood:
    label: str = "No recent news"
    tone: str = "wait"
    score: float = 0.0          # -100 (all bad) to +100 (all good), recent and high-impact count more
    pos: int = 0
    neg: int = 0
    neu: int = 0
    events: list[str] = field(default_factory=list)


def mood(df: pd.DataFrame, now: datetime | None = None) -> Mood:
    m = Mood()
    if df is None or df.empty:
        return m
    now = now or datetime.now(timezone.utc)
    w_imp = {"high": 2.0, "medium": 1.0, "low": 0.5}
    sgn = {"positive": 1, "negative": -1, "neutral": 0}
    tot = acc = 0.0
    for r in df.itertuples():
        age = (now - r.published).total_seconds() / 86400 if r.published is not None and not pd.isna(r.published) else 7
        w = w_imp.get(r.impact, 1) * float(np.exp(-max(age, 0) / 4))      # half-life about 3 days
        tot += w
        acc += w * sgn.get(r.sentiment, 0)
    m.score = acc / tot * 100 if tot else 0.0
    m.pos, m.neg = int((df.sentiment == "positive").sum()), int((df.sentiment == "negative").sum())
    m.neu = len(df) - m.pos - m.neg
    recent = df[np.array([p is not None and not pd.isna(p) and (now - p).days <= 3 for p in df.published], bool)]
    m.events = sorted({e for ev in recent.events for e in ev})
    if m.score >= 25:
        m.label, m.tone = "Mostly positive", "buy"
    elif m.score <= -25:
        m.label, m.tone = "Mostly negative", "sell"
    else:
        m.label, m.tone = "Mixed or quiet", "wait"
    return m


def build(items: list[dict], d: pd.DataFrame, overrides: dict | None = None, max_items: int = 25) -> pd.DataFrame:
    """Rated, de-duplicated, newest-first table, with the price reaction to each headline."""
    overrides = overrides or {}
    seen, rows = set(), []
    for it in sorted(items, key=lambda x: x["published"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True):
        key = re.sub(r"\W+", " ", it["title"].lower()).strip()[:80]
        if key in seen:
            continue
        seen.add(key)
        s, sc, imp, ev = rate_headline(it["title"])
        iid = item_id(it)
        why, by = "", "word list"
        if iid in overrides:
            o = overrides[iid]
            s, imp, why, by = o.get("sentiment", s), o.get("impact", imp), o.get("why", ""), "AI"
        rx = price_reaction(d, it["published"])
        rows.append(dict(id=iid, published=it["published"], title=it["title"], source=it["source"],
                         link=it["link"], sentiment=s, impact=imp, events=ev, why=why, rated_by=by,
                         next_pct=rx["next_pct"], since_pct=rx["since_pct"],
                         reaction=reaction_label(s, rx["since_pct"])))
        if len(rows) >= max_items:
            break
    return pd.DataFrame(rows, columns=["id", "published", "title", "source", "link", "sentiment", "impact",
                                       "events", "why", "rated_by", "next_pct", "since_pct", "reaction"])


# ----------------------------------------------------------------------------
# Optional AI rating (uses whichever provider the sidebar is set to)
# ----------------------------------------------------------------------------
AI_PROMPT = """Rate each headline's likely effect on the price of {who} over the next few days.
Return ONLY a JSON array, no other text: [{{"id": "...", "sentiment": "positive|negative|neutral",
"impact": "high|medium|low", "why": "under 15 words"}}]. "high" = results, dividends, policy rate,
IMF, regulation, default, hacks or anything that usually moves price a lot. Rate only what the
headline says; don't guess at details it doesn't contain.

Headlines:
{lines}"""


def ai_rate(df: pd.DataFrame, who: str, call) -> dict:
    """call(prompt) -> text. Returns {id: {sentiment, impact, why}}; empty on any failure."""
    if df.empty:
        return {}
    lines = "\n".join(f'{r.id}: {r.title} ({r.source})' for r in df.itertuples())
    text = call(AI_PROMPT.format(who=who, lines=lines))
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return {}
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for a in arr if isinstance(arr, list) else []:
        if not isinstance(a, dict) or "id" not in a:
            continue
        s = str(a.get("sentiment", "")).lower()
        i = str(a.get("impact", "")).lower()
        if s in ("positive", "negative", "neutral") and i in ("high", "medium", "low"):
            out[str(a["id"])] = dict(sentiment=s, impact=i, why=str(a.get("why", ""))[:140])
    return out


def readiness_checks(company: Mood, market: Mood, economy: Mood, company_df: pd.DataFrame,
                     is_crypto: bool, now: datetime | None = None) -> list[tuple[str, str, str]]:
    """Checks folded into Trade readiness. Good news never upgrades a trade; bad news can block it."""
    now = now or datetime.now(timezone.utc)
    ck = []
    if company_df.empty:
        fresh_bad = company_df
    else:
        recent = np.array([p is not None and not pd.isna(p) and (now - p).days <= 2 for p in company_df.published])
        fresh_bad = company_df[(company_df.sentiment == "negative").to_numpy() &
                               (company_df.impact == "high").to_numpy() & recent]
    name = "Coin news" if is_crypto else "Company news"
    if len(fresh_bad):
        ck.append((name, "fail", f"Fresh high-impact bad news: \"{fresh_bad.iloc[0].title[:90]}\". "
                                 "Wait for the price to settle before buying."))
    elif company.tone == "sell":
        ck.append((name, "warn", f"News mood is {company.label.lower()} ({company.neg} bad, {company.pos} good)."))
    elif company_df.empty:
        ck.append((name, "pass", "No company news in the last two weeks."))
    else:
        ck.append((name, "pass", f"News mood: {company.label.lower()} ({company.pos} good, {company.neg} bad)."))
    ev = sorted(set(company.events) | set(market.events) | set(economy.events))
    if ev:
        ck.append(("Big events in the news", "warn",
                   "In the last 3 days: " + ", ".join(ev) + ". Prices can gap around these; trade smaller "
                   "or wait for the reaction."))
    mk = economy if economy.tone == "sell" else market
    if market.tone == "sell" or economy.tone == "sell":
        ck.append(("Market and economy news", "warn", f"{'Economy' if mk is economy else 'Market'} news is "
                                                       "mostly negative; most stocks fall with the market."))
    return ck
