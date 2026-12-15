"""Offline news fixtures: RSS feeds dated relative to now, so tests don't need the internet."""
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

HEADLINES = {
    "company": [("Company posts record profit, announces interim dividend", 1),
                ("Company board meeting to consider half-year results", 0.3),
                ("Company shares slide as regulator opens probe", 5)],
    "market": [("KSE-100 plunges 1,200 points as IMF talks stall", 0.5),
               ("PSX rally continues on foreign buying", 4)],
    "economy": [("SBP cuts policy rate by 100bps", 2)],
}


def rss(part: str) -> str:
    now = datetime.now(timezone.utc)
    items = "".join(
        f"<item><title>{t} - Business Recorder</title><link>https://example.com/{part}/{i}</link>"
        f"<pubDate>{format_datetime(now - timedelta(days=age))}</pubDate>"
        f"<source url='https://brecorder.com'>Business Recorder</source></item>"
        for i, (t, age) in enumerate(HEADLINES[part]))
    return f"<?xml version='1.0'?><rss version='2.0'><channel>{items}</channel></rss>"


def fake_search(query: str, days: int = 14):
    import news
    q = query.lower()
    part = ("economy" if ("state bank" in q or "federal reserve" in q) else
            "market" if ("kse-100" in q or "crypto market" in q) else "company")
    return news.parse_rss(rss(part)), "Google News"
