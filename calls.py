"""Call tracker: paste the calls you get from a WhatsApp / Telegram group and score them honestly.

Signal groups show their winners. This module keeps every call, including the ones nobody
mentions again, and checks each against the real daily candles.

Reading a call
--------------
A pasted message is read block by block:

    MLCF
    Buy, 104- 106
    SL, 100
    T, 108- 110- 113- 120- 134

A line with only a symbol starts a call; "Buy" gives the buy range (one or two numbers), "SL" the
stop, "T" / "TP" / "Target" the targets. Dashes, commas and "to" all work as separators.

The arithmetic of a call (before any price is known)
----------------------------------------------------
From the TOP of the buy range (the price you often end up paying): the loss to the stop, the gain
to the first target, reward:risk, and the win rate the call NEEDS to break even. Risking 6 to make
2 needs 75% wins. A group can be "right" most days and still lose its followers money.

Scoring against real prices (daily candles, cautious where the candle can't tell)
---------------------------------------------------------------------------------
* Fill: within FILL_DAYS sessions the price must trade at or below the top of the buy range. If it
  opens inside or below the range you get the open; if it opens above and dips in, the top of the
  range. If it never comes back: "Not filled" (the call ran without you). If it opens at or under
  the stop: "No trade".
* After the fill, day by day for up to MAX_DAYS sessions: stop touched -> "Stop hit". First target
  touched -> "Target 1 hit". BOTH on the same day -> counted as a stop (a daily candle doesn't say
  which came first). Neither in time -> "Time exit" at the last close.
* The result is for selling everything at the first target, after costs on both sides. How many
  further targets were reached before the stop is recorded too (`best`).

Plain pandas/numpy; the store is the same JSON file the briefing uses.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import board

PKT = timezone(timedelta(hours=5))
FILL_DAYS = 3            # sessions the buy range stays valid
MAX_DAYS = 20            # sessions to wait for target 1 or the stop
MAX_CALLS = 2000
_NUM = r"\d+(?:\.\d+)?"
_SYM = re.compile(r"^[^\w]*([A-Z][A-Z0-9]{1,9})[^\w]*$")
_SKIP = {"BUY", "SL", "TP", "T", "TARGET", "TARGETS", "SELL", "STOP", "STOPLOSS", "CMP", "NOTE", "PSX", "KSE",
         "POTENTIAL", "TODAY", "ITEMS", "SETUPS", "CALL", "CALLS", "ENTRY"}


def _numbers(text: str) -> list[float]:
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)           # 1,250 -> 1250 (no space after the comma)
    return [float(x) for x in re.findall(_NUM, text)]


def parse(text: str) -> list[dict]:
    """Calls found in a pasted message: dict(symbol, buy_lo, buy_hi, sl, targets). Incomplete ones are dropped."""
    out, cur = [], None

    def close():
        nonlocal cur
        if cur and cur.get("buy_hi") and cur.get("sl") and cur.get("targets"):
            t = sorted(x for x in cur["targets"] if x > cur["buy_hi"])
            if t and cur["sl"] < cur["buy_lo"]:
                out.append(dict(symbol=cur["symbol"], buy_lo=cur["buy_lo"], buy_hi=cur["buy_hi"], sl=cur["sl"],
                                targets=t))
        cur = None

    for raw in (text or "").replace("\r", "").split("\n"):
        line = raw.strip().strip("*_~").strip()
        if not line:
            continue
        up = line.upper()
        m = _SYM.match(line)
        if m and m.group(1) not in _SKIP and not re.search(r"\d{3,}", m.group(1)):
            close()
            cur = dict(symbol=m.group(1), buy_lo=None, buy_hi=None, sl=None, targets=[])
            continue
        if cur is None:
            continue
        body = re.sub(r"^[A-Z ./]*?(\d|$)", r"\1", up, count=1)       # drop the leading word(s)
        nums = _numbers(body if body else up)
        key = re.sub(r"[^A-Z]", "", up.split(",")[0].split(":")[0].split("-")[0])[:10]
        if key.startswith(("BUY", "ENTRY", "CMP")) and nums:
            cur["buy_lo"], cur["buy_hi"] = min(nums[:2]), max(nums[:2])
        elif key.startswith(("SL", "STOP")) and nums:
            cur["sl"] = nums[0]
        elif key.startswith("T") and nums:                             # T, TP, TP1, TARGET, TGT
            lead = re.match(r"^\s*(?:TP|T|TGT|TARGET)S?\s?(\d)\s*[:=]", up)      # "TP1: 108" -> ignore the "1"
            cur["targets"] += nums[1:] if lead and len(nums) > 1 else nums
    close()
    return out


def measure(c: dict, cost: float | None = None) -> dict:
    """The call's own arithmetic from the top of the buy range, after costs."""
    e, sl, t1 = float(c["buy_hi"]), float(c["sl"]), float(c["targets"][0])
    k = board.penny_cost(e) if cost is None else cost
    gain, lose = t1 * (1 - k) - e * (1 + k), e * (1 + k) - sl * (1 - k)
    return dict(risk_pct=(e - sl) / e * 100, t1_pct=(t1 - e) / e * 100, rr=(t1 - e) / (e - sl) if e > sl else np.nan,
                breakeven=100.0 if gain <= 0 else lose / (gain + lose) * 100,
                range_pct=(e - float(c["buy_lo"])) / e * 100, last_pct=(float(c["targets"][-1]) - e) / e * 100,
                n_targets=len(c["targets"]))


def table(calls: list[dict]) -> pd.DataFrame:
    rows = [dict(symbol=c["symbol"], buy_lo=c["buy_lo"], buy_hi=c["buy_hi"], sl=c["sl"],
                 targets=", ".join(f"{x:g}" for x in c["targets"]), **measure(c)) for c in calls]
    return pd.DataFrame(rows)


def score(c: dict, bars: pd.DataFrame, cost: float | None = None) -> dict:
    """What really happened to one call. `bars`: daily candles (date, open, high, low, close)."""
    out = dict(result="Waiting", ret=None, fill=None, fill_day="", exit_day="", days=None, best=0)
    if bars is None or len(bars) == 0:
        return out
    d = bars.copy()
    dt_ = pd.to_datetime(d["date"])
    if getattr(dt_.dt, "tz", None) is not None:
        dt_ = dt_.dt.tz_localize(None)
    d = d.assign(date=dt_.dt.normalize())
    d = d[d.date >= pd.Timestamp(c["date"])].sort_values("date").reset_index(drop=True)
    if d.empty:
        return out
    lo, hi, sl, tgts = float(c["buy_lo"]), float(c["buy_hi"]), float(c["sl"]), [float(x) for x in c["targets"]]
    fill, fi = None, None
    for i, r in enumerate(d.head(FILL_DAYS).itertuples()):
        if r.open <= sl:
            return dict(out, result="No trade (opened at or under the stop)", fill_day=str(r.date.date()))
        if r.open <= hi:
            fill, fi = float(r.open), i
            break
        if r.low <= hi:
            fill, fi = hi, i
            break
    if fill is None:
        if len(d) >= FILL_DAYS:
            ran = float(d.head(FILL_DAYS).high.max())
            return dict(out, result="Not filled (never came back to the buy range)",
                        best=sum(1 for t in tgts if ran >= t))
        return out
    k = board.penny_cost(fill) if cost is None else cost
    net = lambda px_: ((px_ * (1 - k)) / (fill * (1 + k)) - 1) * 100
    out.update(fill=fill, fill_day=str(d.date.iloc[fi].date()))
    top = float("-inf")
    w = d.iloc[fi:fi + MAX_DAYS]
    for j, r in enumerate(w.itertuples()):
        if r.low <= sl:                                     # the stop first, also when a target was touched the same day
            both = r.high >= tgts[0]
            px_ = min(sl, float(r.open)) if j > 0 else sl      # a gap under the stop fills at the open
            return dict(out, result="Stop hit (target touched the same day)" if both else "Stop hit", ret=net(px_),
                        exit_day=str(r.date.date()), days=j + 1, best=0)
        if r.high >= tgts[0]:
            # how far it went before the stop was touched, for information
            best, after = 0, d.iloc[fi + j:]
            for q in after.itertuples():
                if q.low <= sl and q.date != r.date:
                    break
                top = max(top, float(q.high))
            best = sum(1 for t in tgts if top >= t)
            return dict(out, result="Target 1 hit", ret=net(tgts[0]), exit_day=str(r.date.date()), days=j + 1,
                        best=best)
    if len(w) >= MAX_DAYS:
        r = w.iloc[-1]
        return dict(out, result=f"Time exit (neither in {MAX_DAYS} sessions)", ret=net(float(r.close)),
                    exit_day=str(r.date.date()), days=len(w))
    return dict(out, result="Open", ret=net(float(w.close.iloc[-1])), days=len(w))


DONE = ("Target 1 hit", "Stop hit", "Time exit")


def summary(calls: list[dict]) -> dict:
    """The honest scoreboard for a list of scored calls."""
    n = len(calls)
    filled = [c for c in calls if c.get("fill")]
    closed = [c for c in filled if str(c.get("result", "")).startswith(DONE)]
    wins = [c for c in closed if c["result"] == "Target 1 hit"]
    stops = [c for c in closed if c["result"].startswith("Stop")]
    rets = [c["ret"] for c in closed if c.get("ret") is not None]
    need = [measure(c)["breakeven"] for c in calls]
    hit = len(wins) / len(closed) * 100 if closed else np.nan
    return dict(calls=n, filled=len(filled), closed=len(closed), open=sum(1 for c in filled if c.get("result") == "Open"),
                not_filled=sum(1 for c in calls if str(c.get("result", "")).startswith(("Not filled", "No trade"))),
                waiting=sum(1 for c in calls if c.get("result", "Waiting") == "Waiting"),
                wins=len(wins), stops=len(stops), hit_rate=hit,
                needed=float(np.mean(need)) if need else np.nan,
                avg=float(np.mean(rets)) if rets else np.nan, total=float(np.sum(rets)) if rets else 0.0,
                avg_rr=float(np.nanmean([measure(c)["rr"] for c in calls])) if calls else np.nan)


def verdict(sm: dict) -> tuple[str, str]:
    """(sentence, tone) from a summary. Tone: buy / wait / sell."""
    if sm["closed"] < 20:
        return (f"Only {sm['closed']} finished calls so far. Keep logging: under 20 is too few to judge anyone "
                "(a coin toss gets 7 of 10 right about one time in six)."), "wait"
    gap = sm["hit_rate"] - sm["needed"]
    base = (f"Target 1 came first in {sm['hit_rate']:.0f}% of {sm['closed']} finished calls; their own targets and "
            f"stops need {sm['needed']:.0f}% to break even. Average result {sm['avg']:+.2f}% a call after costs.")
    if sm["avg"] > 0 and gap > 0:
        return base + " So far these calls made money when followed exactly.", "buy"
    if sm["avg"] <= 0:
        return base + " Followed exactly, these calls lost money, however many targets were celebrated.", "sell"
    return base + " The margin is thin: one bad week would erase it.", "wait"


# ----------------------------------------------------------------------------
# Store (inside the briefing's JSON file, under "calls")
# ----------------------------------------------------------------------------
def _io():
    import briefing
    return briefing._raw, briefing._write


def load() -> list[dict]:
    raw, _ = _io()
    return list(raw().get("calls") or [])


def add(found: list[dict], source: str, date: str, market: str = "psx") -> int:
    """Save parsed calls (one per source, symbol and date). Returns how many were new."""
    raw, write = _io()
    obj = raw()
    have = list(obj.get("calls") or [])
    seen = {(c["source"], c["symbol"], c["date"]) for c in have}
    new = 0
    for c in found:
        key = (source.strip() or "Unnamed", c["symbol"], str(date)[:10])
        if key in seen:
            continue
        seen.add(key)
        have.append(dict(c, source=key[0], date=key[2], market=market,
                         saved=datetime.now(PKT).strftime("%Y-%m-%d %H:%M"), result="Waiting", ret=None, fill=None,
                         fill_day="", exit_day="", days=None, best=0))
        new += 1
    obj["calls"] = have[-MAX_CALLS:]
    write(obj)
    return new


def check(fetch, progress=None) -> list[dict]:
    """Score every call that isn't finished yet. fetch(market, symbol) -> daily candles."""
    raw, write = _io()
    obj = raw()
    have = list(obj.get("calls") or [])
    todo = [c for c in have if not str(c.get("result", "")).startswith(DONE + ("Not filled", "No trade"))]
    for i, c in enumerate(todo, 1):
        try:
            c.update(score(c, fetch(c.get("market", "psx"), c["symbol"])))
        except Exception as e:
            c["result"] = c.get("result") or "Waiting"
            c["error"] = type(e).__name__
        if progress:
            progress(i, len(todo), c["symbol"])
    obj["calls"] = have
    write(obj)
    return have


def remove(source: str | None = None) -> int:
    """Delete every call of one source (or all calls when source is None). Returns how many were deleted."""
    raw, write = _io()
    obj = raw()
    have = list(obj.get("calls") or [])
    keep = [] if source is None else [c for c in have if c["source"] != source]
    obj["calls"] = keep
    write(obj)
    return len(have) - len(keep)
