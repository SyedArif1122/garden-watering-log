"""Trade watcher for Mizan: tells you when to book profit.

A background thread checks the live price of every active trade and, when the
target or stop is touched (or square-off time arrives on a day trade), sends:
  * a Telegram message      (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID)
  * a Telegram VOICE CALL   (CALLMEBOT_USER, via the free CallMeBot service)
  * a WhatsApp message      (CALLMEBOT_PHONE + CALLMEBOT_APIKEY, via CallMeBot)
and shows a banner with a beep in any open Mizan tab.

The thread runs inside the app's server process, so phone alerts keep working
with the browser closed, but only while the server (e.g. the Colab tab) runs.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import requests

STORE = os.environ.get("MIZAN_ALERTS_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts.json")
CHECK_EVERY = {"crypto": 15, "psx": 30}           # seconds between price checks
NEAR = 0.75                                       # "nearly there" ping at 75% of the way to target


NEAR_PATTERN = 0.1     # pattern alerts: warn when within 10% of the pattern's width of a line


@dataclass
class Watch:
    symbol: str
    market: str            # psx / crypto
    entry: float
    target: float
    stop: float
    qty: float = 0.0
    kind: str = "day"      # day / swing / pattern (target = upper breakout line, stop = lower)
                           # / buyzone (stop = the buy price to wait for, target = the sell price)
    square_off_utc: float | None = None    # epoch seconds; day trades get a "sell now" reminder
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created: float = field(default_factory=time.time)
    status: str = "watching"               # watching / target / stop / square-off / removed
    last_price: float | None = None
    last_check: float | None = None
    source: str = ""
    near_sent: bool = False
    error: str = ""
    label: str = ""                        # e.g. the pattern name, for pattern alerts


@dataclass
class Channels:
    tg_token: str = ""
    tg_chat: str = ""
    call_user: str = ""      # Telegram @username for CallMeBot voice calls
    wa_phone: str = ""
    wa_key: str = ""
    ntfy_topic: str = ""     # phone notifications through the free ntfy app (no key needed)
    ntfy_server: str = "https://ntfy.sh"
    app_url: str = ""        # your online Mizan link: tapping a notification opens it

    def active(self) -> list[str]:
        out = []
        if self.ntfy_topic:
            out.append("Phone notification")
        if self.tg_token and self.tg_chat:
            out.append("Telegram message")
        if self.call_user:
            out.append("Telegram voice call")
        if self.wa_phone and self.wa_key:
            out.append("WhatsApp message")
        return out


def _setting(k: str) -> str:
    """From the environment, or from Streamlit's secrets when the app runs online."""
    v = os.environ.get(k, "").strip()
    if not v:
        try:
            import streamlit as st
            v = str(st.secrets.get(k, "")).strip()
        except Exception:
            v = ""
    return v


def channels_from_env() -> Channels:
    g = _setting
    return Channels(g("TELEGRAM_BOT_TOKEN"), g("TELEGRAM_CHAT_ID"), g("CALLMEBOT_USER"),
                    g("CALLMEBOT_PHONE"), g("CALLMEBOT_APIKEY"), g("NTFY_TOPIC"),
                    g("NTFY_SERVER") or "https://ntfy.sh", g("MIZAN_APP_URL"))


def notify(ch: Channels, text: str, title: str = "", priority: int = 3, tags: list[str] | None = None) -> str:
    """Push a notification to the phone's notification bar through ntfy (free app, no key).
    priority: 1 min .. 3 default .. 5 urgent (urgent breaks through do-not-disturb)."""
    lines = text.strip().split("\n")
    if title:
        body = text
    elif len(lines) > 1:
        title, body = lines[0][:120], "\n".join(lines[1:]).strip()
    else:
        title, body = "Mizan alert", text.replace("MIZAN: ", "", 1)
    payload = dict(topic=ch.ntfy_topic.strip(), title=title, message=(body or text)[:3900],
                   priority=int(priority), tags=tags or [])
    if ch.app_url:
        payload["click"] = ch.app_url
        payload["actions"] = [dict(action="view", label="Open Mizan", url=ch.app_url)]
    try:
        r = requests.post(ch.ntfy_server.rstrip("/") or "https://ntfy.sh", json=payload, timeout=15)
        return "Phone notification: sent" if r.ok else f"Phone notification: failed ({r.status_code})"
    except Exception as e:
        return f"Phone notification: failed ({type(e).__name__})"


def split_message(text: str, limit: int = 3800) -> list[str]:
    """Cut a long message into parts of at most `limit` characters, at line breaks (blank lines first)."""
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:                             # one enormous line: hard cut
            if cur:
                parts.append(cur); cur = ""
            parts.append(line[:limit]); line = line[limit:]
        if len(cur) + len(line) + 1 > limit:
            cut = cur.rfind("\n\n")                           # prefer to break between sections
            if cut > limit * 0.4:
                parts.append(cur[:cut]); cur = cur[cut + 2:]
            else:
                parts.append(cur); cur = ""
        cur = f"{cur}\n{line}" if cur else line
    if cur.strip():
        parts.append(cur)
    return [p for p in parts if p.strip()] or [text]


def send(ch: Channels, text: str, call: bool = True, title: str = "", priority: int | None = None,
         tags: list[str] | None = None) -> list[str]:
    """Send through every configured channel. Returns one status line per channel."""
    out = []
    if ch.ntfy_topic:
        out.append(notify(ch, text, title, priority if priority is not None else (5 if call else 3), tags))
    text = f"{title}\n{text}" if title else text           # chat apps get the title as the first line
    if ch.tg_token and ch.tg_chat:
        try:
            ok, code = True, 200
            for part in split_message(text):                 # Telegram refuses messages over 4,096 characters
                r = requests.post(f"https://api.telegram.org/bot{ch.tg_token}/sendMessage",
                                  data={"chat_id": ch.tg_chat, "text": part}, timeout=15)
                if not r.ok:
                    ok, code = False, r.status_code
            out.append("Telegram message: sent" if ok else f"Telegram message: failed ({code})")
        except Exception as e:
            out.append(f"Telegram message: failed ({type(e).__name__})")
    if call and ch.call_user:
        user = ch.call_user if ch.call_user.startswith(("@", "+")) else "@" + ch.call_user
        try:
            r = requests.get("https://api.callmebot.com/start.php", timeout=30, params={
                "user": user, "text": text[:250], "lang": "en-GB-Standard-B", "rpt": 2})
            out.append("Voice call: requested" if r.ok else f"Voice call: failed ({r.status_code})")
        except Exception as e:
            out.append(f"Voice call: failed ({type(e).__name__})")
    if ch.wa_phone and ch.wa_key:
        try:
            r = requests.get("https://api.callmebot.com/whatsapp.php", timeout=20, params={
                "phone": ch.wa_phone, "text": text, "apikey": ch.wa_key})
            out.append("WhatsApp: sent" if r.ok else f"WhatsApp: failed ({r.status_code})")
        except Exception as e:
            out.append(f"WhatsApp: failed ({type(e).__name__})")
    return out


def _fmt(x: float) -> str:
    a = abs(x)
    return f"{x:,.2f}" if a >= 1 else f"{x:.6g}"


class Manager:
    def __init__(self, price_fn=None):
        self.lock = threading.Lock()
        self.watches: dict[str, Watch] = {}
        self.events: list[dict] = []
        self.channels = channels_from_env()
        self.price_fn = price_fn
        self._thread: threading.Thread | None = None
        self._load()

    # -- storage -----------------------------------------------------------
    def _load(self):
        try:
            with open(STORE) as f:
                raw = json.load(f)
            for w in raw.get("watches", []):
                w = Watch(**w)
                self.watches[w.id] = w
            self.events = raw.get("events", [])[-100:]
        except Exception:
            pass

    def _save(self):
        try:
            with open(STORE, "w") as f:
                json.dump({"watches": [asdict(w) for w in self.watches.values()],
                           "events": self.events[-100:]}, f)
        except Exception:
            pass

    # -- public ------------------------------------------------------------
    def add(self, w: Watch) -> Watch:
        with self.lock:
            self.watches[w.id] = w
            self._save()
        self.start()
        return w

    def remove(self, wid: str):
        with self.lock:
            self.watches.pop(wid, None)
            self._save()

    def clear_finished(self):
        with self.lock:
            self.watches = {k: w for k, w in self.watches.items() if w.status == "watching"}
            self._save()

    def list(self) -> list[Watch]:
        with self.lock:
            return sorted(self.watches.values(), key=lambda w: w.created, reverse=True)

    def events_since(self, t: float) -> list[dict]:
        with self.lock:
            return [e for e in self.events if e["time"] > t]

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mizan-watcher")
        self._thread.start()

    # -- core --------------------------------------------------------------
    def _event(self, w: Watch, kind: str, text: str):
        sent = send(self.channels, text, call=kind in ("target", "stop", "square-off", "buy"))
        with self.lock:
            self.events.append(dict(time=time.time(), id=w.id, symbol=w.symbol, kind=kind,
                                    text=text, sent=sent))
            self._save()

    def check(self, w: Watch, now: float | None = None) -> str | None:
        """Check one watch once. Returns the event kind if something fired."""
        now = now or time.time()
        try:
            q = self.price_fn(w.market, w.symbol, w.created)
        except Exception as e:
            w.error = f"{type(e).__name__}: {str(e)[:80]}"
            return None
        w.error, w.last_price, w.last_check, w.source = "", q["price"], now, q.get("source", "")
        hi, lo = max(q["high"], q["price"]), min(q["low"], q["price"])
        gain = lambda p: (p / w.entry - 1) * 100
        qty = f" Qty {w.qty:g}." if w.qty else ""
        kind = text = None
        if w.kind == "buyzone":
            if lo <= w.stop:
                w.status = "target"
                self._event(w, "buy", f"MIZAN: {w.symbol} dipped to your buy price {_fmt(w.stop)} (now "
                                      f"{_fmt(q['price'])}). " + (f"Buy {w.qty:,.6g} now" if w.qty else "Buy now")
                                      + f" if the signal still allows, then place your sell order at {_fmt(w.target)}.")
                return "buy"
            if not w.near_sent and lo <= w.stop * 1.01:
                w.near_sent = True
                self._event(w, "near", f"MIZAN: {w.symbol} is within 1% of your buy price {_fmt(w.stop)}. "
                                       f"Price {_fmt(q['price'])}. Get ready.")
                return "near"
            return None
        if w.kind == "pattern":
            what = w.label or "the pattern"
            if hi >= w.target:
                kind = "target"
                text = (f"MIZAN: {w.symbol} is breaking UP out of {what}: price {_fmt(q['price'])} crossed "
                        f"{_fmt(w.target)}. Confirm it on the close, then check the signal before buying.")
            elif lo <= w.stop:
                kind = "stop"
                text = (f"MIZAN: {w.symbol} is breaking DOWN out of {what}: price {_fmt(q['price'])} fell below "
                        f"{_fmt(w.stop)}. If you hold it, check your exit.")
            elif not w.near_sent and (hi >= w.target - NEAR_PATTERN * (w.target - w.stop) or
                                      lo <= w.stop + NEAR_PATTERN * (w.target - w.stop)):
                w.near_sent = True
                side = "upper" if hi >= w.target - NEAR_PATTERN * (w.target - w.stop) else "lower"
                self._event(w, "near", f"MIZAN: {w.symbol} is close to the {side} line of {what} "
                                       f"({_fmt(w.target if side == 'upper' else w.stop)}). A breakout may be near.")
                return "near"
            if kind:
                w.status = kind
                self._event(w, kind, text)
            return kind
        if hi >= w.target and lo <= w.stop:
            kind = "stop"
            text = (f"MIZAN: {w.symbol} touched BOTH target {_fmt(w.target)} and stop {_fmt(w.stop)} since "
                    f"your entry. Check your position now. Last price {_fmt(q['price'])}.")
        elif hi >= w.target:
            kind = "target"
            text = (f"MIZAN: {w.symbol} hit your target {_fmt(w.target)} ({gain(w.target):+.2f}% from entry "
                    f"{_fmt(w.entry)}). Book your profit now.{qty} Last price {_fmt(q['price'])}.")
        elif lo <= w.stop:
            kind = "stop"
            text = (f"MIZAN: {w.symbol} hit your stop {_fmt(w.stop)} ({gain(w.stop):+.2f}%). "
                    f"Exit and protect your capital.{qty} Last price {_fmt(q['price'])}.")
        elif w.square_off_utc and now >= w.square_off_utc:
            kind = "square-off"
            text = (f"MIZAN: square-off time for {w.symbol}. Target {_fmt(w.target)} not reached. "
                    f"Price {_fmt(q['price'])} ({gain(q['price']):+.2f}%). Sell before the close.{qty}")
        elif not w.near_sent and hi >= w.entry + NEAR * (w.target - w.entry):
            w.near_sent = True
            self._event(w, "near", f"MIZAN: {w.symbol} is close to your target {_fmt(w.target)}. "
                                   f"Price {_fmt(q['price'])}. Get ready to book profit.")
            return "near"
        if kind:
            w.status = kind
            self._event(w, kind, text)
        return kind

    def _loop(self):
        while True:
            now = time.time()
            for w in self.list():
                if w.status != "watching":
                    continue
                if w.last_check and now - w.last_check < CHECK_EVERY.get(w.market, 30):
                    continue
                self.check(w, now)
            with self.lock:
                self._save()
            time.sleep(5)


_MANAGER: Manager | None = None
_MLOCK = threading.Lock()


def manager(price_fn) -> Manager:
    """One watcher per server process, shared by every browser session."""
    global _MANAGER
    with _MLOCK:
        if _MANAGER is None:
            _MANAGER = Manager(price_fn)
            if any(w.status == "watching" for w in _MANAGER.watches.values()):
                _MANAGER.start()
        else:
            _MANAGER.price_fn = price_fn
        return _MANAGER


def utc_from_local(hhmm: str, utc_offset_hours: float, day_ref: datetime | None = None) -> float:
    """Today's HH:MM in a local time zone, as epoch seconds (next day if already past)."""
    h, m = (int(x) for x in hhmm.split(":"))
    now = day_ref or datetime.now(timezone.utc)
    local = now.timestamp() + utc_offset_hours * 3600
    d = datetime.fromtimestamp(local, timezone.utc).replace(hour=h, minute=m, second=0, microsecond=0)
    t = d.timestamp() - utc_offset_hours * 3600
    return t if t > now.timestamp() else t + 86400
