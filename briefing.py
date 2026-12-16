"""Morning and evening briefings: scan the whole list and send one short message.

Evening briefing (after the close): how today's plans did (TP hit, stop hit, still open, with money),
the day's movers, then a fresh scan with the plan for the next session.


Sections: the market's mood, stocks rated Ready to buy (with entry, stop and target), quick
trades for the next session, chart patterns close to breaking, dip-buy orders worth placing (with
profit and loss per trade), and stocks to avoid or exit. Every scan is also kept as an order board
(see board.py), one per market and list, shown on the Today screen.

Two ways to run it:
- Inside the app: switch it on in the Today tab. It runs at your chosen time (Pakistan time),
  Monday to Friday for PSX, every day for crypto, while the app's server is running.
- On its own (works even when the app is closed), e.g. from Windows Task Scheduler or cron:
      python briefing.py --send                # PSX, KMI-30
      python briefing.py --market crypto --send
  It sends through the channels in the environment (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID,
  CALLMEBOT_PHONE, CALLMEBOT_APIKEY). Without --send it only prints the message.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import alerts
import analog
import burst
import discipline
import board
import cycles
import daytrade
import data
import deepcheck
import engine
import news
import patterns
import premove
import edge
import fakeout
import manage
import portfolio
import journal as sigjournal
import markets
import scalp
import sentiment
import signals

PKT = timezone(timedelta(hours=5))
STORE = os.environ.get("MIZAN_BRIEFING_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                "briefing.json")


@dataclass
class Settings:
    enabled: bool = False
    time: str = "09:00"                 # Pakistan time
    market: str = "psx"                 # psx / crypto
    universe: str = "KMI30"             # KMI30 / KMIALLSHR (PSX only)
    years: int = 2
    capital: float = 100_000.0          # used for share counts in the message
    risk_pct: float = 1.0
    dip_pct: float = 4.0                # dip-buy order: % below the 20-day high
    tp_pct: float = 3.0                 # ... sold this % higher
    sl_pct: float = 8.0
    dip_near_pct: float = 3.0           # only list dip orders within this % of today's close
    max_items: int = 5                  # per section
    quick_trades: bool = True           # add the quick-trades (next session) section
    penny_section: bool = True          # add a penny-stocks section
    penny_max: float = 10.0             # "penny" = last close under this (PKR; crypto uses 1 USD)
    include_news: bool = True           # market and economy headlines, and news on the Ready stocks
    last_sent: str = ""                 # YYYY-MM-DD (Pakistan date)
    crypto_list: str = "MAJOR"          # MAJOR (20 large coins) / BINANCE_ALL (every Binance spot USDT coin)
    profit_goal: float = 0.0            # quick trades: TP sized for this profit after costs (0 = tested target)
    evening_enabled: bool = False       # evening briefing: how today's plans did + the plan for tomorrow
    evening_time: str = "16:30"         # Pakistan time (PSX closes at 15:30)
    evening_last_sent: str = ""
    validated_only: bool = True         # quick trades: only signals that pass every validation check
    include_momentum: bool = True       # also list momentum (high-risk) signals in their own section
    small_tp_pct: float = 1.5           # small-profit day trades: fixed target % (0 = most reliable, auto)
    account_size: float = 0.0           # whole trading account (0 = 5 × amount per trade), for the circuit breaker
    protect: bool = True                # market health sizing + circuit breaker on small-profit trades
    signals_top: bool = True            # start the message with TODAY'S SIGNALS (entry, TP, SL, when)
    signals_n: int = 5                  # how many signals to list
    max_risk_pct: float = 2.0           # risk budget: lose at most this % of the account if every stop is hit
    max_trades: int = 3                 # ... and take at most this many new trades a day
    timing_section: bool = True         # add the MARKET TIMING clock to the morning message
    scalp_interval: str = "15m"         # crypto scalp scan: 5m / 15m / 1h candles
    scalp_amount: float = 1000.0        # USD per scalp
    scalp_risk_pct: float = 0.5         # lose at most this % of the scalp amount if the SL is hit
    scalp_coins: int = 20               # scan this many coins of the list (most traded first)
    near_miss: bool = True              # also list the BEST AVAILABLE trades (missed a soft check): half size
    watch_n: int = 5                    # CLOSEST TO A SIGNAL: this many watch-list lines (0 = off)
    premove_min_score: float = 60.0     # pre-move alerts: only READY / BREAKING OUT coins at or above this score
    premove_sentiment: bool = True      # pre-move: add Binance announcements + CoinGecko trending


def load() -> tuple[Settings, dict]:
    """(settings, last briefing) from disk."""
    try:
        with open(STORE) as f:
            raw = json.load(f)
        known = {k: v for k, v in raw.get("settings", {}).items() if k in Settings.__dataclass_fields__}
        return Settings(**known), raw.get("last", {})
    except Exception:
        return Settings(), {}


def board_key(market: str, universe: str) -> str:
    return f"{market}:{universe}"


def _raw() -> dict:
    try:
        with open(STORE) as f:
            return json.load(f)
    except Exception:
        return {}


def load_boards() -> dict[str, dict]:
    """Every saved scan, one per market and list ("psx:KMIALLSHR", "crypto:Major coins")."""
    raw = _raw()
    boards = dict(raw.get("boards") or {})
    last = raw.get("last") or {}
    if last.get("rows") and last.get("market"):
        boards.setdefault(board_key(last["market"], last.get("universe", "")), last)
    return boards


def save(s: Settings, last: dict | None = None) -> None:
    raw = _raw()
    boards = dict(raw.get("boards") or {})
    journal = list(raw.get("journal") or [])
    if last is not None and last.get("rows") and last.get("market"):
        boards[board_key(last["market"], last.get("universe", ""))] = last
        journal = journal_add(journal, last, s.capital, s.small_tp_pct)
    raw.update({"settings": asdict(s), "last": raw.get("last", {}) if last is None else last,
                "boards": boards, "journal": journal})
    _write(raw)                                    # keeps other keys (the scalp scan's memory)


def _write(obj: dict) -> None:
    try:
        with open(STORE, "w") as f:
            json.dump(obj, f, default=str)
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Signal journal: every quick-trade signal, then what really happened next session
# ----------------------------------------------------------------------------
JOURNAL_MAX = 3000


def _bar_date(saved: dict, row: dict) -> str:
    """The date of the candle a plan was made from (older scans didn't store it)."""
    if row.get("date"):
        return str(row["date"])[:10]
    when = pd.Timestamp(str(saved.get("when", ""))[:16] or pd.Timestamp.now())
    if saved.get("market") == "crypto":
        return str((when.normalize() - pd.Timedelta(days=1)).date())
    day = when.normalize() if when.hour * 60 + when.minute >= 15 * 60 + 30 else when.normalize() - pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    return str(day.date())


def journal_add(journal: list[dict], saved: dict, amount: float = 100_000.0,
                small_tp_pct: float = 0.0) -> list[dict]:
    """Add the quick-trade signals with an edge from one scan (one entry per market, symbol and day)."""
    rows = pd.DataFrame(saved.get("rows") or [])
    if rows.empty or not board.has_quick(rows):
        return journal
    market = saved.get("market", "psx")
    cost = mkt_cost(market)
    q = board.quick_board(rows, amount, cost, market == "crypto")
    q = board.validate(q[q.edge], market, saved.get("market_up"))
    seen = {(j["market"], j["symbol"] + ("~penny" if j.get("kid") == "penny" else ""), j["date"]) for j in journal}
    rmap = {r["symbol"]: r for r in saved["rows"]}
    for r in q.itertuples():
        key = (market, r.symbol, _bar_date(saved, rmap.get(r.symbol, {})))
        if key in seen:
            continue
        seen.add(key)
        journal.append(dict(market=market, universe=saved.get("universe", ""), symbol=r.symbol, date=key[2],
                            scan=str(saved.get("when", "")), setup=str(r.qt_setup), mode=str(r.qt_mode),
                            entry=float(r.qt_entry), tp=float(r.qt_target), stop=float(r.qt_stop),
                            tp_pct=float(r.qt_tp_pct), p=float(r.qt_p), avg=float(r.qt_avg),
                            valid=bool(r.valid), tier=str(r.tier) or "Edge only", checks=str(r.checks_passed),
                            why=str(r.val_why), result="", ret=None, day="", o=None, h=None, l=None, c=None,
                            v=None))
    if market == "psx":
        sp = board.safe_penny(rows, amount, None, target_pct=small_tp_pct or None, model=saved.get("model"))
        for r in (sp[sp.safe].itertuples() if len(sp) else []):
            key = (market, r.symbol + "~penny", _bar_date(saved, rmap.get(r.symbol, {})))
            if key in seen:
                continue
            seen.add(key)
            journal.append(dict(market=market, universe=saved.get("universe", ""), symbol=r.symbol, date=key[2],
                                scan=str(saved.get("when", "")), setup=str(getattr(r, "qt_setup", "")),
                                mode=str(r.pn_mode), entry=float(r.pn_entry), tp=float(r.pn_tp),
                                stop=float(r.pn_stop), tp_pct=float(r.pn_tp_pct), p=float(r.pn_p),
                                avg=float(r.pn_avg), valid=False, tier="Small profit", checks=str(r.safe_checks),
                                why="", cost=float(r.cost), result="", ret=None, day="", o=None, h=None, l=None,
                                c=None, v=None, kid="penny", burst=str(getattr(r, "mb_rating", "") or ""),
                                grade=str(getattr(r, "grade", "") or ""),
                                an_p=float(r.an_p) if getattr(r, "an_p", np.nan) == getattr(r, "an_p", np.nan) else None))
    return journal[-JOURNAL_MAX:]



def journal() -> list[dict]:
    """The journal, including every saved board (so scans from before the journal existed count too)."""
    raw = _raw()
    j = list(raw.get("journal") or [])
    n0 = len(j)
    s, _ = load()
    for saved in (raw.get("boards") or {}).values():
        j = journal_add(j, saved, s.capital, s.small_tp_pct)
    if len(j) != n0:
        raw["journal"] = j
        _write(raw)
    return j


def journal_check(fetch_next, progress=None) -> list[dict]:
    """Fill in results for signals whose next session is now known.

    fetch_next(market, symbol, after_date) -> (date, open, high, low, close) of the first candle
    after `after_date`, or None if it hasn't happened yet."""
    j = journal()
    todo = [e for e in j if not e.get("result") or e["result"] == "Waiting"]
    for i, e in enumerate(todo, 1):
        try:
            bar = fetch_next(e["market"], e["symbol"], e["date"])
        except Exception:
            bar = None
        if progress:
            progress(i, len(todo), e["symbol"])
        if bar is None:
            e["result"] = "Waiting"
            continue
        day, o, h, l, c = bar[:5]
        v = bar[5] if len(bar) > 5 else None
        res, ret = board.next_bar_outcome(e["entry"], e["tp"], e["stop"], e["mode"], o, h, l, c,
                                          e.get("cost") or mkt_cost(e["market"]),
                                          board.PRICE_LIMIT.get(e["market"], float("inf")))
        e.update(result=res, ret=None if not np.isfinite(ret) else float(ret), day=str(day)[:10],
                 o=float(o), h=float(h), l=float(l), c=float(c), v=None if v is None else float(v))
    raw = _raw()
    raw["journal"] = j
    _write(raw)
    return j


def next_bar(market: str, symbol: str, after: str, fetch=None):
    """(date, open, high, low, close) of the first daily candle after `after`, or None if not there yet."""
    fetch = fetch or (data.crypto_history if market == "crypto" else data.psx_history)
    df = fetch(symbol, 1)
    if df is None or df.empty:
        return None
    dt_ = pd.to_datetime(df.date)
    if getattr(dt_.dt, "tz", None) is not None:
        dt_ = dt_.dt.tz_localize(None)
    nxt = df[dt_.dt.normalize() > pd.Timestamp(after)]
    if nxt.empty:
        return None
    r = nxt.iloc[0]
    vol = float(r.volume) if "volume" in nxt and pd.notna(r.volume) else np.nan
    return r.date, float(r.open), float(r.high), float(r.low), float(r.close), vol


def _tier_of(e: dict) -> str:
    t = e.get("tier") or ("Validated" if e.get("valid") else "Edge only")
    return "Small profit" if t == "Safe penny" else t


def track_record_lines(j: list[dict], amount: float, market: str) -> list[str]:
    out = []
    for name, tier in (("Validated signals", "Validated"), ("Momentum (high risk)", "Momentum (high risk)"),
                       ("Small-profit day trades", "Small profit"),
                       ("All signals with an edge", None)):
        sm = journal_summary(j, amount, market=market, tier=tier)
        if sm["traded"]:
            unit = "USD" if market == "crypto" else "PKR"
            out.append(f"{name}: {sm['traded']} traded, target hit {sm['hit_rate']:.0f}%, profitable "
                       f"{sm['profitable']:.0f}%, average {sm['avg']:+.2f}% after costs "
                       f"({'+' if sm['money'] >= 0 else '-'}{unit} {abs(sm['money']):,.0f} at {unit} {amount:,.0f} each).")
    return (["TRACK RECORD (checked against the real next-session candle)"] + out) if out else []


def set_taken(keys: set) -> None:
    """Mark small-profit journal entries (date, symbol) as trades you actually took."""
    raw = _raw()
    for e in raw.get("journal") or []:
        if _tier_of(e) == "Small profit":
            e["taken"] = (e["date"], e["symbol"]) in keys
    _write(raw)


def breaker_now(s: "Settings", market: str = "psx") -> "discipline.BreakerState":
    """Circuit breaker from the small-profit trades you marked as taken.

    Only trades you really took can trip it. Before, when nothing was marked, EVERY small-profit signal
    counted as if you had traded it, so two signals in a row that would have lost switched off all
    small-profit signals for a day, although no money had been lost."""
    try:
        j = [e for e in _raw().get("journal") or [] if e["market"] == market and _tier_of(e) == "Small profit"]
    except Exception:
        j = []
    taken = [e for e in j if e.get("taken")]
    st = discipline.circuit_breaker(taken, s.account_size or 5 * s.capital, s.capital)
    st.source = "your taken trades" if taken else \
        "no trades marked as taken yet (Track record → Trades I actually took), so nothing is blocked"
    return st


def journal_summary(j: list[dict], amount: float = 100_000.0, valid_only: bool = False,
                    market: str | None = None, tier: str | None = None) -> dict:
    """Accuracy of the signals that have a result. `tier` limits it to 'Validated' or 'Momentum (high risk)'."""
    if valid_only:
        tier = "Validated"
    done = [e for e in j if e.get("result") and e["result"] not in ("Waiting", "No data")
            and ((tier is None and _tier_of(e) != "Small profit") or _tier_of(e) == tier)
            and (market is None or e["market"] == market)]
    traded = [e for e in done if e.get("ret") is not None]
    wins = [e for e in traded if e["result"] == "Target hit"]
    stops = [e for e in traded if e["result"].startswith("Stop")]
    rets = [e["ret"] for e in traded]
    locked = sum(1 for e in done if e["result"].startswith("Opened locked"))
    return dict(signals=len(done), traded=len(traded), target=len(wins), stop=len(stops), locked=locked,
                closed=len(traded) - len(wins) - len(stops), not_triggered=len(done) - len(traded),
                hit_rate=len(wins) / len(traded) * 100 if traded else np.nan,
                profitable=sum(1 for r in rets if r > 0) / len(rets) * 100 if rets else np.nan,
                avg=float(np.mean(rets)) if rets else np.nan,
                money=float(sum(rets) / 100 * amount) if rets else 0.0)


def market_of(key: str) -> engine.Market:
    return engine.CRYPTO if key == "crypto" else engine.PSX


# ----------------------------------------------------------------------------
# One symbol
# ----------------------------------------------------------------------------
def analyse_symbol(mkt: engine.Market, sym: str, bench, s: Settings, fetch=None) -> dict | None:
    fetch = fetch or (data.crypto_history if mkt.key == "crypto" else data.psx_history)
    raw = fetch(sym, s.years)
    if raw is None or raw.empty:
        return None
    d = engine.analyse(raw, mkt, bench)
    if len(d) < 60 or pd.isna(d.score.iloc[-1]):
        return None
    r = d.iloc[-1]
    snap = engine.snapshot(d)
    plan = engine.trade_plan(d, s.capital, s.risk_pct, mkt, 100.0)
    ra = (plan.entry - plan.stop) / r.atr if r.atr and r.atr > 0 else 2.0
    odds = daytrade.target_odds(d, d.score >= engine.BUY, ra, 1.5, plan.time_stop_bars, mkt.cost_per_side)
    pt = deepcheck.plan_trades(d, ra, plan.time_stop_bars, mkt.cost_per_side)
    sim = deepcheck.similar_days(d, mkt.cost_per_side)
    vz = deepcheck.volume_zones(d, plan.stop, bars=mkt.bars_per_year)
    edge = deepcheck.recent_edge(pt, d)
    piv = patterns.pivots(d)
    pats = patterns.detect(d, piv=piv)
    ready = deepcheck.readiness(d, plan, odds, sim, vz, edge, snap, patterns.readiness_check(pats, plan.stop))
    label, tone = engine.label_for(float(r.score))
    dip = cycles.run(d, s.capital, s.dip_pct, s.tp_pct, s.sl_pct, 20, 20, "dip", True, True,
                     mkt.cost_per_side * 100, 1, mkt.fractional)
    try:
        ds = daytrade.add_short_term(d)
        dp_ = daytrade.day_plan(ds, mkt.cost_per_side)
        quick = board.quick_fields(dp_, ds, mkt.key, mkt.cost_per_side)
        quick.update(board.penny_fields(ds, dp_, mkt.key, mkt.cost_per_side))
        quick.update(burst.score(d))
        quick.update(signals.ta_rating(d))
        if mkt.key == "psx":
            try:
                quick["_an"] = analog.samples(ds, sym, board.FIXED_TP, board.PENNY_SL_ATR, board.penny_cost)
            except Exception:
                quick["_an"] = None
    except Exception:
        quick = {}
    dip_wins = sum(1 for c_ in dip.cycles if c_.pnl > 0)
    prev = d.close.iloc[-2] if len(d) > 1 else r.open
    row = dict(symbol=sym, date=str(r.date.date()), close=float(r.close), chg_pct=float((r.close / prev - 1) * 100),
               score=float(r.score), label=label, tone=tone, ready=ready.verdict, ready_tone=ready.tone,
               passed=ready.passed, total=ready.total, grade=plan.grade, zone_lo=float(plan.entry_zone[0]),
               zone_hi=float(plan.entry_zone[1]), stop=float(plan.stop), target1=float(plan.target1),
               buy_above=float(plan.buy_above), units=float(plan.units), target2=float(plan.target2),
               swing_p=float(odds["p_target"]) if odds.get("n") else np.nan, swing_n=int(odds.get("n") or 0),
               pattern="", pat_bias=0, pat_status="", pat_up=np.nan, pat_dn=np.nan, pat_trigger_up=np.nan,
               pat_trigger_dn=np.nan, pat_near="", pat_lean=0, pat_target=np.nan,
               avg_value=float(r.traded_value) if pd.notna(r.get("traded_value", np.nan)) else np.nan,
               dip_buy=np.nan, dip_sell=np.nan, dip_gap=np.nan, dip_ok=bool(dip.filter_ok),
               dip_total=float(dip.total), dip_trades=len(dip.cycles), dip_holding=dip.open is not None,
               dip_win=dip_wins / len(dip.cycles) * 100 if dip.cycles else np.nan,
               dip_last_year=float(dip.last_year_total), dip_sl_pct=float(s.sl_pct), dip_cap=float(s.capital), **quick)
    if pats:
        p = pats[0]
        w = patterns.watch(d, p, float(r.score))
        row.update(pattern=p.name, pat_bias=p.bias, pat_status=p.status, pat_up=w.dist_up_pct, pat_dn=w.dist_dn_pct,
                   pat_trigger_up=p.trigger_up, pat_trigger_dn=p.trigger_down, pat_near=w.near, pat_lean=w.lean,
                   pat_target=p.target)
    if np.isfinite(dip.next_buy):
        row.update(dip_buy=float(dip.next_buy), dip_sell=float(dip.next_buy * (1 + s.tp_pct / 100)),
                   dip_gap=float((dip.next_buy / r.close - 1) * 100))
    return row


@dataclass
class Briefing:
    when: str
    market: str
    universe: str
    rows: list[dict] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    market_up: bool | None = None
    news: dict = field(default_factory=dict)     # part -> {mood, score, headlines: [(sentiment, title, source)]}
    model: dict = field(default_factory=dict)    # analog engine out-of-sample check, per target %

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def run(s: Settings, fetch=None, bench_fn=None, universe: list[str] | None = None, progress=None,
        workers: int = 4) -> Briefing:
    mkt = market_of(s.market)
    if universe is None:
        universe = data.crypto_universe(s.crypto_list) if mkt.key == "crypto" else data.psx_universe(s.universe)
    try:
        bench = (bench_fn or (data.crypto_benchmark if mkt.key == "crypto" else data.psx_benchmark))(s.years)
    except Exception:
        bench = None
    up = None
    if bench is not None and len(bench) >= 50:
        ma = bench.close.rolling(200, min_periods=50).mean().iloc[-1]
        up = bool(bench.close.iloc[-1] > ma) if np.isfinite(ma) else None
    b = Briefing(datetime.now(PKT).strftime("%Y-%m-%d %H:%M"), mkt.key,
                 universe_name(s), market_up=up)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(analyse_symbol, mkt, sym, bench, s, fetch): sym for sym in universe}
        for i, f in enumerate(as_completed(futs), 1):
            sym = futs[f]
            try:
                row = f.result()
                (b.rows.append(row) if row else b.failed.append(sym))
            except Exception:
                b.failed.append(sym)
            if progress:
                progress(i, len(universe), sym)
    b.rows.sort(key=lambda x: -x["score"])
    add_analogs(b)
    if mkt.key == "psx" and s.universe == data.ALL_PSX:
        known = data.shariah_set()
        for r in b.rows:
            r["shariah"] = data.shariah_label(r["symbol"], known)
    if s.include_news:
        try:
            add_news(b, mkt)
        except Exception:
            pass
    return b


def model_line(model: dict | None, pct: float) -> str:
    """One line: did the analog engine beat ordinary days out of sample?"""
    m = (model or {}).get(str(float(pct)))
    if not m:
        return ""
    good = m["lift"] >= analog.MIN_LIFT
    return (f"ANALOG ENGINE CHECK (last {analog.HOLDOUT} sessions, out of sample, {m['n_eval']} stock-days): top picks hit "
            f"+{pct:g}% first {m['top_hit']:.0f}% vs {m['base_hit']:.0f}% on all days (lift {m['lift']:.2f}x, avg "
            f"{m['top_avg']:+.2f}% vs {m['base_avg']:+.2f}%). "
            + ("The engine is adding an edge right now." if good else
               "Edge is weak right now: trade smaller and rely on the safety checks."))


def an_key(pct: float) -> str:
    return f"an{int(round(pct * 10))}"


def add_analogs(b: Briefing) -> None:
    """Pool every scanned stock's past days, score today's fingerprints, and check the engine."""
    parts = [r.pop("_an", None) for r in b.rows]
    if b.market != "psx" or not any(p is not None for p in parts):
        return
    try:
        pool = analog.Pool(parts, board.FIXED_TP)
        idx = [i for i, p in enumerate(parts) if p is not None]
        preds = pool.predict_many(np.vstack([parts[i]["today"] for i in idx])) if idx else []
        for i, pr in zip(idx, preds):
            for x, v in pr.items():
                k = an_key(x)
                b.rows[i].update({f"{k}_p": v["p"], f"{k}_ps": v["ps"], f"{k}_avg": v["avg"], f"{k}_n": v["n"]})
        b.model = {str(x): v for x, v in pool.model_check().items()}
        b.model["_pool"] = len(pool)
    except Exception as e:
        b.model = {"_error": type(e).__name__}


def _headlines(query: str) -> dict:
    items, src = news.search(query)
    empty = pd.DataFrame(columns=["date", "close"])
    tb = news.build(items, empty, max_items=12)
    m = news.mood(tb)
    return dict(mood=m.label, score=round(m.score), events=m.events,
                headlines=[(r.sentiment, r.title, r.source) for r in tb.head(4).itertuples()])


def add_news(b: Briefing, mkt: engine.Market) -> None:
    """Market and economy headlines, plus a news check on each stock rated Ready."""
    qs = news.queries(mkt.key, "BTC" if mkt.key == "crypto" else "PSX", "PSX")
    with ThreadPoolExecutor(2) as ex:
        res = dict(zip(("market", "economy"), ex.map(_headlines, (qs["market"], qs["economy"]))))
    b.news = res
    for row in b.rows:
        if row.get("ready_tone") != "buy":
            continue
        name = row["symbol"] if mkt.key == "crypto" else news.psx_company(row["symbol"])[0]
        try:
            h = _headlines(news.queries(mkt.key, row["symbol"], name)["company"])
            row["news_mood"] = h["mood"]
            bad = [t for sgn, t, _ in h["headlines"] if sgn == "negative"]
            row["news_bad"] = bad[0] if bad else ""
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Sections and the message
# ----------------------------------------------------------------------------
def sections(b: Briefing, s: Settings) -> dict[str, pd.DataFrame]:
    df = b.frame()
    if df.empty:
        return {k: df for k in ("ready", "patterns", "dips", "avoid")}
    ready = df[df.ready_tone == "buy"].sort_values("score", ascending=False)
    pat = df[(df.pattern != "") & (df.pat_status == "forming") & (df.pattern != "Broadening pattern")].copy()
    if len(pat):
        pat["gap"] = pat[["pat_up", "pat_dn"]].abs().min(axis=1)
        pat = pat[pat.gap <= 5].sort_values("gap")           # only the ones close to a break
    dips = df[df.dip_ok & ~df.dip_holding & df.dip_gap.notna() & (df.dip_gap.abs() <= s.dip_near_pct)
              & (df.dip_total > 0)].sort_values("dip_gap", ascending=False)
    avoid = df[(df.tone == "sell") | ((df.pattern != "") & (df.pat_status == "down"))].sort_values("score")
    return dict(ready=ready, patterns=pat, dips=dips, avoid=avoid)


def universe_name(s: Settings) -> str:
    """The list's name as boards are keyed: 'KMI30', 'ALL', 'Major coins', 'All Binance spot'."""
    if s.market == "crypto":
        return data.CRYPTO_LIST_NAMES.get(s.crypto_list, "Major coins")
    return s.universe


def _tag(x) -> str:
    return " [NON-SHARIAH]" if getattr(x, "shariah", "") == "Non-Shariah" else ""


def mkt_cost(market: str) -> float:
    return market_of(market).cost_per_side


def account_of(s: Settings) -> float:
    """The whole trading account (5 x the amount per trade until you set it)."""
    return float(s.account_size or 5 * s.capital)


def signal_cards(rows: pd.DataFrame, s: Settings, market: str, market_up=None, model: dict | None = None) -> pd.DataFrame:
    """Every ready-made signal from one scan (see signals.build), strongest first.

    On PSX the small-profit trades respect the market-health cut and the circuit breaker."""
    small, allow = s.capital, True
    if market == "psx" and s.protect and len(rows):
        try:
            small = s.capital * discipline.breadth(rows, market_up)["exposure"]
            allow = breaker_now(s, market).allowed and small > 0
        except Exception:
            pass
    return signals.build(rows, market, mkt_cost(market), s.capital, market_up, model, s.validated_only,
                         s.include_momentum, s.small_tp_pct, small, allow, s.near_miss)


def compose(b: Briefing, s: Settings, kind: str = "morning") -> str:
    px = engine.px
    sec = sections(b, s)
    k = s.max_items
    day = datetime.strptime(b.when, "%Y-%m-%d %H:%M").strftime("%a %d %b %Y")
    where = f"Crypto, {b.universe.lower()}" if b.market == "crypto" else \
        "PSX " + ("all stocks (Shariah and non-Shariah)" if b.universe == data.ALL_PSX else b.universe)
    head = "MIZAN morning briefing" if kind == "morning" else "MIZAN evening briefing: plan for the next session"
    lines = [f"{head}, {day}", f"{where}: {len(b.rows)} checked."]
    if b.market_up is not None:
        lines.append("Market: uptrend, buying conditions are normal." if b.market_up else
                     "Market: downtrend. Most stocks fall with it; trade smaller or wait.")
    if s.signals_top:
        try:
            cards = signal_cards(b.frame(), s, b.market, b.market_up, b.model)
            lines.append("")
            lines += signals.text(cards, "USD" if b.market == "crypto" else "PKR", px, s.signals_n,
                                  account_of(s), s.max_risk_pct, s.max_trades)
            if s.watch_n > 0 and cards.symbol.nunique() < s.signals_n:      # few or no signals: say what to watch
                wl = signals.watchlist(b.frame(), px, s.watch_n, skip=set(cards.symbol))
                if wl:
                    lines.append("")
                    lines += wl
        except Exception as e:
            lines.append(f"TODAY'S SIGNALS: could not be built ({type(e).__name__}). The sections below still apply.")
    if s.timing_section and kind == "morning":
        lines.append("")
        lines += signals.timing_text(b.market)
    if s.signals_top:
        lines.append("")
        lines.append("DETAILS (every section the signals above were picked from)")
    if b.news:
        mark = {"positive": "+", "negative": "-", "neutral": "o"}
        lines.append("")
        lines.append("NEWS TODAY")
        for part, title in (("market", "Crypto market" if b.market == "crypto" else "PSX market"),
                            ("economy", "Rates and regulation" if b.market == "crypto" else "Economy")):
            nb = b.news.get(part)
            if not nb:
                continue
            ev = f" Events: {', '.join(nb['events'])}." if nb.get("events") else ""
            lines.append(f"{title}: {nb['mood'].lower()}.{ev}")
            for sgn, t, src in nb["headlines"][:3]:
                lines.append(f" [{mark.get(sgn, 'o')}] {t} ({src})")
    r = sec["ready"]
    lines.append("")
    lines.append(f"READY TO BUY ({len(r)})" if len(r) else "READY TO BUY: none today. Holding cash is a position too.")
    for x in r.head(k).itertuples():
        lines.append(f"- {x.symbol}{_tag(x)} {px(x.close)}: buy {px(x.zone_lo)}-{px(x.zone_hi)}, stop {px(x.stop)}, "
                     f"target {px(x.target1)} (grade {x.grade}, {x.passed}/{x.total} checks)")
        nm = getattr(x, "news_mood", None)
        if isinstance(nm, str) and nm:
            bad = getattr(x, "news_bad", "")
            lines.append(f"  news: {nm.lower()}" + (f"; watch: {bad}" if isinstance(bad, str) and bad else ""))
    if s.quick_trades:
        rows_ = b.frame()
        qb = board.view(board.quick_board(rows_, s.capital, mkt_cost(b.market), b.market == "crypto"),
                        board.PLAN_TYPES[1], board.SHOWS[1])
        unit = "USD" if b.market == "crypto" else "PKR"
        goal_txt = ""
        qb = board.validate(qb, b.market, b.market_up)
        n_edge = len(qb)
        mom = qb[qb.tier == "Momentum (high risk)"] if len(qb) and s.validated_only and s.include_momentum \
            else qb.iloc[0:0]
        if s.validated_only and len(qb):
            qb = qb[qb.valid]
        if s.profit_goal > 0 and len(qb):
            qb = board.apply_goal(qb, board.PLAN_TYPES[1], s.profit_goal, mkt_cost(b.market), b.market)
            qb = qb[qb.goal_ok]
            goal_txt = f"; TP set for {unit} {s.profit_goal:,.0f} profit after costs, only where that move is realistic"
        qb = qb.head(board.BEST_N)
        if board.has_quick(rows_):
            lines.append("")
            word = "VALIDATED QUICK TRADES" if s.validated_only else "QUICK TRADES"
            if len(qb):
                lines.append(f"{word}, NEXT SESSION ({len(qb)}; {unit} {s.capital:,.0f} each{goal_txt})")
                lines += board.text(qb, board.PLAN_TYPES[1], unit, px, k)
                if s.validated_only:
                    lines.append(f"  Passed all {len(board.validation_checks(qb.iloc[0], b.market))} checks "
                                 f"({n_edge} had an edge before the checks).")
            else:
                lines.append(f"{word}: none today"
                             + (f" ({n_edge} had an edge but failed a check)" if s.validated_only and n_edge else "")
                             + (f" for a {unit} {s.profit_goal:,.0f} profit" if s.profit_goal > 0 else "")
                             + ". No trade is a good trade on days like this.")
            if len(mom):
                lines.append("")
                lines.append(f"MOMENTUM, HIGH RISK ({len(mom)}): strong movers, target hit less often, half size")
                lines += board.text(mom.head(k), board.PLAN_TYPES[1], unit, px, k)
                lines.append("  Skip any that open at the upper limit (+10%): no room left that day. "
                             "Use limit orders; many are thinly traded.")
    if s.penny_section:
        unit = "USD" if b.market == "crypto" else "PKR"
        cap = board.PENNY_MAX["crypto"] if b.market == "crypto" else s.penny_max
        pl = board.penny_list(b.frame(), cap, s.capital, mkt_cost(b.market), s.dip_near_pct, b.market,
                              b.market == "crypto")
        if len(pl):
            good = pl[pl.quick_edge | pl.dip_edge]
            lines.append("")
            lines.append(f"PENNY STOCKS (under {unit} {cap:g}): {len(pl)} checked, {len(good)} with a plan")
            for x in good.head(k).itertuples():
                what = " + ".join(w for w, on in (("quick trade", x.quick_edge),
                                                 (f"dip buy at {px(x.dip_buy)}", x.dip_edge)) if on)
                thin = " (thinly traded: small size, limit orders)" if x.liquid == "Thin" else ""
                lines.append(f"- {x.symbol}{_tag(x)} {px(x.close)}: {what}{thin}")
    if b.market == "psx":
        hl = discipline.breadth(b.frame(), b.market_up)
        br = breaker_now(s, b.market)
        expo = hl["exposure"] if s.protect else 1.0
        amt = s.capital * expo
        sp = board.safe_penny(b.frame(), amt, None, target_pct=s.small_tp_pct or None, model=b.model) \
            if amt > 0 else pd.DataFrame()
        lines.append("")
        if hl["score"] == hl["score"]:
            lines.append(f"MARKET HEALTH {hl['score']:.0f}/100 ({hl['zone']}): use {expo * 100:.0f}% of your normal "
                         f"amount today (PKR {amt:,.0f} per trade).")
        lines.append(f"CIRCUIT BREAKER: {br.state}" + (f" until {br.until}. " + "; ".join(br.reasons) if br.until else "."))
        mc = model_line(b.model, s.small_tp_pct or 1.5)
        if mc:
            lines.append(mc)
        good = sp[sp.safe] if len(sp) else sp
        if s.protect and (not br.allowed or amt <= 0):
            lines.append("SMALL-PROFIT DAY TRADES: no new trades today. Protecting the money comes first.")
            good = good.iloc[0:0]
            sp = sp.iloc[0:0]
        if len(good):
            tgt_ = f"target +{s.small_tp_pct:g}%" if s.small_tp_pct else "most reliable target"
            lines.append(f"SMALL-PROFIT DAY TRADES, SHARIAH ({len(good)}; {tgt_}, PKR {s.capital:,.0f} max each, "
                         f"loss capped at {board.SAFE_MAX_LOSS_PCT:g}%, out the same day)")
            for x in good.head(k + 3).itertuples():
                pn = (f" [{x.grade}]" if getattr(x, "grade", "") else "") + \
                    (f" analogs {x.an_p:.0f}%" if getattr(x, "an_p", np.nan) == getattr(x, "an_p", np.nan) else "") + \
                    (" (penny)" if x.close <= s.penny_max else "") + \
                    (f" [burst {x.mb_rating}]" if getattr(x, "mb_rating", "Reject") in ("A", "A-", "B") else "")
                lines.append(f"- {x.symbol}{pn}: limit buy {int(x.qty):,} sh up to {x.buy_max:.2f} at the open "
                             f"(plan {x.pn_entry:.2f}), sell {x.pn_tp:.2f} (+PKR {x.profit:,.0f}), stop {x.pn_stop:.2f} "
                             f"(-PKR {abs(x.loss):,.0f}); target first {x.pn_p:.0f}% of {int(x.pn_n)}. "
                             "Sell by 15:20 if neither.")
            lines.append(f"  Costs include PKR {board.MIN_COMM_PER_SHARE:g}/share minimum brokerage; check your broker's.")
        elif len(sp):
            lines.append(f"SMALL-PROFIT DAY TRADES: none passed every check today ({len(sp)} plans checked). "
                         "Keep the money; that is the safe trade.")
    p = sec["patterns"]
    if len(p):
        lines.append("")
        lines.append(f"PATTERNS ABOUT TO BREAK ({len(p)})")
        for x in p.head(k).itertuples():
            way = {1: "usually up", -1: "usually down", 0: "either way"}[int(x.pat_bias)]
            lv = []
            if np.isfinite(x.pat_trigger_up):
                lv.append(f"up above {px(x.pat_trigger_up)} ({x.pat_up:+.1f}%)")
            if np.isfinite(x.pat_trigger_dn):
                lv.append(f"down below {px(x.pat_trigger_dn)} ({x.pat_dn:+.1f}%)")
            lines.append(f"- {x.symbol} {x.pattern.lower()} ({way}): breaks " + " / ".join(lv))
    dp = sec["dips"]
    if len(dp):
        lines.append("")
        lines.append(f"DIP-BUY ORDERS ({len(dp)})")
        unit = "USD" if b.market == "crypto" else "PKR"
        db = board.dip_board(dp, s.capital, mkt_cost(b.market), s.dip_near_pct, b.market == "crypto", s.sl_pct)
        lines += board.text(db, board.PLAN_TYPES[0], unit, px, k)
    a = sec["avoid"]
    if len(a):
        lines.append("")
        lines.append("AVOID / EXIT: " + ", ".join(
            f"{x.symbol}" + (f" ({x.pattern.lower()} broke down)" if x.pat_status == "down" else "")
            for x in a.head(k + 3).itertuples()))
    lines.append("")
    lines.append("Educational analysis, not financial advice. Confirm in the app before trading.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Scheduler (inside the app's server)
# ----------------------------------------------------------------------------
def _due(enabled: bool, at: str, last_sent: str, market: str, now: datetime | None) -> bool:
    if not enabled:
        return False
    now = (now or datetime.now(PKT)).astimezone(PKT)
    if market == "psx" and now.weekday() >= 5:
        return False
    if last_sent == now.strftime("%Y-%m-%d"):
        return False
    h, m = (int(x) for x in at.split(":"))
    start = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return start <= now < start + timedelta(hours=3)        # don't send a stale briefing late in the day


def due(s: Settings, now: datetime | None = None) -> bool:
    """True when today's morning briefing should go out now (Pakistan time)."""
    return _due(s.enabled, s.time, s.last_sent, s.market, now)


def due_evening(s: Settings, now: datetime | None = None) -> bool:
    """True when today's evening briefing should go out now (Pakistan time)."""
    return _due(s.evening_enabled, s.evening_time, s.evening_last_sent, s.market, now)


# ----------------------------------------------------------------------------
# Evening briefing: how today's plans did, then the plan for the next session
# ----------------------------------------------------------------------------
def _money(x: float, unit: str) -> str:
    return f"{'+' if x >= 0 else '-'}{unit} {abs(x):,.0f}" if np.isfinite(x) else ""


def review(saved: dict | None, s: Settings, live_fn=None, max_symbols: int = 40) -> tuple[list[str], dict]:
    """Lines for TODAY'S RESULT from the last saved board, checked against today's live high and low."""
    px = engine.px
    if not saved or not saved.get("rows"):
        return ["TODAY'S RESULT: no earlier scan to check. Tomorrow's evening briefing will review tonight's plans."], {}
    market = saved.get("market", s.market)
    cost = mkt_cost(market)
    unit = "USD" if market == "crypto" else "PKR"
    frac = market == "crypto"
    rows = pd.DataFrame(saved["rows"])
    plans = []
    if board.has_quick(rows):
        q = board.view(board.quick_board(rows, s.capital, cost, frac), board.PLAN_TYPES[1], board.SHOWS[1])
        q = board.validate(q, market, saved.get("market_up"))
        if s.validated_only and len(q):
            q = q[q.valid | ((q.tier == "Momentum (high risk)") & s.include_momentum)]
        if s.profit_goal > 0 and len(q):
            q = board.apply_goal(q, board.PLAN_TYPES[1], s.profit_goal, cost, market)
            q = q[q.goal_ok]
        plans.append(("Quick trades", board.PLAN_TYPES[1], q.head(max_symbols)))
    dp = board.view(board.dip_board(rows, s.capital, cost, s.dip_near_pct, frac, s.sl_pct),
                    board.PLAN_TYPES[0], board.SHOWS[0])
    plans.append(("Dip orders", board.PLAN_TYPES[0], dp.head(max_symbols)))
    syms = list(dict.fromkeys([x for _, _, p in plans for x in p.symbol.tolist()]
                              + rows.symbol.head(max_symbols).tolist()))
    live_fn = live_fn or data.live_price
    since = board.session_start(market)

    def one(sym):
        try:
            return sym, live_fn(market, sym, since)
        except Exception as e:
            return sym, dict(error=type(e).__name__)
    with ThreadPoolExecutor(6) as ex:
        live = dict(ex.map(one, syms))

    when = saved.get("when", "?")
    lines = [f"TODAY'S RESULT (plans from the {when} PKT scan, {unit} {s.capital:,.0f} per trade)"]
    total, res = 0.0, {}
    for name, pt, p in plans:
        if p.empty:
            lines.append(f"{name}: none were planned.")
            continue
        r = board.day_review(p, pt, live, cost, market)
        res[name] = r
        won = sum(m for _, m in r["tp"] if np.isfinite(m))
        lost = sum(m for _, m in r["stop"] if np.isfinite(m))
        total += won + lost
        lines.append(f"{name}: {len(p)} planned. TP hit {len(r['tp'])} ({_money(won, unit)}), "
                     f"stop hit {len(r['stop'])} ({_money(lost, unit)}), still open {len(r['open'])}, "
                     f"not filled {len(r['waiting'])}"
                     + (f", locked at the upper limit (no fill) {len(r['locked'])}" if r["locked"] else "") + ".")
        if r["tp"]:
            lines.append("  TP hit: " + ", ".join(f"{a} {_money(m, unit)}" for a, m in r["tp"][:8]))
        if r["stop"]:
            lines.append("  Stop hit: " + ", ".join(f"{a} {_money(m, unit)}" for a, m in r["stop"][:8]))
        if r["open"]:
            lines.append("  Still open: " + ", ".join(f"{a} {m:+.1f}%" for a, m in r["open"][:8]))
    if res:
        lines.append(f"If every plan above was placed: {_money(total, unit)} on the closed ones "
                     "(open trades not counted).")
    # movers and breadth among the checked symbols, against the scan's close
    close = dict(zip(rows.symbol, pd.to_numeric(rows.close, errors="coerce")))
    ch = sorted(((v["price"] / close[k] - 1) * 100, k) for k, v in live.items()
                if "error" not in v and close.get(k) and np.isfinite(v.get("price", np.nan)))
    if ch:
        up = sum(1 for c, _ in ch if c > 0)
        dn = sum(1 for c, _ in ch if c < 0)
        lines.append(f"Today: {up} up, {dn} down of {len(ch)} checked.")
        lines.append("  Biggest gains: " + ", ".join(f"{k} {c:+.1f}%" for c, k in ch[::-1][:3]))
        lines.append("  Biggest falls: " + ", ".join(f"{k} {c:+.1f}%" for c, k in ch[:3]))
    return lines, res


def run_evening(s: Settings, channels: alerts.Channels, fetch=None, bench_fn=None, universe=None, progress=None,
                live_fn=None, scheduled: bool = False) -> tuple[Briefing, str, list[str]]:
    """Review today's plans, run a fresh scan for the next session, send both in one message."""
    saved = load_boards().get(board_key(s.market, universe_name(s)))
    rev, res = review(saved, s, live_fn)
    try:
        j = journal_check(lambda mk, sym, after: next_bar(mk, sym, after, fetch))
        rev += [""] + track_record_lines(j, s.capital, s.market)
    except Exception:
        pass
    b = run(s, fetch, bench_fn, universe, progress)
    body = compose(b, s, "evening")
    first, rest = body.split("\n", 1) if "\n" in body else (body, "")
    text = "\n".join([first, ""] + rev + ["", "PLAN FOR THE NEXT SESSION"] + [rest])
    q = res.get("Quick trades", {})
    n_tp, n_st = len(q.get("tp", [])), len(q.get("stop", []))
    n_ready = len(sections(b, s)["ready"])
    title = f"Mizan evening: {n_tp} TP / {n_st} stop today, {n_ready} ready for tomorrow ({datetime.now(PKT):%a %d %b})"
    msg = text.split("\n", 1)[1] if "\n" in text else text
    sent = alerts.send(channels, msg, call=False, title=title, priority=3, tags=["crescent_moon"]) \
        if channels.active() else ["No message channel set up"]
    cur, _ = load()
    if scheduled:
        cur.evening_last_sent = datetime.now(PKT).strftime("%Y-%m-%d")
    save(cur, dict(when=b.when, market=b.market, universe=b.universe, rows=b.rows, failed=b.failed,
                   market_up=b.market_up, news=b.news, model=b.model, text=text, sent=sent, kind="evening"))
    return b, text, sent


def run_and_send(s: Settings, channels: alerts.Channels, fetch=None, bench_fn=None, universe=None,
                 progress=None) -> tuple[Briefing, str, list[str]]:
    b = run(s, fetch, bench_fn, universe, progress)
    text = compose(b, s)
    n_ready = len(sections(b, s)["ready"])
    try:
        cards = signal_cards(b.frame(), s, b.market, b.market_up, b.model)
        n_full = int(cards[cards.tier == signals.TIER_FULL].symbol.nunique())
        n_near = int(cards.symbol.nunique()) - n_full
    except Exception:
        n_full, n_near = n_ready, 0
    title = (f"Mizan: {n_full} signal{'s' if n_full != 1 else ''} today" + (f" + {n_near} best available" if n_near else "")
             if n_full else f"Mizan: {n_near} best available today (half size)" if n_near
             else "Mizan: no trades today, watch list inside") + f" ({datetime.now(PKT):%a %d %b})"
    body = text.split("\n", 1)[1] if "\n" in text else text
    sent = alerts.send(channels, body, call=False, title=title, priority=3, tags=["chart_with_upwards_trend"]) \
        if channels.active() else ["No message channel set up"]
    s.last_sent = datetime.now(PKT).strftime("%Y-%m-%d")
    save(s, dict(when=b.when, market=b.market, universe=b.universe, rows=b.rows, failed=b.failed,
                 market_up=b.market_up, news=b.news, model=b.model, text=text, sent=sent))
    return b, text, sent


# ----------------------------------------------------------------------------
# Scalp scan (crypto, intraday candles)
# ----------------------------------------------------------------------------
def run_scalp(s: Settings, channels: alerts.Channels, fetch=None, universe: list[str] | None = None,
              progress=None, only_new: bool = False, cost: float | None = None) -> tuple[pd.DataFrame, str, list[str]]:
    """Scan the coin list for scalp signals on intraday candles and send the ones found.

    only_new=True sends only signals that weren't in the previous scan (for repeated runs)."""
    fetch = fetch or data.crypto_intraday
    if universe is None:
        universe = data.crypto_universe(s.crypto_list)[:max(1, int(s.scalp_coins))]
    df = scalp.scan(fetch, list(universe), s.scalp_interval, s.scalp_amount, s.scalp_risk_pct,
                    scalp.COST if cost is None else cost, progress)
    text = "\n".join(scalp.text(df, s.scalp_interval, "USD", s.max_items))
    live = df[df.status == "signal"] if len(df) else df
    raw = _raw()
    seen = set(raw.get("scalp_seen") or [])
    keys = [f"{r.symbol}|{r.setup}|{r.valid_until}" for r in live.itertuples()]
    fresh = [k for k in keys if k not in seen]
    sent: list[str] = []
    if channels.active() and len(live) and (fresh or not only_new):
        sent = alerts.send(channels, text.split("\n", 1)[1] if "\n" in text else text, call=False,
                           title=f"Mizan scalp: {len(live)} signal{'s' if len(live) != 1 else ''} "
                                 f"({s.scalp_interval}, {datetime.now(PKT):%H:%M} PKT)", priority=4, tags=["zap"])
    elif not channels.active():
        sent = ["No message channel set up"]
    else:
        sent = ["Nothing new to send"]
    raw = _raw()
    raw["scalp_seen"] = (list(seen) + fresh)[-200:]
    raw["scalp_last"] = dict(when=datetime.now(PKT).strftime("%Y-%m-%d %H:%M"), interval=s.scalp_interval,
                             rows=json.loads(df.to_json(orient="records")) if len(df) else [], text=text)
    if "settings" not in raw:
        raw["settings"] = asdict(s)
    _write(raw)
    return df, text, sent


# ----------------------------------------------------------------------------
# Pre-move watchlist (crypto, 1h candles + sentiment) - v4.2
# ----------------------------------------------------------------------------
def run_premove(s: Settings, channels: alerts.Channels, tickers_fn=None, allowed_fn=None, bars_fn=None,
                sentiment_fn=None, progress=None, only_new: bool = True) -> tuple[pd.DataFrame, str, list[str]]:
    """Scan every Binance spot USDT coin for the pre-move conditions and send coins that are READY or
    BREAKING OUT. only_new=True sends each coin/status/level once (memory kept in the briefing file)."""
    tickers_fn = tickers_fn or data.crypto_tickers_mini
    allowed_fn = allowed_fn or data.binance_spot_usdt
    bars_fn = bars_fn or (lambda sym: data.crypto_intraday(sym, premove.INTERVAL, premove.BARS))
    sent_map, sent_err = {}, []
    if s.premove_sentiment:
        f = (sentiment_fn or sentiment.feed)()
        sent_map, sent_err = sentiment.combine(f.items), f.errors
    try:
        allowed = allowed_fn()
    except Exception:
        allowed = None
    cand = premove.candidates_from_tickers(tickers_fn(), allowed)
    df = premove.scan(bars_fn, cand.index.tolist(), cand.chg24.to_dict(), sent_map, progress)
    hot = df[df.status.isin(["READY", "BREAKING OUT"]) & (df.score >= s.premove_min_score)] if len(df) else df
    raw = _raw()
    seen = set(raw.get("premove_seen") or [])
    keys = [premove.alert_key(r) for r in hot.to_dict("records")] if len(hot) else []
    fresh_mask = [k not in seen for k in keys]
    new = hot[fresh_mask] if only_new and len(hot) else hot
    lines = premove.alert_text(new, s.max_items + 3)
    n_load = int((df.status == "LOADING").sum()) if len(df) else 0
    head = (f"PRE-MOVE WATCH ({datetime.now(PKT):%H:%M} PKT) · {len(cand)} coins checked · "
            f"{len(hot)} ready/breaking out · {n_load} loading")
    text = "\n".join([head] + (lines or ["Nothing new is ready."]) + [f"({e})" for e in sent_err])
    sent: list[str] = []
    if channels.active() and len(new):
        sent = alerts.send(channels, "\n".join(lines), call=False,
                           title=f"Mizan pre-move: {len(new)} coin{'s' if len(new) != 1 else ''} "
                                 f"({datetime.now(PKT):%H:%M} PKT)", priority=4, tags=["rocket"])
    elif not channels.active():
        sent = ["No message channel set up"]
    else:
        sent = ["Nothing new to send"]
    raw = _raw()
    raw["premove_seen"] = (list(seen) + [k for k, f in zip(keys, fresh_mask) if f])[-400:]
    raw["premove_last"] = dict(when=datetime.now(PKT).strftime("%Y-%m-%d %H:%M"), text=text,
                               rows=json.loads(premove.shown(df).to_json(orient="records")) if len(df) else [])
    if "settings" not in raw:
        raw["settings"] = asdict(s)
    _write(raw)
    return df, text, sent


# ----------------------------------------------------------------------------
# Pro signals (v4.3): 7-gate signals for crypto / US stocks / gold / PSX, with the signal journal
# ----------------------------------------------------------------------------
PRO_LISTS = ("BINANCE_ALL", "BSTOCKS", "GOLD", "MOVERS", "EVERYTHING", "MAJOR", "PSX")


def pro_lines(table: pd.DataFrame, k: int = 8) -> list[str]:
    out = []
    for r in table.head(k).to_dict("records"):
        win = f" · tested {r['win']:.0f}% ({r['win_lo']:.0f}-{r['win_hi']:.0f}%)" if np.isfinite(r.get("win_lo", np.nan)) \
            else ""
        out.append(f"{r['verdict']} {r['symbol']} ({r['cls']}) {r['grade']} {r['conviction']:.0f} · {r['setup']} · "
                   f"buy above {r['entry']:.6g}, stop {r['stop']:.6g}, T1 {r['t1']:.6g}, T2 {r['t2']:.6g} · "
                   f"R:R {r['rr1']:.2f}{win}")
    return out


def run_pro(s: Settings, channels: alerts.Channels, which: str = "BINANCE_ALL", cap: int = 200,
            include_watch: bool = False, progress=None, only_new: bool = True) -> tuple[pd.DataFrame, str, list[str]]:
    """Scan one list with the Pro signal gates, record PRO BUY / WATCH in the journal, grade older signals and
    send the new PRO BUYs (each symbol/setup/candle once)."""
    years = 2
    if which == "PSX":
        market, cost = "psx", 0.002
        syms = data.psx_universe(s.universe or "KMI30")
        items = [(x, "PSX") for x in syms[:cap]]
        fetch = lambda x: data.psx_history(x, years)
        bench_fn = lambda cls: (data.psx_benchmark(years), "KMI-30 basket")
    else:
        market, cost = "crypto", 0.0015
        stocks = data.stock_set()
        items = [(x, markets.classify(x, stock_set=stocks)) for x in data.crypto_universe(which)[:cap]]
        fetch = lambda x: data.crypto_history(x, years)

        def bench_fn(cls):
            for b in markets.BENCH.get(cls, ["BTC"]):
                try:
                    return data.crypto_history(b, years), b
                except Exception:
                    continue
            return None, ""
    d = edge.Desk(f"cli:{which}", daily_fn=fetch, bench_fn=bench_fn, market=market, cost=cost,
                  bars4h_fn=(lambda x: data.crypto_intraday(x, "4h", 300)) if market == "crypto" else None)
    d.items = items
    d.run_once()
    table = d.table
    if not table.empty:
        sigjournal.record(table, market)
    try:
        sigjournal.resolve(lambda mk, x: data.psx_history(x, 1) if mk == "psx" else data.crypto_history(x, 1))
    except Exception:
        pass
    want = ["PRO BUY", "WATCH"] if include_watch else ["PRO BUY"]
    hot = table[table.verdict.isin(want)] if len(table) else table
    raw = _raw()
    seen = set(raw.get("pro_seen") or [])
    keys = [f"{market}:{r['symbol']}:{r['key']}:{r['date']}" for r in hot.to_dict("records")] if len(hot) else []
    fresh = [k not in seen for k in keys]
    new = hot[fresh] if only_new and len(hot) else hot
    regimes = " · ".join(f"{c} {r['label']}" for c, r in d.regimes.items())
    head = (f"PRO SIGNALS {which} ({datetime.now(PKT):%H:%M} PKT) · {len(table)} scanned · "
            f"{int((table.verdict == 'PRO BUY').sum()) if len(table) else 0} PRO BUY · {regimes}")
    lines = pro_lines(new)
    sm = sigjournal.summary(sigjournal.frame())
    track = (f"Track record: {sm['closed']} closed, {sm['hit']:.0f}% hit T1, {sm['avg_r']:+.2f}R average"
             if sm["closed"] else "Track record: nothing closed yet")
    text = "\n".join([head] + (lines or ["No new PRO BUY. Waiting is a position."]) + [track])
    if channels.active() and len(new):
        sent = alerts.send(channels, "\n".join(lines + [track]), call=False,
                           title=f"Mizan PRO: {len(new)} signal{'s' if len(new) != 1 else ''} ({which})",
                           priority=4, tags=["dart"])
    else:
        sent = ["No message channel set up"] if not channels.active() else ["Nothing new to send"]
    if channels.active() and len(new):               # only remember signals that actually went out
        raw = _raw()
        raw["pro_seen"] = (list(seen) + [k for k, f in zip(keys, fresh) if f])[-600:]
        _write(raw)
    return table, text, sent


def run_manage(channels: alerts.Channels, markets_=("crypto", "psx")) -> tuple[list[dict], str, list[str]]:
    """Check every open trade (Portfolio tab + filled Pro signals) with the managed-exit rules and send
    ACT NOW / RAISE STOP advice. The same advice (trade + state + new stop) is sent once."""
    book, jdf = portfolio.load(), sigjournal.frame()
    rows = []
    for mk in markets_:
        cost = 0.0015 if mk == "crypto" else 0.002
        for p in manage.open_positions(book, jdf, mk, edge.EXIT_OF[edge.SYSTEM.get(mk, "gates")]):
            try:
                bars = data.open_trade_bars(mk, p["symbol"], p["opened"] or pd.Timestamp.now("UTC"))
                daily = data.crypto_history(p["symbol"], 1) if mk == "crypto" else data.psx_history(p["symbol"], 1)
                a = manage.advise(p["entry"], p["stop"], p["t1"], bars, manage.daily_atr(daily), p["half"], cost,
                                  pump_window=24 if mk == "crypto" else 1, mode=p.get("exit", "protect"))
                w = fakeout.trade_warning(daily, p.get("opened"), p["entry"])
                if w:
                    a["actions"] = [w] + a["actions"]
                    if a["urgency"] == "hold":
                        a.update(urgency="update", state="WARNING")
            except Exception as e:
                a = dict(state="NO DATA", urgency="hold", new_stop=p["stop"], actions=[type(e).__name__],
                         gain_pct=np.nan, best_pct=np.nan, price=np.nan)
            rows.append(dict(p, market=mk, **{k: a[k] for k in ("state", "urgency", "new_stop", "actions",
                                                                 "gain_pct", "best_pct", "price")}))
    raw = _raw()
    seen = set(raw.get("manage_seen") or [])
    hot, keys = [], []
    for r in rows:
        if r["urgency"] in ("act", "update"):
            k = f"{r['id']}:{r['state']}:{r['new_stop']:.6g}"
            if k not in seen:
                hot.append(r)
                keys.append(k)
    lines = [f"{r['state']} {r['symbol']} ({r['source']}): now {r['gain_pct']:+.1f}%, best {r['best_pct']:+.1f}% · "
             f"stop → {r['new_stop']:.6g} · " + " ".join(r["actions"]) for r in hot]
    text = "\n".join([f"OPEN TRADES ({datetime.now(PKT):%H:%M} PKT): {len(rows)} checked, {len(hot)} need you"]
                      + (lines or ["Nothing to change."]))
    if channels.active() and hot:
        sent = alerts.send(channels, "\n".join(lines), call=any(r["urgency"] == "act" for r in hot),
                           title=f"Mizan: {len(hot)} open trade{'s' if len(hot) != 1 else ''} need you",
                           priority=5 if any(r["urgency"] == "act" for r in hot) else 4, tags=["rotating_light"])
    else:
        sent = ["No message channel set up"] if not channels.active() else ["Nothing new to send"]
    if channels.active() and hot:                     # only remember advice that actually went out
        raw = _raw()
        raw["manage_seen"] = (list(seen) + keys)[-600:]
        _write(raw)
    return rows, text, sent


class Scheduler:
    def __init__(self, channels_fn):
        self.channels_fn = channels_fn
        self.status = "Not started"
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mizan-briefing")
        self._thread.start()

    def _loop(self):
        while True:
            try:
                s, _ = load()
                if due(s):
                    self.status = "Running the morning briefing…"
                    _, _, sent = run_and_send(s, self.channels_fn())
                    self.status = f"Morning briefing sent at {datetime.now(PKT):%H:%M} PKT: " + "; ".join(sent)
                elif due_evening(s):
                    self.status = "Running the evening briefing…"
                    _, _, sent = run_evening(s, self.channels_fn(), scheduled=True)
                    self.status = f"Evening briefing sent at {datetime.now(PKT):%H:%M} PKT: " + "; ".join(sent)
                elif not self.status.startswith(("Morning briefing sent", "Evening briefing sent")) \
                        or not (s.enabled or s.evening_enabled):
                    parts = ([f"morning at {s.time}"] if s.enabled else []) + \
                            ([f"evening at {s.evening_time}"] if s.evening_enabled else [])
                    self.status = f"Waiting for the {' and '.join(parts)} PKT" if parts else "Off"
            except Exception as e:
                self.status = f"Error: {type(e).__name__}: {str(e)[:120]}"
            time.sleep(30)


_SCHED: Scheduler | None = None
_SLOCK = threading.Lock()


def scheduler(channels_fn) -> Scheduler:
    """One scheduler per server process."""
    global _SCHED
    with _SLOCK:
        if _SCHED is None:
            _SCHED = Scheduler(channels_fn)
            _SCHED.start()
        else:
            _SCHED.channels_fn = channels_fn
        return _SCHED


def main():
    ap = argparse.ArgumentParser(description="Mizan morning / evening briefing")
    ap.add_argument("--market", choices=["psx", "crypto"], default=None)
    ap.add_argument("--universe", default=None, help="KMI30, KMIALLSHR or ALL (PSX)")
    ap.add_argument("--crypto-list", choices=["MAJOR", "BINANCE_ALL", "BSTOCKS", "GOLD", "MOVERS", "EVERYTHING"],
                    default=None,
                    help="MAJOR (20 large coins) or BINANCE_ALL (every Binance spot USDT coin, filtered)")
    ap.add_argument("--profit-goal", type=float, default=None,
                    help="quick trades: TP sized for this profit after costs, e.g. 500 (0 = tested target)")
    ap.add_argument("--capital", type=float, default=None, help="amount per trade, e.g. 50000")
    ap.add_argument("--evening", action="store_true", help="evening briefing: today's result + plan for tomorrow")
    ap.add_argument("--scalp", action="store_true",
                    help="crypto scalp scan on intraday candles (entry, TP, SL); schedule it every 15 minutes")
    ap.add_argument("--interval", choices=list(scalp.INTERVALS), default=None, help="scalp candles: 5m, 15m or 1h")
    ap.add_argument("--only-new", action="store_true", help="scalp: send only signals not sent before")
    ap.add_argument("--scalp-amount", type=float, default=None, help="scalp: USD per trade, e.g. 500")
    ap.add_argument("--premove", action="store_true",
                    help="crypto pre-move watchlist: coins loading up BEFORE a move (1h candles + Binance news)")
    ap.add_argument("--premove-min-score", type=float, default=None, help="pre-move: alert at or above this score")
    ap.add_argument("--all", action="store_true", help="pre-move / pro: send every signal, not only new ones")
    ap.add_argument("--pro", choices=PRO_LISTS, default=None,
                    help="v4.3 Pro signals (7 gates) on a list: BINANCE_ALL, BSTOCKS (US stocks), GOLD, MOVERS, "
                         "EVERYTHING, MAJOR or PSX (uses --universe)")
    ap.add_argument("--watch", action="store_true", help="pro: also send WATCH signals")
    ap.add_argument("--manage", action="store_true",
                    help="v4.4: check open trades (Portfolio + filled Pro signals): break-even, profit lock, "
                         "trailing stop, pump rule; sends ACT NOW / RAISE STOP")
    ap.add_argument("--max", type=int, default=200, help="pro: most symbols to scan")
    ap.add_argument("--send", action="store_true", help="send through Telegram / WhatsApp from the environment")
    a = ap.parse_args()
    s, _ = load()
    if a.market:
        s.market = a.market
    if a.universe:
        s.universe = a.universe
    if a.crypto_list:
        s.crypto_list = a.crypto_list
    if a.profit_goal is not None:
        s.profit_goal = a.profit_goal
    if a.capital:
        s.capital = a.capital
    ch = alerts.channels_from_env() if a.send else alerts.Channels()
    prog = lambda i, n, sym: print(f"  {i}/{n} {sym}", end="\r")
    if a.interval:
        s.scalp_interval = a.interval
    if a.scalp_amount:
        s.scalp_amount = a.scalp_amount
    if a.premove_min_score is not None:
        s.premove_min_score = a.premove_min_score
    if a.manage:
        _, text, sent = run_manage(ch)
    elif a.pro:
        _, text, sent = run_pro(s, ch, a.pro, a.max, a.watch, only_new=not a.all)
    elif a.premove:
        _, text, sent = run_premove(s, ch, progress=prog, only_new=not a.all)
    elif a.scalp:
        _, text, sent = run_scalp(s, ch, progress=prog, only_new=a.only_new)
    elif a.evening:
        _, text, sent = run_evening(s, ch, progress=prog)
    else:
        _, text, sent = run_and_send(s, ch, progress=prog)
    print("\n" + text)
    if a.send:
        print("\n" + "\n".join(sent))


if __name__ == "__main__":
    main()
