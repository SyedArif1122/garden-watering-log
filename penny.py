"""
penny.py: v4.14 Low-price desk. Tickets for PSX penny shares and cheap Binance coins, with the checks a
low price needs.

A low price does not make a share move more for you: Rs 10,000 in a Rs 2 share that rises 5% earns Rs 500, the
same as Rs 10,000 in a Rs 200 share that rises 5%. What a low price DOES change is the risk:

  * One price step is a big part of the price. PSX moves in Rs 0.01 steps: on a Rs 1.50 share one step is 0.67%,
    so buying at the offer and selling at the bid already costs about 1.7% with fees. On a Rs 150 share: 0.4%.
  * The PSX daily limit is max(10%, Rs 1). Under Rs 10 that is more than 10%: a Rs 9 share can move 11% a day,
    a Rs 2 share 50%. On a lower-lock day nobody buys, so a stop order cannot fill.
  * Few shares trade on a normal day, so one big buyer can push the price through a level, lock it, and sell
    into the people who buy the "breakout" next morning. That is the ANL case (see psxguard.py).

So this desk takes the SAME tested ticket (tickets.py, built on the Strategy Lab) and lets it through only when:

  1. the price is inside your band (PSX default Rs 1 to 20, crypto up to $1; set your own, e.g. Rs 1 to 2);
  2. a NORMAL day trades enough (20-day median, today excluded): PSX Rs 1 million, crypto $2 million;
  3. there is no trap today: PSX = lock close, spike hangover, spike-and-fade history, failed breakout
     (psxguard.py); crypto = pump hangover / inflated ATR / pump-prone coin (guards.py) or a failed breakout;
  4. the share's normal daily move is at least 3x the round-trip cost (fees + one price step each way);
  5. the first target pays at least 3x that cost, and the stop is at least 3 price steps away;
  6. the order is at most 2% of a normal day's traded value (so you can get out).

Anything else is WAIT (nothing fires) or AVOID (a trap or too thin), with the reasons. Prices on PSX are rounded
to Rs 0.01 and shares to whole numbers.

Honest limits: no rule finds "the best signals". About 4 in 10 tickets lost in the ticket back-test, and penny
shares add risks no chart shows (defaulter segment, suspension, operators). The desk removes the known traps;
it does not make the rest safe. `python penny.py --study` shows what the trap filter did on the bundled coins.

CLI:
  python penny.py --market psx --min 1 --max 2            # scan PSX shares priced Rs 1 to 2
  python penny.py --market psx ANL WTL KEL                # these symbols
  python penny.py --market crypto --max 0.05              # Binance coins under $0.05
  python penny.py --csv tests/data/ANL_1d.csv --market psx --symbol ANL
  python penny.py --study
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import markets
import psxguard
import strategylab as L
import tickets
from engine import px

BAND = {"psx": (1.0, 20.0), "crypto": (0.0, 1.0)}           # default price band (low, high)
MIN_TYPICAL = {"psx": 1_000_000.0, "crypto": 2_000_000.0}   # traded on a NORMAL day (PKR / USD)
MAX_DAY_SHARE = 0.02          # your order: at most this share of a normal day's traded value
MOVE_COST_X = 3.0             # normal daily move must be at least this many times the round-trip cost
T1_COST_X = 3.0               # the first target must pay at least this many times the round-trip cost
MIN_STOP_TICKS = 3            # a stop closer than this many price steps is noise
MAX_SCAN = 60                 # symbols per scan (PSX history is one download per symbol)
ORDER = {"BUY": 0, "BUY SMALL": 1, "WAIT": 2, "AVOID": 3, "OUT OF BAND": 4, "NO DATA": 5}
CUR = {"psx": "Rs", "crypto": "$"}
ACCOUNT = {"psx": 100_000.0, "crypto": 1_000.0}             # default account size on the command line


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------------
# Costs
# ------------------------------------------------------------------------------------------------------
def tick_of(market: str, price: float, tick: float | None = None) -> float:
    """The price step: Rs 0.01 on PSX; on Binance the pair's own tick (NaN when unknown)."""
    if tick is not None and np.isfinite(_f(tick)) and _f(tick) > 0:
        return float(tick)
    return psxguard.TICK if market == "psx" else np.nan


def cost_pct(price: float, market: str, tick: float | None = None) -> float:
    """Round trip in % of the price: fees both ways + one price step on the way in and one on the way out."""
    if not price or price <= 0:
        return np.nan
    tk = tick_of(market, price, tick)
    step = tk / price * 100 if np.isfinite(tk) else 0.02
    return 2 * L.FEE[market] * 100 + 2 * max(step, 0.01)


def day_move_pct(x: pd.DataFrame, n: int = 20) -> float:
    """The normal daily range in % of the price (median of the last n candles)."""
    prev = x.close.shift(1)
    tr = pd.concat([x.high - x.low, (x.high - prev).abs(), (x.low - prev).abs()], axis=1).max(axis=1)
    return _f((tr / x.close * 100).tail(n).median())


# ------------------------------------------------------------------------------------------------------
# One symbol
# ------------------------------------------------------------------------------------------------------
def _r2(v: float, market: str, down: bool = False) -> float:
    """PSX prices to Rs 0.01 (down for stops and buy limits); crypto untouched."""
    if market != "psx" or not np.isfinite(_f(v)):
        return v
    return math.floor(v * 100 + 1e-9) / 100 if down else round(v + 1e-9, 2)


def evaluate(df: pd.DataFrame, symbol: str = "", market: str = "psx", account: float = 100_000.0,
             max_risk: float = 1.0, bench: pd.DataFrame | None = None, tick: float | None = None,
             lo: float | None = None, hi: float | None = None, min_typical: float | None = None) -> dict:
    """The low-price verdict for one symbol on its last completed daily candle."""
    lo = BAND[market][0] if lo is None else float(lo)
    hi = BAND[market][1] if hi is None else float(hi)
    mt = MIN_TYPICAL[market] if min_typical is None else float(min_typical)
    cur = CUR[market]
    v = dict(symbol=symbol, market=market, action="NO DATA", price=np.nan, checks=[], reasons=[], warnings=[],
             orders=[], units=0.0, money=0.0, risk_money=0.0, score=0.0, strategy="", ticket=None,
             cost_pct=np.nan, tick_pct=np.nan, day_move_pct=np.nan, typical_value=np.nan, max_order=np.nan,
             stop=np.nan, t1=np.nan, t2=np.nan, entry_max=np.nan, signal_date="")
    try:
        ctx = tickets.context(df, symbol, market, bench, min_value=mt, trap_filter=True)
    except Exception as e:
        v["reasons"] = [f"no usable price history ({type(e).__name__})"]
        return v
    x = ctx.x
    if len(x) < L.WARMUP + 20:
        v["reasons"] = [f"needs {L.WARMUP + 20} daily candles, has {len(x)}"]
        return v
    price = float(x.close.iat[-1])
    tk = tick_of(market, price, tick)
    tr = ctx.traps.iloc[-1]
    cost = cost_pct(price, market, tick)
    move = day_move_pct(x)
    typ = _f(tr.typical_value)
    v.update(price=price, signal_date=str(x.date.iat[-1].date()), cost_pct=cost, day_move_pct=move,
             tick_pct=tk / price * 100 if np.isfinite(tk) else np.nan, typical_value=typ,
             max_order=psxguard.max_order_value(typ, MAX_DAY_SHARE))
    in_band = lo <= price <= hi
    liquid = not bool(tr.thin)
    locked = bool(tr.hard) and liquid                       # PSX: closed at the upper lock
    trap = bool(tr.trap) or locked
    trap_words = "; ".join(w for w in tr.why if "normal day" not in w)
    moves = np.isfinite(move) and np.isfinite(cost) and move >= MOVE_COST_X * cost
    v["checks"] = [
        ("Price in your band", in_band, f"{cur} {px(price)} (band {cur} {px(lo)} to {px(hi)})"),
        ("Trades enough on a normal day", liquid,
         f"{cur} {typ / 1e6:.2f} million a day (needs {mt / 1e6:g})" if np.isfinite(typ) else "unknown"),
        ("No trap today", not trap, "clean" if not trap else trap_words),
        ("Moves enough to pay the costs", bool(moves),
         f"normal day {move:.1f}% vs round trip {cost:.2f}% (needs {MOVE_COST_X:g}x)"),
    ]
    if market == "psx":
        lim = psxguard.limit_pct(price)
        lo_lock, up_lock = psxguard.limit_prices(price)
        v["lock"] = (lo_lock, up_lock)
        v["warnings"].append(f"Tomorrow's price limits: {px(lo_lock)} to {px(up_lock)} (±{lim:.1f}%). On a lower-lock "
                             "day nobody buys: a stop order cannot fill, so the real loss can be bigger than planned.")
        if np.isfinite(v["tick_pct"]) and v["tick_pct"] >= 0.25:
            v["warnings"].append(f"One price step (Rs 0.01) is {v['tick_pct']:.2f}% of the price: use LIMIT orders, "
                                 "never market orders.")
    if not in_band:
        v["action"] = "OUT OF BAND"
        v["reasons"] = [v["checks"][0][2]]
        return v
    if not liquid or locked:
        v["action"] = "AVOID"
        v["reasons"] = list(tr.why) or ["trap"]
        return v
    t = tickets.make(ctx, account, max_risk)
    v["ticket"], v["score"], v["strategy"] = t, t.score, t.strategy
    if t.action not in ("BUY", "BUY SMALL"):
        v["action"] = "AVOID" if trap else "WAIT"
        v["reasons"] = list(t.notes) or ["no tested strategy fires today"]
        return v
    if trap:                                                # a dip-buy inside a spike-and-fade share: half size
        v["checks"][2] = ("No trap today", True, "trap for breakouts (" + trap_words + "); this is a dip-buy, "
                          "which is allowed at half size")
        if t.action == "BUY":
            t.action, t.units = "BUY SMALL", t.units * 0.5
    if not moves:
        v["action"] = "WAIT"
        v["reasons"] = [f"its normal daily move ({move:.1f}%) is under {MOVE_COST_X:g}x the round-trip cost "
                        f"({cost:.2f}%): the costs eat the trade"]
        return v
    ref = t.close * (1 + L.SLIP[market])
    stop = _r2(t.stop, market, down=True)
    t1 = _r2(t.t1, market) if np.isfinite(t.t1) else np.nan
    t2 = _r2(t.t2, market) if np.isfinite(t.t2) else np.nan
    entry_max = _r2(t.chase_max, market, down=True)
    if market == "psx":
        entry_max = min(entry_max, psxguard.limit_prices(t.close)[1] - psxguard.TICK)   # never a buy AT the lock
    risk = ref - stop
    gain1 = (t1 / ref - 1) * 100 if np.isfinite(t1) else risk / ref * 100
    v["checks"].append(("First target pays for the costs", gain1 >= T1_COST_X * cost,
                        f"+{gain1:.1f}% vs round trip {cost:.2f}% (needs {T1_COST_X:g}x)"))
    if np.isfinite(tk):
        v["checks"].append(("Stop is more than noise", risk >= MIN_STOP_TICKS * tk,
                            f"{risk / tk:.0f} price steps away (needs {MIN_STOP_TICKS})"))
    bad = [c for c in v["checks"] if not c[1]]
    if bad or risk <= 0:
        v["action"] = "WAIT"
        v["reasons"] = [f"{c[0]}: {c[2]}" for c in bad] or ["no valid stop"]
        return v
    units = t.units
    if np.isfinite(v["max_order"]) and v["max_order"] > 0 and units * ref > v["max_order"]:
        units = v["max_order"] / ref
        v["warnings"].append(f"Size cut to {MAX_DAY_SHARE * 100:g}% of a normal day's trading "
                             f"({cur} {v['max_order']:,.0f}) so you can get out.")
    units = float(int(units)) if market == "psx" else tickets._round_units(units, ref)
    if units <= 0:
        v["action"] = "WAIT"
        v["reasons"] = ["the allowed size rounds to zero units (account or liquidity too small for this share)"]
        return v
    v.update(action=t.action, units=units, money=units * ref, risk_money=units * risk, stop=stop, t1=t1, t2=t2,
             entry_max=entry_max, stop_pct=risk / ref * 100, grade=t.grade, regime=t.regime, time_exit=t.time_exit)
    when = tickets.OPEN_TIME[market]
    o = [f"1. LIMIT BUY {units:,.8g} {symbol} at {when}, at no more than {px(entry_max)}. No fill at that price = "
         "no trade. Never a market order.",
         f"2. Right after the fill: STOP-LOSS for all units at {px(stop)} (-{risk / ref * 100:.1f}%). "
         f"Loss if it fills there ≈ {cur} {units * risk:,.2f}."]
    if np.isfinite(t1):
        o.append(f"3. LIMIT SELL half at T1 {px(t1)} (+{gain1:.1f}%). When it fills, move the stop to your entry.")
    if np.isfinite(t2):
        o.append(f"{len(o) + 1}. LIMIT SELL the rest at T2 {px(t2)} (+{(t2 / ref - 1) * 100:.1f}%).")
    if t.trail:
        o.append(f"{len(o) + 1}. Trail: {t.trail}.")
    if t.exit_rule:
        o.append(f"{len(o) + 1}. Exit rule: {t.exit_rule}.")
    o.append(f"{len(o) + 1}. Time exit: still holding after the {t.time_exit} candle → sell at the next open.")
    if market == "psx":
        o.append(f"{len(o) + 1}. If it closes at the upper lock while you hold it: sell half into the lock. "
                 "If a spike closes back under your entry: exit, don't wait for the stop.")
        o.append(f"{len(o) + 1}. No stop order in your broker's app? Set a price alert at {px(stop)} and sell by hand "
                 "the same minute. A stop you only keep in your head is not a stop.")
    v["orders"] = o
    v["reasons"] = list(t.notes)
    return v


# ------------------------------------------------------------------------------------------------------
# Text, table, scan
# ------------------------------------------------------------------------------------------------------
def text(v: dict) -> str:
    cur = CUR[v["market"]]
    head = f"🪙 {v['symbol']} · {v['action']}"
    if np.isfinite(_f(v["price"])):
        head += f" · {cur} {px(v['price'])}"
    if v["action"] in ("BUY", "BUY SMALL"):
        head += f" · {v['strategy']} · score {v['score']:.0f}/100"
    lines = [head]
    if v["action"] in ("BUY", "BUY SMALL"):
        lines.append(f"Signal: daily close {v['signal_date']} · size {v['units']:,.8g} units = {cur} "
                     f"{v['money']:,.2f} · risk {cur} {v['risk_money']:,.2f}")
        lines += v["orders"]
    for name, ok, detail in v["checks"]:
        lines.append(f"{'✓' if ok else '✗'} {name}: {detail}")
    lines += ["• " + r for r in v["reasons"]]
    lines += ["⚠ " + w for w in v["warnings"]]
    return "\n".join(lines)


def table(vs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([dict(symbol=v["symbol"], action=v["action"], price=v["price"], strategy=v["strategy"],
                              score=round(v["score"]), entry_max=v["entry_max"], stop=v["stop"], t1=v["t1"],
                              t2=v["t2"], units=v["units"], money=v["money"], risk=v["risk_money"],
                              cost_pct=v["cost_pct"], day_move_pct=v["day_move_pct"],
                              normal_day=v["typical_value"], why="; ".join(v["reasons"])[:200]) for v in vs])


def scan(symbols: list[str], fetch, market: str = "psx", account: float = 100_000.0, max_risk: float = 1.0,
         bench: pd.DataFrame | None = None, ticks: dict | None = None, lo: float | None = None,
         hi: float | None = None, min_typical: float | None = None, workers: int = 4) -> list[dict]:
    def one(sym):
        try:
            return evaluate(fetch(sym), sym, market, account, max_risk, bench, (ticks or {}).get(sym), lo, hi,
                            min_typical)
        except Exception as e:
            return dict(symbol=sym, market=market, action="NO DATA", price=np.nan, checks=[], warnings=[], orders=[],
                        reasons=[f"no data ({type(e).__name__})"], units=0.0, money=0.0, risk_money=0.0, score=0.0,
                        strategy="", ticket=None, cost_pct=np.nan, tick_pct=np.nan, day_move_pct=np.nan,
                        typical_value=np.nan, max_order=np.nan, stop=np.nan, t1=np.nan, t2=np.nan,
                        entry_max=np.nan, signal_date="")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        out = list(ex.map(one, symbols))
    return sorted(out, key=lambda v: (ORDER.get(v["action"], 9), -v["score"]))


# ------------------------------------------------------------------------------------------------------
# Which symbols are in the band (one request each: the PSX screener / the Binance 24 h tickers)
# ------------------------------------------------------------------------------------------------------
def psx_candidates(screener: pd.DataFrame, lo: float, hi: float, board: pd.DataFrame | None = None,
                   k: int = MAX_SCAN) -> list[str]:
    """PSX symbols priced inside [lo, hi], the most traded first (price x 30-day average volume)."""
    if screener is None or screener.empty or "price" not in screener:
        return []
    s = screener.copy()
    price = pd.to_numeric(s["price"], errors="coerce")
    if board is not None and len(board) and "current" in board:
        live = pd.to_numeric(board["current"], errors="coerce").reindex(s.index)
        price = live.where(live > 0, price)
    vol = pd.to_numeric(s["volume_avg_30d"], errors="coerce") if "volume_avg_30d" in s else pd.Series(1.0, index=s.index)
    val = (price * vol).fillna(0)
    m = (price >= lo) & (price <= hi)
    return list(val[m].sort_values(ascending=False).head(k).index)


def crypto_candidates(tickers: pd.DataFrame, catalog: pd.DataFrame | None, lo: float, hi: float,
                      min_volume: float = MIN_TYPICAL["crypto"], k: int = MAX_SCAN) -> list[str]:
    """Binance spot coins priced inside [lo, hi] with enough 24 h volume, ranked by usable daily move."""
    m = markets.movers(tickers, catalog, max_price=hi, min_volume=min_volume, k=10_000)
    if m is None or m.empty:
        return []
    return list(m[m.price >= lo].head(k).index)


# ------------------------------------------------------------------------------------------------------
# What did the trap filter do on the bundled low-priced coins? (PORTAL, XAI, PIXEL: all under $1)
# ------------------------------------------------------------------------------------------------------
def study(root: str = ".") -> pd.DataFrame:
    """Every ticket of the v4.13 ticket back-test on the bundled coins, tagged by what was known at its signal
    candle: trap (guards.py pump block or a failed breakout) and tool kind (dip / trend). The desk keeps clean
    tickets and dip tickets, and blocks trend / breakout tickets at a trap."""
    bench = pd.read_csv(os.path.join(root, "tests/data/BTC_close_1d.csv"))
    rows = []
    for sym, path, mk in L.STUDY:
        ctx = tickets.context(pd.read_csv(os.path.join(root, path)), sym, mk, bench)      # v4.13 rule, no filter
        tr = tickets.backtest(ctx)
        if tr.empty:
            continue
        f = tickets.trap_frame(ctx.x, mk, 0.0)        # liquidity is not part of this test
        pos = {pd.Timestamp(d): k for k, d in enumerate(ctx.x.date)}
        tr["trap"] = [bool(f.trap.iat[pos[pd.Timestamp(d)] - 1]) for d in tr.date]        # the signal candle
        tr["kind"] = np.where(tr.strategy.isin(tickets.DIP_KEYS), "dip", "trend")
        tr["kept"] = ~(tr.trap & (tr.kind == "trend"))
        rows.append(tr)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def study_desk(root: str = ".") -> pd.DataFrame:
    """The desk rule itself, re-simulated candle by candle (trap filter on: the score and the trade sequence are
    those of the filtered rule, not a re-labelling of the v4.13 trades)."""
    bench = pd.read_csv(os.path.join(root, "tests/data/BTC_close_1d.csv"))
    rows = [tickets.backtest(tickets.context(pd.read_csv(os.path.join(root, path)), sym, mk, bench,
                                             min_value=0.0, trap_filter=True)) for sym, path, mk in L.STUDY]
    return pd.concat(rows, ignore_index=True)


def study_table(tr: pd.DataFrame, desk: pd.DataFrame | None = None) -> pd.DataFrame:
    def row(name, t):
        if t.empty:
            return dict(tickets=name, trades=0)
        per = t.groupby("symbol").r.mean()
        return dict(tickets=name, trades=len(t), won=(t.r > 0).mean() * 100, avg_r=t.r.mean(),
                    pf=min(t.r[t.r > 0].sum() / max(-t.r[t.r < 0].sum(), 1e-9), 99.0),
                    coins_positive=f"{int((per > 0).sum())}/{per.size}")
    out = [row("All v4.13 tickets", tr),
           row("Kept by the desk", tr[tr.kept]),
           row("  clean signal, any tool", tr[~tr.trap]),
           row("  dip tool at a trap", tr[tr.trap & (tr.kind == "dip")]),
           row("Blocked by the desk (trend tool at a trap)", tr[~tr.kept])]
    if desk is not None:
        out.append(row("Desk rule re-simulated (trap filter on)", desk))
        if "oos" in desk and desk.oos.any():
            out.append(row("  of which after the walk-forward split", desk[desk.oos]))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Mizan low-price desk: PSX penny shares and cheap coins, with the "
                                             "checks a low price needs.")
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--market", default="psx", choices=["psx", "crypto"])
    ap.add_argument("--min", type=float, default=None, help="lowest price (PSX default 1, crypto 0)")
    ap.add_argument("--max", type=float, default=None, help="highest price (PSX default 20, crypto 1)")
    ap.add_argument("--account", type=float, default=None, help="account size (default: Rs 100,000 / $1,000)")
    ap.add_argument("--risk", type=float, default=1.0, help="max risk per trade, % of the account")
    ap.add_argument("--min-value", type=float, default=None, help="traded on a normal day (PKR / USD)")
    ap.add_argument("--top", type=int, default=MAX_SCAN, help="how many symbols of the band to scan")
    ap.add_argument("--all", action="store_true", help="print WAIT / AVOID verdicts too")
    ap.add_argument("--csv", help="daily candles from a file (date,open,high,low,close,volume)")
    ap.add_argument("--symbol", default="", help="name for --csv")
    ap.add_argument("--bench", help="BTC daily closes for --csv (crypto)")
    ap.add_argument("--study", action="store_true", help="the trap filter on the bundled low-priced coins")
    a = ap.parse_args(argv)
    lo = BAND[a.market][0] if a.min is None else a.min
    hi = BAND[a.market][1] if a.max is None else a.max
    a.account = ACCOUNT[a.market] if a.account is None else a.account
    if a.study:
        root = os.path.dirname(os.path.abspath(__file__))
        print(study_table(study(root), study_desk(root)).round(2).to_string(index=False))
        return
    if a.csv:
        bench = pd.read_csv(a.bench) if a.bench else None
        print(text(evaluate(pd.read_csv(a.csv), a.symbol or os.path.basename(a.csv), a.market, a.account, a.risk,
                            bench, None, lo, hi, a.min_value)))
        return
    import data
    ticks, bench = {}, None
    if a.market == "psx":
        syms = [s.upper() for s in a.symbols] or psx_candidates(data.psx_screener(), lo, hi, k=a.top)
        fetch = lambda s: data.psx_history(s, 2)                                        # noqa: E731
    else:
        cat = data.binance_catalog()
        syms = [data.crypto_base(s) for s in a.symbols] or crypto_candidates(data.crypto_tickers_mini(), cat, lo, hi,
                                                                             k=a.top)
        if cat is not None and "tick" in cat:
            ticks = cat["tick"].to_dict()
        bench = data.crypto_benchmark(2)
        fetch = lambda s: data.crypto_history(s, 2)                                     # noqa: E731
    if not syms:
        print(f"No {a.market} symbols priced {lo:g} to {hi:g} found (or the list couldn't be loaded).")
        return
    vs = scan(syms, fetch, a.market, a.account, a.risk, bench, ticks, lo, hi, a.min_value)
    shown = [v for v in vs if a.all or v["action"] in ("BUY", "BUY SMALL")]
    counts = pd.Series([v["action"] for v in vs]).value_counts().to_dict()
    print(f"Scanned {len(vs)} symbols priced {lo:g} to {hi:g}: " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    print("\n\n".join(text(v) for v in shown) if shown else
          "No BUY today. That is a valid answer: in penny shares most days are WAIT or AVOID.")


if __name__ == "__main__":
    main(sys.argv[1:])
