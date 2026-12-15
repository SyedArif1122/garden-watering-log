"""Quick-profit mode (v4.8): for pump / very volatile coins, take a SMALL dollar profit, exit, and buy again on
the next sharp dip. Nothing is blocked: a coin the pump guard (guards.py) flags gets this plan instead of a swing plan.

v4.8 change (why v4.7.1 only broke even): it bought on ANY day. In 100 PORTAL trades 54 reached no target in 3 days
and drifted out at a small loss, and buys right after a +10% day won only 14%. Professional short-term traders
(Larry Connors' RSI-2 method) buy only after a SHARP DIP and sell when price snaps back to its short average.
Tested on PORTAL (444 days) and XAI (400 days, never used to choose anything), $40 trades:

                                  PORTAL won / total      XAI won / total
    v4.7.1 buy any day              46% /  +$19           41% /  −$22
    v4.8 dip rule                   65% /  +$38           55% /   +$1

v4.9: every dip gets a GRADE from the crypto market. A = BTC closed above its 20-day average (full size),
B = BTC below it (half size, or skip). On 3 coins (PORTAL, XAI and PIXEL, the last never used to choose anything):
A-grade dips won 67-80% and made money on all three; B-grade dips lost on two of three. Candlestick confirmation
(hammer / engulfing at the dip, or a bullish candle after it), waiting for a close above the dip day's high, and a
stop under the dip day's low were tested too and did not help (GUARDS.md).

Example: $40, goals $5 and $10, max loss $5.
    BUY      only when a daily CLOSE has RSI-2 under 10 (a sharp 1-2 day drop) and the day was not up 10%+;
             bought at the next open. The card shows the close that would trigger it ("dip level").
    TP1      sell HALF at +$5 (after the 0.1% fee both sides) -> stop of the rest to your entry
    TP2      sell the rest at +$10
    BOUNCE   or sell everything when a daily close is back ABOVE the 5-day average while in profit (Connors' exit:
             the dip has bounced; this is where most of the small profits come from)
    STOP     sell everything at −$5
    TIME     out after HOLD days if none of these came
    AGAIN    after any exit, wait for the next dip signal.

Replay rules: signal on a completed daily close, bought at the next open plus slippage, a candle touching both the
stop and a target counts as the STOP, fees both sides. Past results don't promise the next trade, and a few dozen
trades per coin is a small sample.

Live guidance: advise() says WAIT FOR DIP / GET READY / BUY NOW / HOLD / SELL HALF / SELL ALL / TAKE PROFIT / EXIT /
TIME EXIT. Phone alerts: `python quickprofit.py PORTAL --size 40 --goal 5 10 --send --every 300`.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import guards

FEE = 0.001                # Binance spot fee per side
SLIP = 0.002               # slippage on market / stop fills of a thin coin
HOLD = 3                   # days a quick trade may last
REPLAY_DAYS = 365
RSI2_MAX = 10.0           # v4.8: buy only after a sharp dip (Connors RSI-2 rule; 5-20 all tested fine)
NO_CHASE_PCT = 10.0       # never buy after a +10% day (pumps fade)
BTC_MA = 20               # v4.9 grade: A = BTC closed above its 20-day average on the signal day, else B
B_SIZE = 0.5              # B-grade dips: half size (they lost on 2 of 3 test coins)
MIN_TRADES = 8
BREAKDOWN_DAYS = 20
DEFAULT = (40.0, 5.0, 10.0, 5.0)     # size $, goal 1 $, goal 2 $, max loss $ (used by the scanner)
GOAL_PRESETS = {"Small: +$5 / +$10 on $40": (40.0, 5.0, 10.0, 5.0),
                "Bigger: +$15 / +$20 on $40": (40.0, 15.0, 20.0, 10.0)}


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def levels(buy: float, size: float, g1: float, g2: float, max_loss: float) -> tuple[float, float, float]:
    """TP1, TP2 and stop PRICES so the position of `size` dollars bought at `buy` makes +g1 / +g2 dollars or loses
    max_loss dollars, after the fee on both sides."""
    f = (1 - FEE) ** 2

    def px(target_usd):
        return buy * (1 + target_usd / size) / f
    return px(g1), px(g2), (buy * (1 - max_loss / size) / (f * (1 - SLIP)) if max_loss < size else 0.0)


def _usd(fill: float, out: float, size: float) -> float:
    return size * (out / fill * (1 - FEE) ** 2 - 1)


def indicators(d: pd.DataFrame) -> pd.DataFrame:
    """RSI-2 (Wilder), its components, the 5-day average and the day's change, on completed daily candles."""
    x = d.copy()
    delta = x.close.diff()
    x["g2"] = delta.clip(lower=0).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    x["l2"] = (-delta.clip(upper=0)).ewm(alpha=0.5, adjust=False, min_periods=2).mean()
    rs = x.g2 / x.l2.replace(0, np.nan)
    x["rsi2"] = (100 - 100 / (1 + rs)).where(x.l2 != 0, 100.0).where(x.g2.notna())
    x["sma5"] = x.close.rolling(5).mean()
    x["chg"] = x.close.pct_change() * 100
    return x


def signal_mask(x: pd.DataFrame, rule: str = "dip") -> np.ndarray:
    """Days whose CLOSE gives a buy for the next open. 'dip' = v4.8 rule, 'every' = v4.7.1 (any day)."""
    if rule == "every":
        return np.ones(len(x), bool)
    return ((x.rsi2 < RSI2_MAX) & ~(x.chg > NO_CHASE_PCT)).fillna(False).to_numpy()


def dip_trigger(x: pd.DataFrame) -> float:
    """The close TODAY that would make RSI-2 < RSI2_MAX (Wilder, alpha 1/2): buy if the day closes at or below it."""
    r = x.iloc[-1]
    g, lo, c = _f(r.g2), _f(r.l2), _f(r.close)
    if not (np.isfinite(g) and np.isfinite(lo) and c > 0):
        return np.nan
    k = RSI2_MAX / (100 - RSI2_MAX)                 # RSI < M  <=>  gain/loss < M/(100-M)
    need = g / k - lo                               # the down move that brings it there
    t = c - max(need, 0.0) - 1e-12 * c
    return t if t > 0 else np.nan                   # no single day can make that dip: wait for tomorrow's level


def btc_up(dates: pd.Series, bench: pd.DataFrame | None) -> np.ndarray:
    """Per date: True when BTC's close was above its BTC_MA-day average (known at that close). None bench = NaN."""
    if bench is None or len(bench) < BTC_MA + 1:
        return np.full(len(dates), np.nan)
    b = bench[["date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    b = b.dropna().drop_duplicates("date").sort_values("date")
    b["up"] = (b.close > b.close.rolling(BTC_MA).mean()).astype(float).where(b.close.rolling(BTC_MA).count() >= BTC_MA)
    left = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates).reset_index(drop=True)).dt.tz_localize(None)
                         .dt.normalize().astype("datetime64[ns]")})
    left["_i"] = range(len(left))
    m = pd.merge_asof(left.sort_values("date"), b[["date", "up"]], on="date").sort_values("_i")
    return m.up.to_numpy(float)


def replay(d: pd.DataFrame, size: float, g1: float, g2: float, max_loss: float, hold: int = HOLD,
           days: int = REPLAY_DAYS, rule: str = "dip", sma5_exit: bool = True,
           bench: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every quick trade the plan would have made (one at a time). Signal on a completed close, bought at the next
    OPEN (+ slippage). Exits: stop (first if both touched), half at TP1, rest at TP2 or break-even, the Connors exit
    (a CLOSE above the 5-day average while in profit), or the time limit. Columns: date, fill, usd, outcome, bars,
    tp1."""
    x = indicators(d)
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    s5 = x.sma5.to_numpy(float)
    sig = signal_mask(x, rule)
    up = btc_up(x.date, bench)
    n = len(x)
    rows = []
    i = max(20, n - days - 1)
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        j = i + 1
        fill = o[j] * (1 + SLIP)
        t1, t2, sl = levels(fill, size, g1, g2, max_loss)
        half, usd, out, m = False, 0.0, None, j
        for m in range(j, min(n, j + hold)):
            part = size / (2 if half else 1)
            stop_now = fill * (1 + 2 * FEE) if half else sl
            if m > j and o[m] <= stop_now:                       # gapped through the stop
                usd += _usd(fill, o[m] * (1 - SLIP), part)
                out = "half, then break-even" if half else "stop"
                break
            if l[m] <= stop_now:                                 # stop first when both are touched
                usd += _usd(fill, stop_now * (1 - SLIP), part)
                out = "half, then break-even" if half else "stop"
                break
            if not half and h[m] >= t1:
                usd += _usd(fill, t1, size / 2)
                half = True
            if half and h[m] >= t2:
                usd += _usd(fill, t2, size / 2)
                out = "TP2"
                break
            if sma5_exit and c[m] > s5[m] and c[m] > fill * (1 + 2 * FEE):
                usd += _usd(fill, c[m] * (1 - SLIP), size / (2 if half else 1))
                out = "back above 5-day avg"
                break
        if out is None:                                           # time exit at the last close
            usd += _usd(fill, c[m] * (1 - SLIP), size / (2 if half else 1))
            out = "TP1 + time" if half else "time"
        g = "A" if up[i] == 1 else "B" if up[i] == 0 else "?"
        rows.append((pd.Timestamp(x.date.iloc[j]), fill, usd, out, m - j + 1, half, g))
        i = m + 1
    return pd.DataFrame(rows, columns=["date", "fill", "usd", "outcome", "bars", "tp1", "grade"])


def stats(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return dict(n=0, tp1=np.nan, tp2=np.nan, stop=np.nan, avg=np.nan, total=0.0, worst=np.nan, win=np.nan)
    n = len(tr)
    return dict(n=n, tp1=tr.tp1.mean() * 100, tp2=(tr.outcome == "TP2").mean() * 100,
                stop=(tr.outcome == "stop").mean() * 100, avg=float(tr.usd.mean()), total=float(tr.usd.sum()),
                worst=float(tr.usd.min()), win=float((tr.usd > 0.05).mean() * 100))


def plan(daily: pd.DataFrame, symbol: str = "", size: float = 40.0, g1: float = 5.0, g2: float = 10.0,
         max_loss: float = 5.0, market_up: bool | None = None, bench: pd.DataFrame | None = None) -> dict:
    """Today's quick-profit plan from completed daily candles, with its replay on this coin's history."""
    d = daily[["date", "open", "high", "low", "close"]].copy().reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    for col in ("open", "high", "low", "close"):
        d[col] = pd.to_numeric(d[col], errors="coerce").astype(float)
    d = d.dropna().reset_index(drop=True)
    g2 = max(g2, g1)
    if len(d) < 30:
        return dict(symbol=symbol, ok=False, why="needs at least 30 daily candles")
    x = indicators(d)
    table, trades = [], {}
    for rule, label in (("dip", "dip rule, all"), ("every", "old: buy any day")):
        tr = replay(d, size, g1, g2, max_loss, rule=rule, sma5_exit=rule == "dip", bench=bench)
        trades[rule] = tr
        table.append(dict(rule=label, **stats(tr)))
    dt = trades["dip"]
    if bench is not None and len(dt):
        table.insert(1, dict(rule="A: dip + BTC rising", **stats(dt[dt.grade == "A"])))
        table.insert(2, dict(rule="B: dip + BTC falling", **stats(dt[dt.grade == "B"])))
    tbl = pd.DataFrame(table)
    best = tbl.iloc[0]
    r = x.iloc[-1]
    c = float(r.close)
    active = bool(signal_mask(x)[-1])
    up_now = btc_up(x.date.iloc[[-1]], bench)[0]
    if not np.isfinite(up_now) and market_up is not None:
        up_now = 1.0 if market_up else 0.0
    grade = "A" if up_now == 1 else "B" if up_now == 0 else "?"
    trig = c if active else dip_trigger(x)
    buy = c if active else trig
    t1, t2, sl = levels(buy if np.isfinite(buy) and buy > 0 else c, size, g1, g2, max_loss)
    ra = float(guards.robust_atr(d).iloc[-1])
    low20 = float(d.close.iloc[-BREAKDOWN_DAYS - 1:-1].min()) if len(d) > BREAKDOWN_DAYS else np.nan
    breaking = np.isfinite(low20) and c < low20
    gf = guards.frame(d).iloc[-1]
    warn = []
    if grade == "B":
        warn.append(f"Grade B: BTC is under its {BTC_MA}-day average. In the tests these dips lost money on 2 of 3 coins: "
                    f"use half size (${size * B_SIZE:.0f}) or skip.")
    if breaking:
        warn.append(f"New {BREAKDOWN_DAYS}-day low: falling hard. The dip rule still buys, but use half the size.")
    if int(best.n) < MIN_TRADES:
        warn.append(f"Only {int(best.n)} past dip trades on this coin: too few to trust the numbers.")
    elif _f(best.avg) < -0.1:
        warn.append(f"On this coin the dip plan LOST ${-_f(best.avg):.2f} per trade over the last year. Skip it or "
                    "use the smaller goal.")
    if bool(gf.pump_hangover):
        warn.append("A pump happened recently: spikes fade fast, so sell into strength, don't wait for more.")
    if active and _f(r.chg) > NO_CHASE_PCT:
        warn.append("Up more than 10% today: never chase it.")
    return dict(symbol=symbol, ok=True, date=str(d.date.iloc[-1].date()), close=c, ra=ra, ra_pct=ra / c * 100,
                rsi2=_f(r.rsi2), sma5=_f(r.sma5), active=active, trigger=trig,
                buy=buy, market_buy=active, t1=t1, t2=t2, stop=sl, size=size, g1=g1, g2=g2, max_loss=max_loss,
                qty=size / buy if buy and buy > 0 else 0.0, hold=HOLD, breakdown=low20, breaking=breaking,
                table=tbl, trades=trades["dip"], best=best.to_dict(), warnings=warn, pump=bool(gf.pump_block), k=0.0,
                grade=grade, size_now=size * (B_SIZE if grade == "B" else 1.0))


def advise(p: dict, price: float, entry: float | None = None, half_sold: bool = False,
           days_held: int = 0) -> tuple[str, str]:
    """(ACTION, what to do) for the live price. entry=None: not in a trade."""
    if not p.get("ok") or not np.isfinite(_f(price)):
        return "NO DATA", "No price."
    size = p["size"]
    if entry is None:
        if p["active"]:
            t1, t2, sl = levels(price, size, p["g1"], p["g2"], p["max_loss"])
            if p.get("grade") == "B":
                half = size * B_SIZE
                return "BUY SMALL", (f"Grade B dip (BTC is falling). If you take it, buy only ${half:.0f} (half size) at "
                                     f"about {price:.6g}: sell half at +{(t1 / price - 1) * 100:.1f}%, the rest at "
                                     f"+{(t2 / price - 1) * 100:.1f}%, stop −{(1 - sl / price) * 100:.1f}%, or sell on a close "
                                     "back above the 5-day average while in profit. Skipping it is fine.")
            tag = "Grade A (BTC rising): the best kind of dip. " if p.get("grade") == "A" else ""
            return "BUY NOW", (f"{tag}Dip signal (RSI-2 {p['rsi2']:.0f} < {RSI2_MAX:g}). Buy ${size:.0f} at about "
                               f"{price:.6g}. Then at once: sell half at {t1:.6g} (+${p['g1']:.0f}), the rest at "
                               f"{t2:.6g} (+${p['g2']:.0f}), stop {sl:.6g} (−${p['max_loss']:.0f}). Also sell when a "
                               f"daily close is back above the 5-day average while you are in profit.")
        trig = p["trigger"]
        if not np.isfinite(_f(trig)) or trig <= 0:
            return "WAIT FOR DIP", "No dip yet. The bot buys only after a sharp dip (RSI-2 under 10)."
        gap = (price / trig - 1) * 100
        if gap <= 0:
            return "GET READY", (f"Price is at the dip level {trig:.6g}. If the day CLOSES at or below it, buy at the "
                                 "next open (00:00 UTC).")
        return "WAIT FOR DIP", (f"Buy only after a sharp dip: a daily close at or below {trig:.6g} "
                                f"({gap:.1f}% lower). Don't buy before.")
    t1, t2, sl = levels(entry, size, p["g1"], p["g2"], p["max_loss"])
    qty = size / entry
    held = qty / 2 if half_sold else qty
    pnl = held * price * (1 - FEE) ** 2 - (size / 2 if half_sold else size)
    be = entry * (1 + 2 * FEE)
    if price >= t2:
        return "SELL ALL", f"Target 2 reached: sell {'the rest' if half_sold else 'everything'} now " \
                           f"(≈ +${p['g2']:.0f} on the position). Then wait for the next dip signal."
    if not half_sold and price >= t1:
        return "SELL HALF", (f"+${p['g1']:.0f} reached: sell half now and move the stop of the rest to {be:.6g} "
                             f"(your entry). Rest targets {t2:.6g}.")
    if half_sold and price <= be:
        return "EXIT", f"Back at your entry: sell the rest at {be:.6g}. The first half's profit is safe."
    if not half_sold and price <= sl:
        return "EXIT", f"Stop reached: sell now (≈ −${p['max_loss']:.0f}). Don't hold and hope."
    sma5 = _f(p.get("sma5"))
    if np.isfinite(sma5) and price > sma5 and price > be:
        return "TAKE PROFIT", (f"Back above the 5-day average ({sma5:.6g}) and in profit ({pnl:+.2f} $): the dip has "
                               "bounced. Sell at the daily close (or now to lock it), then wait for the next dip.")
    if days_held >= p["hold"]:
        return "TIME EXIT", f"{days_held} days without the target: sell at the market ({pnl:+.2f} $) and free " \
                            "the money."
    return "HOLD", (f"Now {pnl:+.2f} $. Half at {t1:.6g}, rest at {t2:.6g}, stop {be if half_sold else sl:.6g}; "
                    f"or sell on a close above the 5-day average ({sma5:.6g}).")


def card_text(p: dict) -> list[str]:
    if not p.get("ok"):
        return [f"{p.get('symbol', '')}: {p.get('why', 'no plan')}"]
    b = p["best"]
    old = p["table"][p["table"].rule == "old: buy any day"].iloc[0]
    how = ("NOW: today's close is a dip signal (RSI-2 " + f"{p['rsi2']:.0f})" if p["active"]
           else f"only after a sharp dip: a daily close at or below {_f(p['trigger']):.6g}"
           if np.isfinite(_f(p["trigger"])) else "only after a sharp dip (not possible in one day from here; the "
           "dip level is updated every daily close)")
    out = [f"{p['symbol']} quick profit (${p['size']:.0f}): buy {how}",
           f"Sell half at +${p['g1']:.0f}, the rest at +${p['g2']:.0f}, or everything on a close back above the 5-day "
           f"average while in profit; stop −${p['max_loss']:.0f}; out after {p['hold']} days",
           (f"Last year on this coin: {int(b['n'])} dip trades, won {b['win']:.0f}%, average {b['avg']:+.2f} $ per "
            f"trade, total {b['total']:+.0f} $ (buying any day: {int(old['n'])} trades, won {_f(old['win']):.0f}%, "
            f"total {_f(old['total']):+.0f} $)") if b["n"] else "No past dip trades to test on."]
    t = p["table"]
    for lab in ("A: dip + BTC rising", "B: dip + BTC falling"):
        rr = t[t.rule == lab]
        if len(rr) and int(rr.n.iloc[0]):
            out.append(f"{lab}: {int(rr.n.iloc[0])} trades, won {rr.win.iloc[0]:.0f}%, total {rr.total.iloc[0]:+.0f} $")
    if p.get("grade") in ("A", "B"):
        out.insert(1, f"Today's grade: {p['grade']} ({'BTC above' if p['grade'] == 'A' else 'BTC below'} its {BTC_MA}-day "
                      f"average) → size ${p['size_now']:.0f}")
    return out + ["⚠ " + w for w in p["warnings"]]


# ----------------------------------------------------------------------------------------------------------
# CLI: watch one coin and send a phone alert when the action changes
# ----------------------------------------------------------------------------------------------------------
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Quick-profit guidance for one coin (small $ targets, buy again on dips)")
    ap.add_argument("symbol")
    ap.add_argument("--size", type=float, default=40.0, help="dollars per trade")
    ap.add_argument("--goal", type=float, nargs=2, default=(5.0, 10.0), help="profit for half / for the rest, $")
    ap.add_argument("--max-loss", type=float, default=5.0, help="loss in $ that ends the trade")
    ap.add_argument("--entry", type=float, default=None, help="your buy price, if you are in the trade")
    ap.add_argument("--half", action="store_true", help="you already sold half")
    ap.add_argument("--days", type=int, default=0, help="days you have held it")
    ap.add_argument("--every", type=int, default=0, help="repeat every N seconds (0 = once)")
    ap.add_argument("--send", action="store_true", help="send alerts through the channels in the environment")
    a = ap.parse_args(argv)
    import alerts
    import data
    ch = alerts.channels_from_env() if a.send else alerts.Channels()
    state_f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mizan_data", f"quick_{a.symbol.upper()}.json")
    while True:
        daily = data.crypto_history(a.symbol, 1)
        p = plan(daily, a.symbol.upper(), a.size, a.goal[0], a.goal[1], a.max_loss)
        price = _f(data.live_price("crypto", a.symbol).get("price"))
        act, txt = advise(p, price, a.entry, a.half, a.days)
        msg = f"{a.symbol.upper()} {price:.6g}: {act}. {txt}"
        print("\n".join(card_text(p)) + "\n→ " + msg)
        try:
            last = json.load(open(state_f)).get("act")
        except (OSError, ValueError):
            last = None
        if a.send and act != last and act not in ("HOLD", "WAIT FOR DIP"):
            print("\n".join(alerts.send(ch, msg, call=act in ("EXIT", "SELL ALL"), title=f"Mizan quick: {act}")))
        os.makedirs(os.path.dirname(state_f), exist_ok=True)
        json.dump({"act": act, "at": time.time()}, open(state_f, "w"))
        if a.every <= 0:
            break
        time.sleep(a.every)


if __name__ == "__main__":
    main()
