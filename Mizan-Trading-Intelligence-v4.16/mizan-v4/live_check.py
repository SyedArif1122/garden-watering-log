"""Live check: run ONE real scan with PSX data and write down where every stock ended up.

Run it where the bot runs (your computer, Colab or the Streamlit server), after the market closes:

    python live_check.py                       # KMI All Share (every Shariah stock)
    python live_check.py --universe KMI30      # faster: 30 stocks
    python live_check.py --limit 60            # only the first 60 symbols of the list

It prints a report and saves it as live_check_report.txt (plus live_check_rows.csv with every
stock's numbers). The report answers: did PSX data load, how many stocks have a Buy score, how many
signals passed every check, how many are best available, and which checks removed the rest.
Nothing is sent to your phone and no settings are changed.
"""
from __future__ import annotations

import argparse
import collections
import os
import time

import pandas as pd

import board
import briefing
import data
import discipline
import engine
import signals

HERE = os.path.dirname(os.path.abspath(__file__))


def report(b: "briefing.Briefing", s: "briefing.Settings", took: float = 0.0) -> str:
    df = b.frame()
    out = [f"MIZAN LIVE CHECK, scan of {b.when} PKT", f"List: {b.universe}. Loaded {len(df)} stocks, "
           f"{len(b.failed)} could not be loaded" + (f" (took {took:.0f} s)." if took else ".")]
    if b.failed:
        out.append("  Not loaded: " + ", ".join(sorted(b.failed)[:40]) + (" ..." if len(b.failed) > 40 else ""))
    if df.empty:
        out.append("NO DATA: PSX prices did not load at all. Check the internet connection and that "
                   "'pip install -r requirements.txt' ran (it installs psxdata).")
        return "\n".join(out)
    out.append(f"Last candle in the data: {df.date.max()} (oldest last candle: {df.date.min()}).")
    out.append("Market trend: " + {True: "up", False: "DOWN", None: "unknown"}[b.market_up])
    hl = discipline.breadth(df, b.market_up)
    if hl["score"] == hl["score"]:
        out.append(f"Market health {hl['score']:.0f}/100 ({hl['zone']}): small-profit amount x {hl['exposure']:g}.")
    br = briefing.breaker_now(s, "psx")
    out.append(f"Circuit breaker: {br.state}. Based on {br.source}.")

    # ---- 1. swing funnel
    out += ["", "1) SWING (days to weeks)"]
    n_buy = int((df.score >= engine.BUY).sum())
    out.append(f"   Buy score (+{engine.BUY:g} or more): {n_buy} of {len(df)}")
    out.append(f"   Ready (passed): {int((df.ready_tone == 'buy').sum())} | tradable with cautions: "
               f"{int((df.ready_tone == 'wait').sum())} | Buy score but a check failed: "
               f"{int(((df.score >= engine.BUY) & (df.ready_tone == 'sell')).sum())}")
    lab = df.label.value_counts().to_dict()
    out.append("   Labels: " + ", ".join(f"{k} {v}" for k, v in lab.items()))

    # ---- 2. day trades
    out += ["", "2) DAY TRADES (next session)"]
    cost = briefing.mkt_cost("psx")
    if board.has_quick(df):
        q = board.quick_board(df, s.capital, cost)
        out.append("   Setups today: " + ", ".join(f"{k} {v}" for k, v in df.qt_setup.value_counts().items()))
        out.append(f"   With a tested edge: {int(q.edge.sum())} of {len(q)}")
        why = q[~q.edge].why_not.value_counts()
        out.append("   No edge because: " + ", ".join(f"{k} {v}" for k, v in why.items()))
        qv = board.validate(q[q.edge], "psx", b.market_up)
        if len(qv):
            out.append(f"   Passed all 11 checks: {int(qv.valid.sum())} | momentum tier: "
                       f"{int((qv.tier == 'Momentum (high risk)').sum())}")
            c = collections.Counter(x for w in qv.val_why for x in str(w).split("; ") if x)
            out.append("   Checks failed most often: " + ", ".join(f"{k} {v}" for k, v in c.most_common(8)))
    else:
        out.append("   No quick-trade fields in this scan (an error inside the scan).")

    # ---- 3. small-profit trades
    out += ["", f"3) SMALL-PROFIT DAY TRADES (target +{s.small_tp_pct:g}%)" if s.small_tp_pct else
            "3) SMALL-PROFIT DAY TRADES (most reliable target)"]
    sp = board.safe_penny(df, s.capital * (hl["exposure"] if s.protect else 1.0) or 1.0, None,
                          target_pct=s.small_tp_pct or None, model=b.model) if "pn_tp" in df else pd.DataFrame()
    if len(sp):
        out.append(f"   Plans worked out: {len(sp)} | passed every check: {int(sp.safe.sum())} | best available: "
                   f"{int(sp.near.sum())}")
        c = collections.Counter(x for w in sp.safe_why for x in str(w).split("; ") if x)
        out.append("   Checks failed most often: " + ", ".join(f"{k} {v}" for k, v in c.most_common(8)))
        out.append(f"   Tested hit rate: median {sp.pn_p.median():.0f}%, best {sp.pn_p.max():.0f}% | average result: "
                   f"median {sp.pn_avg.median():+.2f}%, best {sp.pn_avg.max():+.2f}% | plans with a positive "
                   f"average: {int((sp.pn_avg > 0).sum())}")
    else:
        out.append("   No plan could be worked out.")

    # ---- 4. what the bot would show
    cards = briefing.signal_cards(df, s, "psx", b.market_up, b.model)
    full = cards[cards.tier == signals.TIER_FULL]
    near = cards[cards.tier == signals.TIER_NEAR]
    out += ["", "4) WHAT THE BOT SHOWS FROM THIS SCAN",
            f"   Passed every check: {full.symbol.nunique()} stocks ({len(full)} plans) | best available: "
            f"{near.symbol.nunique()} stocks ({len(near)} plans)"]
    for name, part in (("By type, passed", full), ("By type, best available", near)):
        if len(part):
            out.append(f"   {name}: " + ", ".join(f"{k} {v}" for k, v in part.kind.value_counts().items()))
    if len(near):
        c = collections.Counter(x for w in near.missed for x in str(w).split("; ") if x)
        out.append("   Best available missed: " + ", ".join(f"{k} {v}" for k, v in c.most_common(8)))
    out += ["", "5) THE MESSAGE", ""]
    out += signals.text(cards, "PKR", engine.px, max(s.signals_n, 8), briefing.account_of(s), s.max_risk_pct,
                        s.max_trades)
    wl = signals.watchlist(df, engine.px, 8, skip=set(cards.symbol))
    if wl:
        out += [""] + wl
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Mizan live check: one real PSX scan and a report of the funnel")
    ap.add_argument("--universe", default="KMIALLSHR", help="KMI30, KMIALLSHR (default) or ALL")
    ap.add_argument("--limit", type=int, default=0, help="scan only the first N symbols (0 = all)")
    ap.add_argument("--capital", type=float, default=None, help="amount per trade in PKR")
    a = ap.parse_args()
    s, _ = briefing.load()
    s.market, s.universe, s.include_news = "psx", a.universe, False
    if a.capital:
        s.capital = a.capital
    print(f"Loading the {a.universe} list from PSX ...")
    try:
        uni = data.psx_universe(a.universe)
    except Exception as e:
        print(f"PSX could not be reached: {type(e).__name__}: {str(e)[:300]}")
        return
    if a.limit:
        uni = uni[:a.limit]
    print(f"{len(uni)} symbols. Scanning (this takes a few minutes for the full list) ...")
    t0 = time.time()
    b = briefing.run(s, universe=uni, progress=lambda i, n, sym: print(f"  {i}/{n} {sym}      ", end="\r"))
    text = report(b, s, time.time() - t0)
    print("\n" + text)
    with open(os.path.join(HERE, "live_check_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    drop = [c for c in b.frame().columns if c.startswith("_")]
    b.frame().drop(columns=drop).to_csv(os.path.join(HERE, "live_check_rows.csv"), index=False)
    print("\nSaved: live_check_report.txt and live_check_rows.csv (send me both).")


if __name__ == "__main__":
    main()
