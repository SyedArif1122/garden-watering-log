"""🎯 Pro signals view (v4.3): one screen for the strictest buy signals across every market.

Crypto mode scans any part of Binance spot (coins, US stocks = bStocks, gold, high movers, or everything);
PSX mode scans the sidebar's PSX list and adds sector rotation, volume shockers, price locks and
fundamental guard rails. Every PRO BUY / WATCH is written to the signal journal and graded later.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import edge
import fakeout
import journal
import manage
import markets
import portfolio
import psx_pro
from engine import px

SCOPES_CRYPTO = {
    "Crypto coins (all Binance spot)": ("BINANCE_ALL", None),
    "US stocks on Binance (bStocks)": ("BSTOCKS", None),
    "Gold (PAXG / XAUT)": ("GOLD", None),
    "High movers": ("MOVERS", None),
    "Everything on Binance": ("EVERYTHING", None),
    "My sidebar list": ("SIDEBAR", None),
}
SHOW = ("PRO BUY only", "PRO BUY + WATCH", "Everything scanned")
MAX_SCAN = {"crypto": 250, "psx": 150}
REFRESH = {"crypto": 900.0, "psx": 1800.0}


def _f(x, default=np.nan) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------------------------------------------
# Data plumbing
# ------------------------------------------------------------------------------------------------------
def _items(ctx, scope_key: str, cap: int) -> list[tuple[str, str]]:
    if not ctx.is_crypto:
        uni = list(ctx.universe)
        scr = data.psx_screener()
        if len(scr) and "market_cap" in scr:          # biggest first, so a cap keeps the liquid names
            uni.sort(key=lambda s_: -_f(scr["market_cap"].get(s_, np.nan), 0))
        return [(s_, "PSX") for s_ in uni[:cap]]
    syms = list(ctx.universe) if scope_key == "SIDEBAR" else data.crypto_universe(scope_key)
    stocks = data.stock_set()
    return [(s_, markets.classify(s_, stock_set=stocks)) for s_ in syms[:cap]]


def _bench_fn(ctx):
    def fn(cls: str):
        if cls == "PSX":
            b = ctx.bench if ctx.bench is not None else data.psx_benchmark(ctx.years)
            return b, "KMI-30 basket"
        for b_sym in markets.BENCH.get(cls, ["BTC"]):
            try:
                return data.crypto_history(b_sym, ctx.years), b_sym
            except Exception:
                continue
        return None, ""
    return fn


def _fetch_daily(market: str, sym: str) -> pd.DataFrame:
    return data.crypto_history(sym, 1) if market == "crypto" else data.psx_history(sym, 1)


def get_desk(ctx, scope_key: str, cap: int) -> edge.Desk:
    market = ctx.mkt.key
    scope_id = (f"SIDEBAR:{ctx.uni_name}" if scope_key == "SIDEBAR" else scope_key) if ctx.is_crypto else ctx.uni_name
    key = f"{market}:{scope_id}:{ctx.years}:{cap}"
    d = edge.desk(key, daily_fn=ctx.fetch, bench_fn=_bench_fn(ctx),
                  bars4h_fn=(lambda s_: data.crypto_intraday(s_, "4h", 300)) if ctx.is_crypto else None,
                  market=market, cost=ctx.mkt.cost_per_side, every=REFRESH[market],
                  workers=6 if ctx.is_crypto else 2)
    if not d.items:
        try:
            d.set_items(_items(ctx, scope_key, cap))
        except Exception as e:
            d.err = f"couldn't load the list: {type(e).__name__}"
    return d


def _after_scan(ctx, record: bool):
    """Record the new signals, then grade open ones with the same (cached) history the scan used."""
    market, years = ctx.mkt.key, ctx.years

    def fetch(mk, sym):
        return (data.crypto_history(sym, years) if mk == "crypto" else data.psx_history(sym, years))

    def fn(table: pd.DataFrame):
        if record:
            journal.record(table, market)
        journal.resolve(fetch, max_n=40)
    return fn


# ------------------------------------------------------------------------------------------------------
# Cards
# ------------------------------------------------------------------------------------------------------
def _gate_html(gates) -> str:
    return "".join(f'<i class="{"" if ok else "w"}">{"✓" if ok else "✗"} {n}: {det}</i>' for n, ok, det in gates)


def card(s: edge.Signal, cur: str, account: float, risk_pct: float, extra: list[str] | None = None) -> str:
    tone = edge.VERDICT_TONE.get(s.verdict, "")
    g = s.grade
    size = edge.position_size(account, risk_pct, s.entry, s.stop)
    win = (f"{s.edge.get('win', np.nan):.0f}% (95% range {s.win_lo:.0f}-{s.win_hi:.0f}%)"
           if np.isfinite(s.win_lo) else "not tested")
    stats = [("Entry", px(s.entry)), ("Stop", f"{px(s.stop)} (−{_f(s.risk_pct, 0):.1f}%)"),
             ("T1 (break-even point)" if s.system == "trend" else "T1 (sell half)",
              f"{px(s.t1)} (+{(s.t1 / s.entry - 1) * 100:.1f}%)" if s.entry > 0 else px(s.t1)),
             ("T2 (typical good win)" if s.system == "trend" else "T2 (stretch)", px(s.t2)),
             ("This exit vs fixed target", f"{_f(s.own.get('avg_r'), 0):+.2f}R vs {_f(s.fixed.get('avg_r'), 0):+.2f}R"),
             ("T1-first hit", win),
             ("Size", f"{size['qty']:,.4g} ({cur} {size['cost']:,.0f}, risk {size['risk']:,.0f})"
              if size["qty"] > 0 else "—")]
    tf = " ".join(f"{n} {'▲' if v > 0 else '▼' if v < 0 else '–'}" for n, v in s.tf)
    head = " · ".join(x for x in (s.cls, s.setup or "no active setup", tf,
                                  f"RS top {100 - s.rs_pct:.0f}%" if np.isfinite(s.rs_pct) else "") if x)
    warn = "".join(f'<i class="w">⚠ {w}</i>' for w, _ in s.penalties[:3])
    notes = "".join(f'<i class="w">ⓘ {n}</i>' for n in (s.notes + (extra or []))[:3])
    notes += f'<i>⛑ {s.exit_rule}</i>' if s.exit_rule else ""
    if s.key in ("breakout", "trend50"):
        notes += (f'<i class="w">🔍 Fake-out watch: a daily close back under the breakout level in the next '
                  f'{fakeout.FAIL_DAYS} days is the warning sign (only {fakeout.STATS["fell_back_win"]}% of those '
                  'ended in profit).</i>')
    info = "".join(f'<i class="{"" if ok else "w"}">ⓘ {n}: {det}</i>' for n, ok, det in s.checks[:3])
    return (f'<div class="mz-ts {tone}"><div class="mz-ts-h"><div><b>{s.symbol}</b><span>{head}</span></div>'
            f'<div class="mz-ts-q g{g.replace("+", "p")}"><em>{g}</em><b>{s.conviction:.0f}</b></div></div>'
            f'<div class="mz-ts-s"><span class="mz-pill {tone}">{s.verdict}</span><small>'
            f'Last close {px(s.price)} ({_f(s.chg, 0):+.2f}%) · market {s.regime_label.lower()}</small></div>'
            f'<div class="mz-ts-g">' + "".join(f"<div><span>{a}</span><b>{v}</b></div>" for a, v in stats) + "</div>"
            f'<div class="mz-ts-w">{_gate_html(s.gates)}{info}{warn}{notes}</div></div>')


# ------------------------------------------------------------------------------------------------------
# Sections
# ------------------------------------------------------------------------------------------------------
def regime_strip(d: edge.Desk, show_us: bool) -> None:
    import dashboard as dsh
    chips = []
    for cls, r in sorted(d.regimes.items()):
        kind = {"RISK-ON": "live", "NEUTRAL": "neutral", "RISK-OFF": "unavailable"}.get(r["label"], "neutral")
        chips.append(dsh.badge(f"{cls}: {r['label']} · {r.get('why', '')}", kind))
    if show_us:
        us = markets.us_session()
        chips.append(dsh.badge(f"US market {us['state']} · {us['et']}", "live" if us["open"] else "delayed"))
    if chips:
        st.markdown(" ".join(chips), unsafe_allow_html=True)


def track_record(ctx) -> None:
    df = journal.frame()
    sm = journal.summary(df)
    st.markdown("**Live track record** (signals this app actually showed, graded afterwards)")
    c = st.columns(5)
    c[0].metric("Recorded", sm["total"])
    c[1].metric("Still open", sm["open"])
    c[2].metric("Closed", sm["closed"])
    c[3].metric("Hit T1 first", f"{sm['hit']:.0f}%" if np.isfinite(sm["hit"]) else "—")
    c[4].metric("Average result", f"{sm['avg_r']:+.2f} R" if np.isfinite(sm["avg_r"]) else "—")
    if st.button("↻ Grade open signals now", key="mz_ps_resolve"):
        with st.spinner("Checking prices since each signal…"):
            n = journal.resolve(_fetch_daily)
        st.toast(f"{n} signal{'s' if n != 1 else ''} updated")
    sc = journal.scorecard(df, by=("market", "cls", "verdict"))
    if not sc.empty:
        st.dataframe(sc, hide_index=True, width="stretch", column_config={
            "hit_pct": st.column_config.NumberColumn("Hit %", format="%.0f"),
            "avg_r": st.column_config.NumberColumn("Avg R", format="%+.2f"),
            "total_r": st.column_config.NumberColumn("Total R", format="%+.1f"),
            "profit_factor": st.column_config.NumberColumn("Profit factor", format="%.2f")})
        by_grade = journal.scorecard(df, by=("grade",))
        if not by_grade.empty:
            st.caption("By grade: if A/A+ don't beat C/D over time, conviction isn't adding anything here.")
            st.dataframe(by_grade, hide_index=True, width="stretch")
    elif sm["total"]:
        st.caption("Signals are recorded; results appear once their entry, stop or target has been reached.")
    else:
        st.caption("Nothing recorded yet. Signals are written down automatically after each scan.")
    if len(df):
        st.download_button("⬇ Journal (CSV)", df.to_csv(index=False).encode(), "mizan_signal_journal.csv",
                           "text/csv", key="mz_ps_jcsv")
    st.caption(f"Under {journal.MIN_JUDGE} closed signals a hit rate means little. Saved in mizan_data/signals.json.")


def movers_section(ctx) -> None:
    st.markdown("**High movers: the biggest real daily moves after costs**")
    mp = st.number_input("Max price (0 = any)", 0.0, 1000.0, 0.0, 0.1, key="mz_ps_mvmax",
                         help="Optional. A low price does NOT mean more profit: see the note below.")
    try:
        mv = markets.movers(data.crypto_tickers_mini(), data.binance_catalog(), max_price=mp or None,
                            classes=markets.CLASSES, k=30)
    except Exception as e:
        st.caption(f"Binance prices unavailable ({type(e).__name__}).")
        return
    if mv.empty:
        st.caption("No pair passes the volume and tick filters right now.")
        return
    t = mv.reset_index()
    st.dataframe(t[["symbol", "cls", "price", "chg24", "range_pct", "cost_pct", "usable_pct", "tick_pct", "volume"]],
                 hide_index=True, width="stretch", column_config={
                     "cls": "Class", "price": st.column_config.NumberColumn("Price", format="%.6g"),
                     "chg24": st.column_config.NumberColumn("24h %", format="%+.2f"),
                     "range_pct": st.column_config.NumberColumn("Day range %", format="%.1f"),
                     "cost_pct": st.column_config.NumberColumn("Round trip cost %", format="%.2f"),
                     "usable_pct": st.column_config.NumberColumn("Usable move %", format="%.1f"),
                     "tick_pct": st.column_config.NumberColumn("1 tick %", format="%.3f"),
                     "volume": st.column_config.NumberColumn("24h volume USDT", format="%,.0f")})
    st.caption(markets.profit_example(100, 5, 0.001, 60000) + " A cheap coin is only better if it moves MORE %, "
               "and one price tick on a very cheap coin can eat the whole move: pairs with a tick above "
               f"{markets.MAX_TICK_PCT}% are left out. Big movers fall as fast as they rise: use the stop.")


def psx_section(ctx, d: edge.Desk) -> None:
    import dashboard as dsh
    import setups
    T = ctx.T
    st.markdown("**Sector rotation** (strength vs the market, and whether it is rising)")
    rot = rotation(ctx, d)
    if rot.empty:
        st.caption("Needs the scan to finish first (it reads the same price history).")
    else:
        colors = {"LEADING": T.get("BUY", "#22c55e"), "IMPROVING": T.get("C1", "#38bdf8"),
                  "WEAKENING": T.get("WAIT", "#f59e0b"), "LAGGING": T.get("SELL", "#ef4444")}
        fig = go.Figure()
        for q, g in rot.groupby("quadrant"):
            fig.add_trace(go.Scatter(x=g.rs, y=g.momentum, mode="markers+text", text=g.sector.str[:18],
                                     textposition="top center", name=q,
                                     marker=dict(size=8 + g.members.clip(upper=12) * 1.5, color=colors.get(q)),
                                     hovertemplate="%{text}<br>strength %{x:.1f}<br>momentum %{y:.1f}<extra></extra>"))
        fig.add_hline(y=100, line_dash="dot", opacity=.4)
        fig.add_vline(x=100, line_dash="dot", opacity=.4)
        dsh._layout(fig, T, 380)
        fig.update_xaxes(title="Strength vs market (100 = in line)")
        fig.update_yaxes(title="Momentum of strength (100 = flat)")
        st.plotly_chart(fig, width="stretch", key="mz_ps_rrg")
        st.dataframe(rot, hide_index=True, width="stretch", column_config={
            "rs": st.column_config.NumberColumn("Strength", format="%.1f"),
            "momentum": st.column_config.NumberColumn("Momentum", format="%.1f"),
            "ret_20": st.column_config.NumberColumn("20-day %", format="%+.1f")})
    st.markdown("**Live board: volume shockers and price locks**")
    try:
        scan = psx_pro.board_scan(data.psx_board(), data.psx_screener(), setups.session_fraction("psx"))
    except Exception as e:
        st.caption(f"PSX trading board unavailable ({type(e).__name__}).")
        return
    a, b = st.columns(2)
    sh = psx_pro.shockers(scan)
    cols = {"price": st.column_config.NumberColumn("Price", format="%.2f"),
            "chg_pct": st.column_config.NumberColumn("Chg %", format="%+.2f"),
            "rel_vol": st.column_config.NumberColumn("Vol × normal", format="%.1f"),
            "value": st.column_config.NumberColumn("Value PKR", format="%,.0f")}
    with a:
        st.caption(f"Volume shockers (≥ {psx_pro.SHOCK_X}× the 30-day average, pace-adjusted)")
        if sh.empty:
            st.caption("None right now.")
        else:
            st.dataframe(sh.reset_index()[["symbol", "price", "chg_pct", "rel_vol", "value"]], hide_index=True,
                         width="stretch", column_config=cols)
    with b:
        lk = psx_pro.locks(scan)
        st.caption(f"At or near the price lock ({psx_pro.LOCK_PCT:g}% or Rs {psx_pro.LOCK_MIN_RS:g})")
        if lk.empty:
            st.caption("None right now.")
        else:
            t = lk.reset_index()
            t["flag"] = [", ".join(x for x in f if "LOCK" in x) for f in t["flags"]]
            st.dataframe(t[["symbol", "price", "chg_pct", "flag"]], hide_index=True, width="stretch",
                         column_config=cols)
    st.caption("Upper-locked stocks rarely fill new buy orders and often gap at the next open; lower-locked "
               "stocks can't be sold. Shockers are attention, not direction: check the Pro signal first.")


def _advice_for(ctx, p: dict) -> dict:
    mk = ctx.mkt.key
    bars = data.open_trade_bars(mk, p["symbol"], p["opened"] or pd.Timestamp.utcnow())
    daily = ctx.fetch(p["symbol"])
    atr = manage.daily_atr(daily)
    a = manage.advise(p["entry"], p["stop"], p["t1"], bars, atr, p.get("half", False), ctx.mkt.cost_per_side,
                      pump_window=24 if mk == "crypto" else 1, mode=p.get("exit", "protect"))
    w = fakeout.trade_warning(daily, p.get("opened"), p["entry"])
    if w:
        a["actions"] = [w] + a["actions"]
        if a["urgency"] == "hold":
            a.update(urgency="update", state="WARNING")
    return a


def manage_section(ctx) -> None:
    default_exit = edge.EXIT_OF[edge.SYSTEM.get(ctx.mkt.key, "gates")]
    st.markdown("**Open trades: what to do now** · " + (
        "trend ride: no target, break-even after +1.5R, trail 3 ATR under the highest close (back-tested best)"
        if default_exit == "trend" else "protect profit: half at T1, break-even, profit lock, trailing, pump rule"))
    default_exit = edge.EXIT_OF[edge.SYSTEM.get(ctx.mkt.key, "gates")]
    pos = manage.open_positions(portfolio.load(), journal.frame(), ctx.mkt.key, default_exit)
    if pos:
        rows = []
        for p in pos[:25]:
            try:
                a = _advice_for(ctx, p)
            except Exception as e:
                a = dict(state="NO DATA", price=np.nan, gain_pct=np.nan, best_pct=np.nan, new_stop=p["stop"],
                         actions=[f"prices unavailable ({type(e).__name__})"])
            rows.append(dict(symbol=p["symbol"], source=p["source"], entry=p["entry"], stop=p["stop"], t1=p["t1"],
                             price=a["price"], now_pct=a["gain_pct"], best_pct=a["best_pct"], action=a["state"],
                             new_stop=a["new_stop"], what_to_do=" ".join(a["actions"])))
        t = pd.DataFrame(rows)
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "now_pct": st.column_config.NumberColumn("Now %", format="%+.1f"),
            "best_pct": st.column_config.NumberColumn("Best %", format="%+.1f"),
            "price": st.column_config.NumberColumn("Price", format="%.6g"),
            "new_stop": st.column_config.NumberColumn("New stop", format="%.6g"),
            "what_to_do": st.column_config.TextColumn("What to do", width="large")})
    else:
        st.caption("No open trades in the Portfolio tab or the signal journal for this market.")
    with st.form("mz_ps_manual"):
        st.caption("Check any trade you're in:")
        c = st.columns(5)
        sym = c[0].text_input("Symbol", "PORTAL" if ctx.is_crypto else "")
        entry = c[1].number_input("Entry", 0.0, None, 0.0, format="%.8f", key="mz_ps_m_entry")
        stop = c[2].number_input("Stop", 0.0, None, 0.0, format="%.8f", key="mz_ps_m_stop")
        t1 = c[3].number_input("Target (0 = realistic 1R)", 0.0, None, 0.0, format="%.8f", key="mz_ps_m_t1")
        when = c[4].date_input("Bought on", pd.Timestamp.now().date())
        half = st.checkbox("I already sold half")
        go_ = st.form_submit_button("What should I do now?")
    if go_:
        if not (sym and entry > stop > 0):
            st.warning("Enter a symbol, and an entry above the stop.")
        else:
            p = dict(symbol=data.crypto_base(sym) if ctx.is_crypto else sym.upper().strip(), entry=entry, stop=stop,
                     t1=t1 if t1 > entry else entry + manage.T1_DEFAULT_R * (entry - stop),
                     opened=pd.Timestamp(when), half=half, exit=default_exit)
            try:
                a = _advice_for(ctx, p)
                (st.error if a["urgency"] == "act" else st.warning if a["urgency"] == "update" else st.success)(
                    f"**{a['state']}** · price {a['price']:.6g} ({a['gain_pct']:+.1f}%, best {a['best_pct']:+.1f}%)"
                    f" · stop → {a['new_stop']:.6g}\n\n" + "\n\n".join("• " + x for x in a["actions"]))
            except Exception as e:
                st.error(f"Couldn't get prices for {p['symbol']} ({type(e).__name__}).")
    st.caption("Stops only move up. On Binance, place the new stop as a stop-limit (or OCO with the target) so it "
               "works while you sleep: a pump at 3 am can't wait for you.")


def backtest_section(ctx) -> None:
    """Real-data walk-forward results shipped with the app (backtest.py, BACKTEST.md)."""
    import os
    import dashboard as dsh
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        res = pd.read_csv(os.path.join(here, "backtest_results_binance10.csv"))
        eq = pd.read_csv(os.path.join(here, "backtest_equity_binance10.csv"), parse_dates=["date"]).set_index("date")
    except (OSError, ValueError):
        st.caption("Back-test files missing. Run `python backtest.py` to make them.")
        return
    st.markdown("**Walk-forward back-test on REAL Binance data** (10 biggest coins, daily 2018-2026 + hourly "
                "2022-2026, fees, slippage, 1% risk per trade, max 5 positions). Rules were chosen on 2018-2023 "
                "(TRAIN) and judged on 2024-2026 (TEST), which they never saw.")
    t = res[["policy", "period", "trades", "win_pct", "avg_r", "cagr_pct", "max_dd_pct", "sharpe"]]
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "win_pct": st.column_config.NumberColumn("Win %", format="%.0f"),
        "avg_r": st.column_config.NumberColumn("Avg R", format="%+.2f"),
        "cagr_pct": st.column_config.NumberColumn("Per year %", format="%+.1f"),
        "max_dd_pct": st.column_config.NumberColumn("Worst drop %", format="%.1f"),
        "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f")})
    fig = go.Figure()
    for col in eq.columns:
        fig.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, mode="lines"))
    fig.add_vline(x=pd.Timestamp("2024-01-01").timestamp() * 1000, line_dash="dot", opacity=.5)
    dsh._layout(fig, ctx.T, 320)
    fig.update_yaxes(type="log", title="Account (start 10,000, log scale)")
    st.plotly_chart(fig, width="stretch", key="mz_ps_bt")
    st.caption("Honest reading: the v4.5 trend system lost little in the bad years (2022: −4% vs −70% buy & hold; "
               "2025-26 flat vs −22% and −50%) but trails far behind in boom years (2024: +8% vs +100%). Buy & hold "
               "of these 10 coins looks better than reality because they are TODAY's top coins, chosen with "
               "hindsight. Small and low-priced coins were not in the test. Check your own list: "
               "`python backtest.py --market crypto --list BINANCE_ALL --max 60` (or `--market psx`).")


def breakout_section(ctx) -> None:
    """🔍 Breakout check: real breakout or fake-out? (fakeout.py)"""
    st.markdown("**Is this breakout real?** Checks the latest close above the 20-day / 50-day high: how it closed, "
                "and whether price has closed back inside the old range (the fake-out sign).")
    c = st.columns([2, 1])
    default = "ANL" if not ctx.is_crypto else "PORTAL"
    sym = c[0].text_input("Symbol", default, key="mz_ps_bo_sym").strip().upper()
    go_ = c[1].button("Check breakout", key="mz_ps_bo_go")
    if not (go_ and sym):
        st.caption(f"On real data (572 breakouts, 10 big coins 2018-2026): a close back below the level within "
                   f"{fakeout.FAIL_DAYS} days → only {fakeout.STATS['fell_back_win']}% ended in profit; breakouts "
                   f"that held → {fakeout.STATS['held_win']}%.")
        return
    try:
        raw = ctx.fetch(data.crypto_base(sym) if ctx.is_crypto else sym)
    except Exception as e:
        st.error(f"No price history for {sym} ({type(e).__name__}).")
        return
    scr = data.psx_screener() if not ctx.is_crypto else pd.DataFrame()
    row = scr.loc[sym].to_dict() if len(scr) and sym in scr.index else None
    res = fakeout.check(raw, "crypto" if ctx.is_crypto else "psx", row)
    tone = {"FAILED": st.error, "LOST": st.warning, "HOLDING": st.success, "RETEST HELD": st.success}.get(
        res["status"], st.info)
    tone(f"**{sym}: {res['status']}**\n\n" + "\n\n".join("• " + n for n in res["notes"]))
    if res["facts"]:
        st.dataframe(pd.DataFrame(res["facts"], columns=["", "Detail"]), hide_index=True, width="stretch")


# ------------------------------------------------------------------------------------------------------
# The view
# ------------------------------------------------------------------------------------------------------
def render(ctx) -> None:
    import dashboard as dsh
    st.markdown("### 🎯 Pro signals")
    if edge.SYSTEM.get(ctx.mkt.key) == "trend":
        st.caption("Crypto · TREND SYSTEM (won the realistic back-test on real Binance data 2018-2026): PRO BUY = "
                   "a trend setup fired · BTC market RISK-ON · liquid. Exit: trend ride, no target. Take the top "
                   "5 by conviction, risk 1% each. Other checks are shown as ⓘ information.")
    else:
        st.caption("PSX · 7 GATES: setup active · tested edge · holds out of sample · market not risk-off · trends "
                   "agree · payoff · liquid. Not yet back-tested on PSX: run `python backtest.py --market psx`.")
    c = st.columns([2.2, 1.6, 1, 1])
    if ctx.is_crypto:
        scope_label = c[0].selectbox("Scan", list(SCOPES_CRYPTO), index=0, key="mz_ps_scope")
        scope = SCOPES_CRYPTO[scope_label][0]
    else:
        scope = "PSX"
        c[0].markdown(f"Scanning **{ctx.uni_name}** (PSX, biggest companies first)")
    show = c[1].segmented_control("Show", SHOW, default=SHOW[1], key="mz_ps_show") or SHOW[1]
    cap = int(c[2].number_input("Max symbols", 10, 600, MAX_SCAN[ctx.mkt.key], 10, key="mz_ps_cap"))
    record = c[3].toggle("Record signals", value=True, key="mz_ps_rec",
                         help="Write every PRO BUY / WATCH to the signal journal and grade it later.")
    d = get_desk(ctx, scope, cap)
    d.on_done = _after_scan(ctx, record)
    if st.button("↻ Rescan now", key="mz_ps_scan", disabled=d.running):
        d.set_items(_items(ctx, scope, cap))
        d.poke()

    @dsh.live_fragment(10)
    def _live():
        with d.lock:
            table, at = d.table.copy(), d.at
        regime_strip(d, ctx.is_crypto and scope in ("BSTOCKS", "EVERYTHING"))
        i, n = d.progress
        state = f"SCANNING {i}/{n}" if d.running else (f"{len(table)} scanned · {dsh.ago(at)}" if at else "WAITING")
        st.markdown(dsh.badge(state, "neutral" if d.running else "live"), unsafe_allow_html=True)
        if d.err:
            st.caption(f":orange[{d.err}]")
        if table.empty:
            st.caption("First scan running: each symbol's history is replayed for all 8 setups (a minute or two)."
                       if d.running or not at else "Nothing could be scanned. Check the data sources.")
            return
        cnt = table.verdict.value_counts()
        st.caption(f"{int(cnt.get('PRO BUY', 0))} PRO BUY · {int(cnt.get('WATCH', 0))} WATCH · "
                   f"{int(cnt.get('NO TRADE', 0))} no trade" + (f" · {len(d.failed)} failed" if d.failed else ""))
        view = table if show == SHOW[2] else table[table.verdict.isin(
            ["PRO BUY"] if show == SHOW[0] else ["PRO BUY", "WATCH"])]
        if view.empty:
            st.info("No symbol passes the gates right now. No signal is a valid answer: waiting is a position.")
        else:
            extra_fn = _psx_extra(ctx, d) if not ctx.is_crypto else (lambda s_: [])
            st.markdown("".join(card(s_, ctx.cur, ctx.account, ctx.risk_pct, extra_fn(s_))
                                for s_ in view._obj.head(8)), unsafe_allow_html=True)
        with st.expander(f"Full table ({len(table)})"):
            t = table.drop(columns=["_obj", "key"])
            t.attrs = {}
            st.dataframe(t, hide_index=True, width="stretch", column_config={
                "conviction": st.column_config.ProgressColumn("Conviction", min_value=0, max_value=100,
                                                              format="%.0f"),
                "win": st.column_config.NumberColumn("Tested hit %", format="%.0f"),
                "avg_r": st.column_config.NumberColumn("Avg R", format="%+.2f"),
                "oos_r": st.column_config.NumberColumn("Out-of-sample R", format="%+.2f"),
                "rs_pct": st.column_config.NumberColumn("RS rank", format="%.0f")})
            st.download_button("⬇ Signals (CSV)", t.to_csv(index=False).encode(), "mizan_pro_signals.csv",
                               "text/csv", key="mz_ps_csv")
    _live()
    with st.expander("🔍 Breakout check: real or fake-out?", expanded=False):
        breakout_section(ctx)
    with st.expander("🛟 Manage my open trades (so a pump doesn't turn into a loss)", expanded=False):
        manage_section(ctx)
    with st.expander("📊 Back-test on real data (how these rules did 2018-2026)", expanded=False):
        backtest_section(ctx)
    with st.expander("📒 Live track record (signal journal)", expanded=False):
        track_record(ctx)
    if ctx.is_crypto:
        with st.expander("⚡ High movers (and why a low price isn't the same as more profit)",
                         expanded=scope == "MOVERS"):
            movers_section(ctx)
    else:
        with st.expander("🏭 PSX pro: sector rotation, volume shockers, price locks", expanded=True):
            psx_section(ctx, d)
    st.caption("How to read it: Conviction ranks signals (not a win chance). 'T1-first hit' is the tested rate "
               "with its 95% range. Out-of-sample = the last 30% of history, which the rest never saw. "
               "Decision support only: size small, always place the stop.")


def rotation(ctx, d: edge.Desk) -> pd.DataFrame:
    """Sector rotation from the price histories the scan already downloaded (no new downloads), memoised per scan."""
    def go():
        frames = {}
        for s_, _ in d.items:
            hit = data._CACHE.get(("psx", s_, ctx.years))
            if hit is not None:
                frames[s_] = hit[1]
        try:
            return psx_pro.sector_rotation(frames, data.psx_sectors(), ctx.bench)
        except Exception:
            return pd.DataFrame()
    return data.memo(("psx_rot", d.key, d.at), go, size=64)


def _psx_extra(ctx, d: edge.Desk):
    scr = data.psx_screener()
    quad = psx_pro.sector_of_quadrant(rotation(ctx, d))
    secs = data.psx_sectors()

    def fn(s: edge.Signal) -> list[str]:
        out = []
        sec = secs.get(s.symbol, "")
        if sec and sec in quad:
            out.append(f"sector {sec}: {quad[sec].lower()}")
        if len(scr) and s.symbol in scr.index:
            out += psx_pro.guard_rails(scr.loc[s.symbol].to_dict())
        return out
    return fn
