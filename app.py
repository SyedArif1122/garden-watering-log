"""Mizan v3: a trading assistant for Shariah-compliant PSX shares and spot crypto.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hmac
from datetime import datetime
import html
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

import alerts
import data
import markets
import candles
import daytrade
import analog
import deepcheck
import discipline
import news
import patterns
import planner
import cycles
import board
import briefing
import calls
import dashboard
import engine
import learn
import scalp
import psx_plotly_charts
import signals
import smc
import verdict
from engine import px

st.set_page_config(page_title="Mizan Trading Intelligence v4", page_icon="⚖️", layout="wide",
                   initial_sidebar_state="expanded")
import ui_state  # noqa: E402

ui_state.keep_widget_state()   # tabs are lazy: keep settings of tabs that aren't drawn this run

# ----------------------------------------------------------------------------
# Self-heal for "TypeError: Failed to fetch dynamically imported module …/Selectbox.js".
# Streamlit downloads each widget's code (Selectbox, Slider, Multiselect…) on first use. Over the
# free trycloudflare tunnel (or while the app restarts) some of those downloads get dropped, and the
# browser then remembers the failure: that widget stays a red box until the page is reloaded.
# This guard watches for that error and reloads the page once it appears (at most 3 times in
# 2 minutes, so it can never loop); if the link is truly down it shows a small notice instead.
# ----------------------------------------------------------------------------
_CHUNK_GUARD_JS = r"""
<script>
(function () {
  var w = window;
  try { if (w.parent && w.parent !== w && w.parent.document) w = w.parent; } catch (e) {}
  if (w.__mizanChunkGuard) return;
  w.__mizanChunkGuard = true;
  var d = w.document;
  var RX = /Failed to fetch dynamically imported module|error loading dynamically imported module|Importing a module script failed|ChunkLoadError|Loading chunk [\w-]+ failed/i;
  var KEY = "mizanChunkReloads", busy = false, timer = null;

  function allowReload() {
    try {
      var now = Date.now();
      var hist = JSON.parse(w.sessionStorage.getItem(KEY) || "[]")
                     .filter(function (t) { return now - t < 120000; });
      if (hist.length >= 3) return false;
      hist.push(now);
      w.sessionStorage.setItem(KEY, JSON.stringify(hist));
    } catch (e) {}
    return true;
  }
  function notice() {
    if (d.getElementById("mizan-chunk-notice")) return;
    var n = d.createElement("div");
    n.id = "mizan-chunk-notice";
    n.textContent = "Connection to the app is unstable, so some controls didn't load. " +
                    "Check the link is still running, then press F5 to reload.";
    n.style.cssText = "position:fixed;bottom:16px;right:16px;z-index:999999;max-width:360px;" +
      "padding:12px 14px;border-radius:8px;background:#2C1216;color:#FCE8EA;" +
      "border:1px solid #EA3943;font:14px/1.4 sans-serif;box-shadow:0 4px 16px rgba(0,0,0,.4)";
    d.body.appendChild(n);
  }
  function heal() {
    if (busy) return;
    busy = true;
    if (!allowReload()) { notice(); return; }
    // short pause: lets a restarting app or a hiccuping tunnel come back before we reload
    w.setTimeout(function () { w.location.reload(); }, 1500);
  }
  function scan() {
    timer = null;
    if (busy || !d.body) return;
    // visible text only: skip script and style tags, so this guard never matches its own source
    var tw = d.createTreeWalker(d.body, 4 /* SHOW_TEXT */, {
      acceptNode: function (n) {
        var p = n.parentNode && n.parentNode.nodeName;
        return (p === "SCRIPT" || p === "STYLE") ? 2 /* REJECT */ : 1 /* ACCEPT */;
      }
    });
    for (var n = tw.nextNode(); n; n = tw.nextNode()) {
      if (n.nodeValue && n.nodeValue.indexOf("mport") !== -1 && RX.test(n.nodeValue)) { heal(); return; }
    }
  }
  new w.MutationObserver(function () {
    if (!timer) timer = w.setTimeout(scan, 400);
  }).observe(d.body, { childList: true, subtree: true });
  w.addEventListener("unhandledrejection", function (e) {
    var r = e && e.reason;
    if (RX.test(String((r && r.message) || r || ""))) heal();
  });
  w.addEventListener("error", function (e) {
    if (RX.test(String((e && e.message) || ""))) heal();
  });
  scan();
})();
</script>
"""
try:
    st.html(_CHUNK_GUARD_JS, unsafe_allow_javascript=True)   # Streamlit 1.51+: runs in the page itself
except TypeError:
    components.html(_CHUNK_GUARD_JS, height=0)                # older Streamlit: iframe reaches the page

# ----------------------------------------------------------------------------
# Design tokens: a light market-portal look (white panels, navy bar, green/red ticks)
# ----------------------------------------------------------------------------
_THEMES = {
    # "Mizan Terminal": a professional trading-terminal look. Chart line colours (C1-C4) are a
    # validated categorical set (colour-blind separation checked) for each surface.
    "light": dict(NAVY="#0B1424", PAGE="#EEF2F7", INK="#FFFFFF", PANEL="#F5F7FA", LINE="#DCE3EC",
                  GRID="#EEF1F5", TEXT="#0F1B2D", MUTED="#5B6B80", BRASS="#B7860B", GOLD="#B7860B",
                  BUY="#0A9F5A", SELL="#D92D3A", WAIT="#B7791F", NEUTRAL="#7D8794",
                  UP_BG="#E3F6EC", DN_BG="#FCE8EA", BAR_BORDER="transparent",
                  C1="#257de0", C2="#f47230", C3="#6a4ce2", C4="#ee7fac"),
    "dark": dict(NAVY="#0A111C", PAGE="#070B12", INK="#0E141F", PANEL="#151D2B", LINE="#1F2A3B",
                 GRID="#162030", TEXT="#E6EDF7", MUTED="#8A97AB", BRASS="#E8B931", GOLD="#E8B931",
                 BUY="#16C784", SELL="#EA3943", WAIT="#F5A524", NEUTRAL="#3A4556",
                 UP_BG="#0D2A1F", DN_BG="#2C1216", BAR_BORDER="#1F2A3B",
                 C1="#338ced", C2="#e76624", C3="#9887ef", C4="#e24d8b"),
}
try:
    THEME_MODE = "light" if st.context.theme.type == "light" else "dark"
except Exception:
    THEME_MODE = "dark"
_T = _THEMES[THEME_MODE]
NAVY, PAGE, INK, PANEL, LINE = _T["NAVY"], _T["PAGE"], _T["INK"], _T["PANEL"], _T["LINE"]
TEXT, MUTED, BRASS = _T["TEXT"], _T["MUTED"], _T["BRASS"]
BUY, SELL, WAIT = _T["BUY"], _T["SELL"], _T["WAIT"]
TONE = {"buy": BUY, "sell": SELL, "wait": WAIT}

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, label, input, textarea, button {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.stApp {{ background:{PAGE}; }}
header[data-testid="stHeader"] {{ background:transparent; }}
h1, h2, h3, h4 {{ font-family:'Inter', system-ui, sans-serif !important; font-weight:600; color:{TEXT}; letter-spacing:-.01em; }}
h3 {{ font-size:1.25rem !important; }}
.block-container {{ padding-top: 1.2rem; max-width: 1320px; }}

/* Top bar */
.topbar {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;
  background:{NAVY}; color:#fff; border:1px solid {_T['BAR_BORDER']}; border-radius:10px; padding:.75rem 1.2rem; margin-bottom:.8rem; }}
.topbar .logo {{ display:flex; align-items:center; gap:.6rem; font-size:1.35rem; font-weight:700; }}
.topbar .logo .mark {{ display:grid; place-items:center; width:34px; height:34px; border-radius:8px;
  background:{BUY}; font-size:1.1rem; }}
.topbar .logo small {{ font-weight:400; font-size:.85rem; color:#B9C6D8; }}
.topbar .mkt {{ display:flex; gap:.5rem; flex-wrap:wrap; font-size:.82rem; }}
.topbar .mkt span {{ background:rgba(255,255,255,.1); border-radius:999px; padding:.2rem .75rem; color:#E3EAF3; }}

/* Ticker */
.ticker {{ overflow:hidden; background:{INK}; border:1px solid {LINE}; border-radius:8px; margin-bottom:.8rem; }}
.ticker .run {{ display:inline-flex; gap:2rem; white-space:nowrap; padding:.5rem 0 .5rem 1rem; animation: tick 60s linear infinite; }}
.ticker:hover .run {{ animation-play-state: paused; }}
.ticker .it {{ font-size:.86rem; font-variant-numeric:tabular-nums; }}
.ticker .it b {{ color:{TEXT}; margin-right:.35rem; }}
@keyframes tick {{ from {{ transform:translateX(0); }} to {{ transform:translateX(-50%); }} }}
@media (prefers-reduced-motion: reduce) {{ .ticker .run {{ animation:none; }} .ticker {{ overflow-x:auto; }} }}

/* Quote header */
.quote {{ display:grid; grid-template-columns: minmax(240px,1.1fr) 2fr; gap:1.4rem; background:{INK};
  border:1px solid {LINE}; border-radius:10px; padding:1.1rem 1.3rem; margin-bottom:1rem; }}
@media (max-width: 900px) {{ .quote {{ grid-template-columns:1fr; }} }}
.q-sym {{ font-size:1.5rem; font-weight:700; color:{TEXT}; display:flex; align-items:center; gap:.5rem; flex-wrap:wrap; }}
.q-tag {{ font-size:.72rem; font-weight:600; border-radius:4px; padding:.1rem .45rem; background:{_T['UP_BG']}; color:{BUY}; }}
.q-tag.sig {{ background:transparent; border:1px solid currentColor; }}
.q-price {{ font-size:2.3rem; font-weight:700; line-height:1.1; margin:.35rem 0 .2rem; font-variant-numeric:tabular-nums; color:{TEXT}; }}
.q-chg {{ display:inline-block; font-size:1rem; font-weight:600; border-radius:6px; padding:.15rem .55rem; margin-left:.4rem; vertical-align:middle; }}
.q-chg.up {{ background:{_T['UP_BG']}; color:{BUY}; }} .q-chg.dn {{ background:{_T['DN_BG']}; color:{SELL}; }} .q-chg.fl {{ background:{PANEL}; color:{MUTED}; }}
.q-stats {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0; border:1px solid {LINE}; border-radius:8px; overflow:hidden; }}
@media (max-width: 600px) {{ .q-stats {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} }}
.q-stats div {{ padding:.55rem .8rem; border-right:1px solid {LINE}; border-bottom:1px solid {LINE}; }}
.q-stats div span {{ display:block; font-size:.76rem; color:{MUTED}; }}
.q-stats div b {{ font-variant-numeric:tabular-nums; font-weight:600; color:{TEXT}; }}
.rng {{ margin-top:.8rem; font-size:.8rem; color:{MUTED}; }}
.rng .bar {{ position:relative; height:6px; border-radius:3px; background:linear-gradient(90deg,{SELL},{WAIT},{BUY}); margin:.3rem 0; opacity:.85; }}
.rng .bar i {{ position:absolute; top:-4px; width:3px; height:14px; background:{TEXT}; border-radius:2px; transform:translateX(-1px); }}
.rng .ends {{ display:flex; justify-content:space-between; font-variant-numeric:tabular-nums; }}

/* Tabs as a portal nav */
.stTabs [role="tablist"] {{ gap:.25rem; background:{INK}; border:1px solid {LINE}; border-radius:10px;
  padding:.3rem .4rem; overflow-x:auto; }}
.stTabs [role="tab"] {{ height:auto; padding:.45rem .7rem !important; margin:0 !important; border-radius:7px;
  color:{MUTED}; background:transparent; white-space:nowrap; cursor:pointer; }}
.stTabs [role="tab"] p {{ font-weight:500; font-size:.92rem; color:inherit; }}
.stTabs [role="tab"]:hover {{ background:{PANEL}; color:{TEXT}; }}
.stTabs [role="tab"][aria-selected="true"] {{ background:{TEXT if THEME_MODE == "dark" else NAVY}; color:{PAGE if THEME_MODE == "dark" else "#fff"}; }}
.stTabs [role="tab"]:focus-visible {{ outline:2px solid {BRASS}; outline-offset:2px; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
.stTabs .stTabs [role="tablist"] {{ background:transparent; border:none; border-bottom:1px solid {LINE};
  border-radius:0; padding:0 0 .2rem; }}
.stTabs .stTabs [role="tab"][aria-selected="true"] {{ background:{PANEL}; color:{TEXT}; box-shadow:inset 0 -2px 0 {BRASS}; }}

/* Cards, metrics, sidebar */
[class*="st-key-card_"] {{ background:{INK}; border-color:{LINE} !important; border-radius:10px; }}
[data-testid="stMetric"] {{ background:{INK}; border:1px solid {LINE}; border-radius:8px; padding:.6rem .8rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric:tabular-nums; font-weight:600; }}
[data-testid="stSidebar"] {{ background:{INK}; border-right:1px solid {LINE}; }}
[data-testid="stSidebar"] h3 {{ font-size:.95rem !important; color:{MUTED}; margin-top:.6rem; }}
[data-testid="stExpander"] details {{ background:{INK}; border-color:{LINE}; border-radius:10px; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:8px; }}

/* Watch tables (Scanner) */
.watch {{ background:{INK}; border:1px solid {LINE}; border-radius:10px; overflow:hidden; }}
.watch h4 {{ margin:0; padding:.6rem .9rem; font-size:.95rem !important; border-bottom:1px solid {LINE}; }}
.watch table {{ width:100%; border-collapse:collapse; font-size:.86rem; font-variant-numeric:tabular-nums; }}
.watch td {{ padding:.42rem .9rem; border-bottom:1px solid {LINE}; }}
.watch tr:last-child td {{ border-bottom:none; }}
.watch td:not(:first-child) {{ text-align:right; }}

/* Existing pieces, restyled */
.brand {{ display:flex; align-items:baseline; gap:.9rem; flex-wrap:wrap; margin-bottom:.2rem; }}
.brand h1 {{ font-size:2rem; margin:0; color:{TEXT}; }}
.brand p {{ color:{MUTED}; margin:0; font-size:1rem; }}
.sigword {{ font-size:2.6rem; font-weight:700; line-height:1; margin:.3rem 0 .6rem; letter-spacing:-.02em; }}
.meta {{ color:{MUTED}; font-size:.9rem; }}
.meter {{ position:relative; height:12px; border-radius:6px; margin:1.1rem 0 .4rem;
  background:linear-gradient(90deg,{SELL} 0%,{SELL} 15%,{LINE} 35%,{LINE} 65%,{BUY} 85%,{BUY} 100%); }}
.meter .pin {{ position:absolute; top:-6px; width:4px; height:24px; background:{TEXT};
  border-radius:2px; box-shadow:0 0 0 3px {INK}; transform:translateX(-2px); }}
.scale {{ display:flex; justify-content:space-between; color:{MUTED}; font-size:.78rem; }}
.reason {{ display:flex; gap:.6rem; padding:.35rem 0; border-bottom:1px solid {LINE}; }}
.reason:last-child {{ border-bottom:none; }}
.dot {{ flex:0 0 auto; width:.6rem; height:.6rem; border-radius:50%; margin-top:.45rem; }}
.status {{ font-size:1.45rem; font-weight:700; margin:.1rem 0 .5rem; }}
.lvl {{ display:flex; justify-content:space-between; gap:1rem; padding:.35rem 0; border-bottom:1px solid {LINE}; }}
.lvl span:last-child {{ font-variant-numeric: tabular-nums; text-align:right; font-weight:600; }}
.check {{ padding:.3rem 0; }}
.small {{ font-size:.85rem; color:{MUTED}; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.75rem; margin:.4rem 0 1rem; }}
.tile {{ background:{INK}; border:1px solid {LINE}; border-radius:8px; padding:.8rem 1rem; }}
.tv {{ font-size:1.4rem; font-weight:700; margin:.15rem 0; font-variant-numeric:tabular-nums; }}
.pil {{ display:grid; grid-template-columns:6.5rem 1fr 3rem; align-items:center; gap:.6rem; padding:.22rem 0; font-size:.88rem; }}
.pil .track {{ position:relative; height:8px; border-radius:4px; background:{PANEL}; border:1px solid {LINE}; }}
.pil .mid {{ position:absolute; left:50%; top:-3px; width:1px; height:14px; background:{MUTED}; }}
.pil .fill {{ position:absolute; top:0; height:6px; border-radius:3px; }}
.pil span:last-child {{ text-align:right; font-variant-numeric:tabular-nums; color:{MUTED}; }}
.defs {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:.2rem 1.6rem; }}
.defs div {{ padding:.55rem 0; border-bottom:1px solid {LINE}; }}
.defs b {{ color:{TEXT}; font-size:.92rem; }}
.defs p {{ margin:.2rem 0 0; color:{MUTED}; font-size:.86rem; line-height:1.5; max-width:62ch; }}
.nrow {{ background:{INK}; border:1px solid {LINE}; border-radius:8px; padding:.7rem .9rem; margin-bottom:.5rem; }}
.nrow a {{ color:{TEXT}; font-weight:600; text-decoration:none; line-height:1.4; }}
.nrow a:hover {{ color:{BRASS}; text-decoration:underline; }}
.nmeta {{ display:flex; flex-wrap:wrap; gap:.4rem; align-items:center; margin-bottom:.3rem; }}
.nmeta .chip {{ margin:0; padding:.05rem .5rem; font-size:.72rem; }}
.chips {{ display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.8rem; }}
.chip {{ border:1px solid {LINE}; background:{PANEL}; border-radius:999px; padding:.15rem .7rem; font-size:.8rem; }}

/* ===================== Mizan Terminal (advanced dashboard) ===================== */
.block-container {{ max-width: 1680px !important; padding-left:1.4rem; padding-right:1.4rem; }}
.topbar {{ background: linear-gradient(120deg, {NAVY} 0%, {_T['PANEL']} 55%, {NAVY} 100%) !important;
  border:1px solid {LINE} !important; box-shadow: 0 8px 30px rgba(0,0,0,.25); }}
.topbar .logo .mark {{ background: linear-gradient(135deg, {_T['GOLD']}, #8a6a12) !important; color:#0A0F18; }}
.topbar .logo {{ color:{"#F5F7FA" if THEME_MODE == "dark" else "#FFFFFF"}; letter-spacing:-.02em; }}
.mz-status {{ display:flex; flex-wrap:wrap; gap:.4rem; margin:.1rem 0 .9rem; }}
.mz-badge {{ display:inline-flex; align-items:center; gap:.35rem; font:600 .7rem/1 'JetBrains Mono', monospace;
  letter-spacing:.02em; padding:.38rem .6rem; border-radius:6px; border:1px solid {LINE}; background:{INK};
  color:{MUTED}; white-space:nowrap; }}
.mz-badge::before {{ content:""; width:7px; height:7px; border-radius:50%; background:{MUTED}; }}
.mz-badge.live {{ color:{TEXT}; }} .mz-badge.live::before {{ background:{BUY}; box-shadow:0 0 0 3px {_T['UP_BG']};
  animation: mzpulse 2s infinite; }}
.mz-badge.delayed::before, .mz-badge.cached::before {{ background:{WAIT}; }}
.mz-badge.closed::before {{ background:{MUTED}; }}
.mz-badge.unavailable {{ opacity:.75; }} .mz-badge.unavailable::before {{ background:{SELL}; }}
.mz-badge.warn {{ color:{SELL}; border-color:{SELL}; }} .mz-badge.warn::before {{ background:{SELL}; }}
.mz-badge.neutral::before {{ background:{_T['GOLD']}; }}
@keyframes mzpulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.35; }} }}
@media (prefers-reduced-motion: reduce) {{ .mz-badge.live::before {{ animation:none; }} }}
.mz-kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(148px,1fr)); gap:.6rem; margin-bottom:.9rem; }}
.mz-kpi {{ position:relative; background:{INK}; border:1px solid {LINE}; border-radius:12px; padding:.75rem .9rem .7rem;
  overflow:hidden; }}
.mz-kpi::after {{ content:""; position:absolute; left:0; top:0; bottom:0; width:3px; background:{_T['GOLD']}; opacity:.8; }}
.mz-kpi.up::after {{ background:{BUY}; }} .mz-kpi.dn::after {{ background:{SELL}; }}
.mz-kpi span {{ display:block; font-size:.7rem; text-transform:uppercase; letter-spacing:.08em; color:{MUTED}; font-weight:600; }}
.mz-kpi b {{ display:block; font:700 1rem/1.3 'JetBrains Mono', monospace; color:{TEXT}; margin:.25rem 0 .1rem;
  font-variant-numeric:tabular-nums; }}
.mz-kpi.up b {{ color:{BUY}; }} .mz-kpi.dn b {{ color:{SELL}; }}
.mz-kpi small {{ font-size:.72rem; color:{MUTED}; }}
.mz-act {{ display:flex; justify-content:space-between; align-items:center; gap:.6rem; padding:.2rem 0 .3rem; }}
.mz-act .mz-sym {{ display:block; font:800 1.45rem/1.1 'Inter'; color:{TEXT}; letter-spacing:-.02em; }}
.mz-act .mz-sub {{ display:block; font-size:.78rem; color:{MUTED}; margin-top:.15rem; }}
.mz-act > b {{ font:800 1.25rem/1 'JetBrains Mono', monospace; padding:.55rem .9rem; border-radius:10px; letter-spacing:.06em; }}
.mz-act.buy > b {{ background:{_T['UP_BG']}; color:{BUY}; border:1px solid {BUY}; }}
.mz-act.sell > b {{ background:{_T['DN_BG']}; color:{SELL}; border:1px solid {SELL}; }}
.mz-act.hold > b {{ background:{PANEL}; color:{_T['C1']}; border:1px solid {_T['C1']}; }}
.mz-act.wait > b {{ background:{PANEL}; color:{WAIT}; border:1px solid {WAIT}; }}
.mz-levels > div {{ display:flex; justify-content:space-between; gap:.8rem; padding:.36rem 0; border-bottom:1px dashed {LINE};
  font-size:.84rem; }}
.mz-levels span {{ color:{MUTED}; }} .mz-levels b {{ font-family:'JetBrains Mono', monospace; font-weight:600; color:{TEXT};
  text-align:right; font-variant-numeric:tabular-nums; }}
.mz-note {{ margin:.6rem 0; padding:.55rem .7rem; border-radius:8px; background:{PANEL}; color:{MUTED}; font-size:.8rem;
  border-left:3px solid {_T['GOLD']}; }}
.mz-checks {{ display:grid; grid-template-columns:1fr 1fr; gap:.25rem .6rem; margin:.3rem 0 .7rem; font-size:.76rem; }}
.mz-checks div {{ display:flex; gap:.4rem; align-items:center; color:{TEXT}; }}
.mz-checks i {{ font-style:normal; display:grid; place-items:center; width:16px; height:16px; border-radius:4px;
  font-size:.65rem; font-weight:800; }}
.mz-checks .pass i {{ background:{_T['UP_BG']}; color:{BUY}; }} .mz-checks .warn i {{ background:{PANEL}; color:{WAIT}; }}
.mz-checks .fail i {{ background:{_T['DN_BG']}; color:{SELL}; }}
.mz-chips {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(118px,1fr)); gap:.4rem; margin-top:.4rem; }}
.mz-chips div {{ background:{PANEL}; border:1px solid {LINE}; border-radius:8px; padding:.4rem .55rem; }}
.mz-chips span {{ display:block; font-size:.66rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; }}
.mz-chips b {{ font:600 .85rem 'JetBrains Mono', monospace; color:{TEXT}; }}
.mz-counts {{ display:grid; grid-template-columns:repeat(4,1fr); gap:.5rem; margin:.5rem 0 .7rem; }}
.mz-counts div {{ background:{INK}; border:1px solid {LINE}; border-radius:10px; padding:.55rem .8rem; display:flex;
  align-items:baseline; gap:.5rem; }}
.mz-counts b {{ font:800 1.5rem 'JetBrains Mono', monospace; }} .mz-counts span {{ color:{MUTED}; font-weight:700;
  letter-spacing:.08em; font-size:.75rem; }}
.mz-counts .buy b {{ color:{BUY}; }} .mz-counts .sell b {{ color:{SELL}; }} .mz-counts .hold b {{ color:{_T['C1']}; }}
.mz-counts .wait b {{ color:{WAIT}; }}
.mz-setup {{ display:grid; grid-template-columns:1.3fr repeat(5,1fr); gap:.4rem; align-items:center; padding:.45rem 0;
  border-bottom:1px solid {LINE}; font:500 .8rem 'JetBrains Mono', monospace; color:{TEXT}; }}
.mz-setup b {{ font-family:'Inter'; font-size:.92rem; }} .mz-setup span {{ display:block; font:500 .66rem 'Inter'; color:{MUTED}; }}
.mz-news {{ padding:.45rem 0; border-bottom:1px solid {LINE}; font-size:.82rem; line-height:1.35; }}
.mz-news i {{ font-style:normal; font-size:.65rem; font-weight:700; text-transform:uppercase; padding:.1rem .35rem;
  border-radius:4px; background:{PANEL}; color:{MUTED}; margin-right:.4rem; }}
.mz-news i.up {{ color:{BUY}; background:{_T['UP_BG']}; }} .mz-news i.dn {{ color:{SELL}; background:{_T['DN_BG']}; }}
.mz-news a {{ color:{TEXT}; text-decoration:none; }} .mz-news a:hover {{ color:{_T['GOLD']}; }}
.mz-news small {{ display:block; color:{MUTED}; font-size:.7rem; margin-top:.15rem; }}
.mz-ticket {{ padding:.7rem .9rem; border-radius:10px; font:500 .92rem 'JetBrains Mono', monospace; margin-bottom:.5rem; }}
.mz-ticket.buy {{ background:{_T['UP_BG']}; border:1px solid {BUY}; color:{TEXT}; }}
.mz-ticket.sell {{ background:{_T['DN_BG']}; border:1px solid {SELL}; color:{TEXT}; }}
.mz-foot {{ margin:1.2rem 0 .4rem; color:{MUTED}; font-size:.75rem; text-align:center; }}
[data-testid="stMetric"] {{ border-radius:10px !important; }}
[data-testid="stMetricValue"] {{ font-family:'JetBrains Mono', monospace; font-size:1.25rem !important; }}
[class*="st-key-card_"] {{ border-radius:14px !important; box-shadow: 0 1px 0 rgba(255,255,255,.02), 0 10px 30px rgba(0,0,0,.18); }}
.stButton > button[kind="primary"] {{ background:{_T['GOLD']}; border-color:{_T['GOLD']}; color:#0A0F18; font-weight:700; }}
.stButton > button[kind="primary"]:hover {{ filter:brightness(1.08); color:#0A0F18; }}
/* v4: live cockpit, pills, multi-timeframe cards */
.mz-live {{ display:flex; justify-content:space-between; align-items:center; gap:.6rem; flex-wrap:wrap;
  padding:.55rem .7rem; margin:.2rem 0 .5rem; border:1px solid {LINE}; border-radius:10px; background:{PANEL}; }}
.mz-live b {{ font:800 1.35rem/1 'JetBrains Mono', monospace; color:{TEXT}; margin-left:.35rem; }}
.mz-live em {{ font:700 .9rem 'JetBrains Mono', monospace; font-style:normal; margin-left:.5rem; }}
.mz-live small {{ display:block; color:{MUTED}; font-size:.72rem; margin-top:.25rem; }}
.mz-dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; background:{BUY};
  box-shadow:0 0 0 3px {_T['UP_BG']}; animation:mzpulse 1.6s infinite; vertical-align:middle; }}
.mz-pill {{ font:700 .68rem/1 'JetBrains Mono', monospace; letter-spacing:.04em; padding:.4rem .55rem; border-radius:6px;
  border:1px solid {LINE}; color:{MUTED}; background:{INK}; white-space:nowrap; }}
.mz-pill.buy {{ color:{BUY}; border-color:{BUY}; background:{_T['UP_BG']}; }}
.mz-pill.sell {{ color:{SELL}; border-color:{SELL}; background:{_T['DN_BG']}; }}
.mz-pill.wait {{ color:{WAIT}; border-color:{WAIT}; }}
.mz-live-src {{ color:{MUTED}; font-size:.68rem; margin:-.2rem 0 .5rem; }}
.mz-track {{ position:relative; height:8px; border-radius:4px; margin:.7rem .2rem .3rem;
  background:linear-gradient(90deg,{SELL} 0%,{_T['NEUTRAL']} 40%,{BUY} 100%); opacity:.9; }}
.mz-track i {{ position:absolute; top:-4px; width:2px; height:16px; background:{TEXT}; opacity:.55; }}
.mz-track i.t {{ background:{BUY}; opacity:.9; }}
.mz-track b {{ position:absolute; top:-6px; width:6px; height:20px; border-radius:3px; background:{TEXT};
  box-shadow:0 0 0 3px {INK}; transform:translateX(-3px); transition:left .6s ease; }}
.mz-track-l {{ display:flex; justify-content:space-between; font:500 .64rem 'JetBrains Mono', monospace; color:{MUTED};
  margin-bottom:.4rem; }}
.mz-tfs {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.5rem; margin:.3rem 0 .4rem; }}
.mz-tf {{ background:{INK}; border:1px solid {LINE}; border-left:4px solid {MUTED}; border-radius:10px; padding:.55rem .75rem; }}
.mz-tf.buy {{ border-left-color:{BUY}; }} .mz-tf.sell {{ border-left-color:{SELL}; }} .mz-tf.wait {{ border-left-color:{WAIT}; }}
.mz-tf span {{ display:block; font-size:.68rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.08em; font-weight:700; }}
.mz-tf b {{ font:800 1.1rem 'JetBrains Mono', monospace; color:{TEXT}; }}
.mz-tf.buy b {{ color:{BUY}; }} .mz-tf.sell b {{ color:{SELL}; }}
.mz-tf small {{ display:block; color:{TEXT}; font-size:.75rem; }}
.mz-tf em {{ display:block; color:{MUTED}; font-size:.68rem; font-style:normal; margin-top:.15rem; }}
/* v5: Top setups (setups.py) */
.mz-breadth {{ display:flex; align-items:center; gap:.55rem; flex-wrap:wrap; margin:.1rem 0 .55rem; }}
.mz-breadth small {{ color:{MUTED}; font:500 .72rem 'JetBrains Mono', monospace; }}
.mz-ts {{ border:1px solid {LINE}; border-left:4px solid {LINE}; border-radius:10px; padding:.6rem .7rem .55rem;
  margin:0 0 .55rem; background:{INK}; }}
.mz-ts.buy {{ border-left-color:{BUY}; }} .mz-ts.wait {{ border-left-color:{WAIT}; }} .mz-ts.sell {{ border-left-color:{SELL}; }}
.mz-ts-h {{ display:flex; justify-content:space-between; align-items:flex-start; gap:.5rem; }}
.mz-ts-h b {{ font:800 1.05rem 'Inter'; color:{TEXT}; letter-spacing:-.01em; }}
.mz-ts-h span {{ display:block; font-size:.7rem; color:{MUTED}; margin-top:.1rem; }}
.mz-ts-q {{ display:flex; align-items:center; gap:.3rem; padding:.2rem .45rem; border-radius:8px; border:1px solid {LINE};
  background:{PANEL}; }}
.mz-ts-q em {{ font:800 .72rem 'JetBrains Mono', monospace; font-style:normal; color:{MUTED}; }}
.mz-ts-q b {{ font:800 1rem 'JetBrains Mono', monospace; }}
.mz-ts-q.gAp, .mz-ts-q.gA {{ border-color:{BUY}; }} .mz-ts-q.gAp b, .mz-ts-q.gA b, .mz-ts-q.gAp em, .mz-ts-q.gA em {{ color:{BUY}; }}
.mz-ts-q.gB {{ border-color:{_T['GOLD']}; }} .mz-ts-q.gB b {{ color:{_T['GOLD']}; }}
.mz-ts-q.gC b, .mz-ts-q.gD b {{ color:{WAIT}; }}
.mz-ts-s {{ display:flex; align-items:center; gap:.5rem; flex-wrap:wrap; margin:.45rem 0 .1rem; }}
.mz-ts-s small {{ color:{MUTED}; font-size:.72rem; }} .mz-ts-s small b {{ color:{TEXT}; font-family:'JetBrains Mono', monospace; }}
.mz-ts-s em {{ font-style:normal; font-family:'JetBrains Mono', monospace; font-weight:700; }}
.mz-ts-s em.up {{ color:{BUY}; }} .mz-ts-s em.dn {{ color:{SELL}; }}
.mz-ts .mz-track {{ margin:.65rem .2rem .25rem; }}
.mz-ts-g {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(64px,1fr)); gap:.3rem; margin:.2rem 0 .35rem; }}
.mz-ts-g div {{ background:{PANEL}; border-radius:6px; padding:.3rem .45rem; }}
.mz-ts-g span {{ display:block; font-size:.6rem; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; }}
.mz-ts-g b {{ font:600 .76rem 'JetBrains Mono', monospace; color:{TEXT}; }}
.mz-ts-w {{ display:flex; flex-wrap:wrap; gap:.3rem; }}
.mz-ts-w i {{ font-style:normal; font-size:.66rem; padding:.12rem .4rem; border-radius:4px; background:{_T['UP_BG']};
  color:{BUY}; }}
.mz-ts-w i.w {{ background:{PANEL}; color:{WAIT}; border:1px solid {WAIT}; }}
.mz-qbar {{ margin:.3rem 0 .4rem; }}
.mz-qbar div {{ display:grid; grid-template-columns:62px 1fr 52px; align-items:center; gap:.45rem; font-size:.7rem;
  color:{MUTED}; padding:.1rem 0; }}
.mz-qbar i {{ display:block; height:6px; border-radius:3px; background:{PANEL}; overflow:hidden; }}
.mz-qbar u {{ display:block; height:100%; background:{_T['GOLD']}; text-decoration:none; }}
.mz-qbar b {{ font:600 .68rem 'JetBrains Mono', monospace; color:{TEXT}; text-align:right; }}
.mz-checks.one {{ grid-template-columns:1fr; }}
.mz-checks small {{ color:{MUTED}; margin-left:auto; font-size:.68rem; }}
</style>
""",
    unsafe_allow_html=True,
)

# Bordered containers get a key ("card_N"), which Streamlit adds as a CSS class, so they can be
# styled as white cards. The wrapper is rebuilt on every rerun around the original function.
_ORIG_CONTAINER = getattr(st, "_mizan_orig_container", st.container)
st._mizan_orig_container = _ORIG_CONTAINER
_card_count = [0]


def _card_container(*args, **kwargs):
    if kwargs.get("border") and "key" not in kwargs:
        _card_count[0] += 1
        kwargs["key"] = f"card_{_card_count[0]}"
    return _ORIG_CONTAINER(*args, **kwargs)


st.container = _card_container

LANGS = ["English", "Roman Urdu", "Urdu"]
MARKETS = {"PSX Shariah shares": engine.PSX, "Crypto (spot)": engine.CRYPTO}


def env(name: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        try:
            val = st.secrets.get(name, "")
        except Exception:
            val = ""
    return val or ""


# ----------------------------------------------------------------------------
# Optional access PIN (set MIZAN_PASSWORD). Use it whenever the app is on a
# public link, otherwise anyone with the link can spend your AI credits.
# ----------------------------------------------------------------------------
PIN = env("MIZAN_PASSWORD")
if PIN and not st.session_state.get("unlocked"):
    st.markdown('<div class="brand"><h1>Mizan</h1><p>Enter your access PIN</p></div>',
                unsafe_allow_html=True)
    tried = st.text_input("Access PIN", type="password")
    if tried and hmac.compare_digest(tried.strip().encode(), PIN.encode()):
        st.session_state["unlocked"] = True
        st.rerun()
    elif tried:
        st.error("That PIN isn't right.")
    st.stop()


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def fetch(mkt: engine.Market, sym: str, years: int) -> pd.DataFrame:
    return data.crypto_history(sym, years) if mkt.key == "crypto" else data.psx_history(sym, years)


def fetch_bench(mkt: engine.Market, years: int) -> pd.DataFrame | None:
    try:
        return data.crypto_benchmark(years) if mkt.key == "crypto" else data.psx_benchmark(years)
    except Exception:
        return None


def data_key(raw: pd.DataFrame | None) -> tuple:
    """Identity of a downloaded frame: changes only when the data is downloaded again."""
    if raw is None or len(raw) == 0:
        return (None,)
    return (id(raw), len(raw), str(raw["date"].iloc[-1]))


def get_analysis(mkt, sym, years, bench):
    """Return (analysed frame, raw frame) or (None, None) after showing the error.

    The analysis is memoised on the downloaded data, so a rerun (any click) doesn't recompute it."""
    try:
        raw = fetch(mkt, sym, years)
    except Exception as e:
        st.error(f"Couldn't download {sym}: {e}. Check the symbol and your connection, then try again.")
        return None, None
    if raw is None or raw.empty:
        st.warning(f"No price history came back for {sym}. Check the symbol spelling.")
        return None, None
    key = ("analyse", mkt.key, sym, years, data_key(raw), data_key(bench))
    return data.memo(key, lambda: engine.analyse(raw, mkt, bench)), raw


def money(x: float, mkt: engine.Market) -> str:
    return f"PKR {x:,.0f}" if mkt.key == "psx" else f"${x:,.2f}"


def too_new_view(d: pd.DataFrame, sym: str) -> None:
    first, last = d.iloc[0], d.iloc[-1]
    st.warning(f"{sym} has only {len(d)} bar{'s' if len(d) != 1 else ''} of history. Signals start "
               f"after {engine.MIN_DAYS}; here's how it has traded since listing.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("First open", px(first.open))
    c2.metric("Last close", px(last.close), f"{(last.close / first.open - 1) * 100:+.1f}% since listing")
    c3.metric("High since listing", px(d.high.max()))
    c4.metric("Low since listing", px(d.low.min()))
    fig = go.Figure(go.Candlestick(x=d.date, open=d.open, high=d.high, low=d.low, close=d.close,
                                   increasing_line_color=BUY, decreasing_line_color=SELL))
    fig.update_layout(height=380, paper_bgcolor=INK, plot_bgcolor=INK, font=dict(color=TEXT),
                      xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10))
    fig.update_xaxes(gridcolor=LINE)
    fig.update_yaxes(gridcolor=LINE)
    st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
# Start the default first screen's downloads (stock lists, market basket, MEBL) all at once, before
# the sidebar asks for them one by one. Runs once per server; later calls reuse the cache.
data.warm_up("psx", "MEBL", 3, True)

with st.sidebar:
    st.caption(f"{'Black' if THEME_MODE == 'dark' else 'White'} theme. To switch: ⋮ menu (top right) → "
               "Settings → Choose app theme.")
    st.markdown("### Market")
    mkt = MARKETS[st.radio("Market", list(MARKETS), label_visibility="collapsed")]
    is_crypto = mkt.key == "crypto"

    if is_crypto:
        c_label = st.radio("Coin list", list(data.CRYPTO_LISTS), index=0, key="crypto_list",
                           help="All Binance spot: every coin trading against USDT on Binance spot with at least "
                                f"USD {data.MIN_CRYPTO_VOLUME / 1e6:g}M a day, most traded first. Stablecoins, "
                                "leveraged tokens, meme coins and lending/interest tokens are left out "
                                "(edit CRYPTO_EXCLUDE in data.py).")
        crypto_key = data.CRYPTO_LISTS[c_label]
        uni_name = data.CRYPTO_LIST_NAMES[crypto_key]
        universe = data.crypto_universe(crypto_key)
        if crypto_key == "BINANCE_ALL" and universe == data.CRYPTO_UNIVERSE:
            st.caption(":orange[Couldn't reach Binance for the full list, so the 20 major coins are used.]")
        elif crypto_key == "BINANCE_ALL":
            st.caption(f"{len(universe)} Binance spot coins.")
        elif crypto_key == "BSTOCKS":
            _us = markets.us_session()
            st.caption(f"{len(universe)} US stocks/ETFs traded on Binance spot as bStocks (ticker + B, e.g. "
                       f"NVDAB = NVIDIA). Not available to US residents. **US market {_us['state']}** "
                       f"({_us['et']}): {_us['note']}")
        elif crypto_key == "GOLD":
            st.caption("Gold tokens on Binance spot: PAXG and XAUT, each = 1 troy ounce of gold, trading 24/7.")
        elif crypto_key == "MOVERS":
            st.caption(f"{len(universe)} coins with the biggest daily % moves after fees and spread. A low price "
                       "alone doesn't mean more profit: the same % move pays the same on any price.")
        elif crypto_key == "EVERYTHING":
            st.caption(f"{len(universe)} pairs: crypto + US stocks + gold.")
        picked = st.selectbox("Choose a coin / stock", universe, index=0,
                              format_func=lambda b_: b_ if markets.classify(b_) == markets.CRYPTO
                              else f"{b_} · {markets.name_of(b_)}")
        typed = data.crypto_base(st.text_input("Or type any coin", placeholder="e.g. DOGE or SOLUSDT").strip())
        st.caption("Spot only. Scholars differ on crypto, so confirm each coin's Shariah status "
                   "with a source you trust. Futures, margin and leverage are left out on purpose.")
    else:
        crypto_key = "MAJOR"
        # B: make the complete PSX universe the default, then let the user filter it.
        uni_label = st.radio("Stock universe", list(data.PSX_UNIVERSES), index=2, key="psx_list")
        uni_name = data.PSX_UNIVERSES[uni_label]
        try:
            universe = data.psx_universe(uni_name)
            # getattr: a server still holding an older data.py in memory must not lose the list over this note
            _li = getattr(data, "psx_list_info", lambda _i: {})(uni_name)
            if _li.get("source") == "saved":
                st.warning(f"PSX can't be reached right now, so this is the {uni_name} list saved on "
                           f"{time.strftime('%d %b %Y, %H:%M', time.localtime(_li.get('saved', 0)))} "
                           f"({len(universe)} symbols). Reason: {_li.get('why', 'unknown')}. "
                           "Prices may also fail to load until PSX answers again.")
        except Exception as e:
            universe = []
            st.error(f"Couldn't load the {uni_name} list from PSX: {e}.")
            st.caption("What to do: open https://dps.psx.com.pk in a browser on THIS machine. If it opens, turn off "
                       "any VPN or HTTPS-scanning antivirus and press Refresh data. If the app runs on Colab or "
                       "another online server, run it on your own computer in Pakistan instead "
                       "(`streamlit run app.py`). You can still type a symbol below, and Crypto is not affected.")

        if uni_name == data.ALL_PSX:
            sh_filter = st.selectbox(
                "Shariah filter",
                ["All PSX stocks", "KMI-listed (Shariah screening)",
                 "Not in KMI list (verify status)"],
                index=0, key="psx_shariah_filter",
                help="KMI All Share membership is used as a screening reference. Not being listed in KMI is not, by itself, a definitive religious ruling.",
            )
            if sh_filter != "All PSX stocks":
                known_shariah = data.shariah_set()
                if not known_shariah:
                    st.warning("KMI list could not be loaded. Showing all stocks because Shariah status cannot be verified right now.")
                elif sh_filter == "KMI-listed (Shariah screening)":
                    universe = [x for x in universe if x in known_shariah]
                elif sh_filter == "Not in KMI list (verify status)":
                    universe = [x for x in universe if x not in known_shariah]
            st.caption("All listed PSX stocks are available. KMI membership is shown as a screening reference; verify the latest status before trading.")
        else:
            st.caption("This universe contains KMI index constituents only.")

        default = universe.index("MEBL") if "MEBL" in universe else 0
        picked = st.selectbox("Search / choose a stock symbol", universe,
                              index=default if universe else None,
                              placeholder="Type a company ticker to search")
        typed = st.text_input("Or enter a PSX symbol", placeholder="e.g. LUCK").strip().upper()
        if typed and universe and typed not in universe:
            st.caption(f"{typed} isn't in the currently filtered universe. You can still enter it, but verify its listing and Shariah status.")
    symbol = typed or picked
    if not is_crypto and symbol:
        _sh = data.shariah_label(symbol)
        st.markdown(f"Shariah status of **{symbol}**: "
                    + {"Shariah": ":green[Shariah-compliant (KMI All Share)]",
                       "Non-Shariah": ":orange[Not listed in KMI All Share — verify Shariah status separately]"}.get(
                           _sh, ":orange[Unknown (couldn't load the KMI list)]"))
    live_on = st.toggle(f"Live price at the top (every {board.LIVE_EVERY} s)", value=True, key="live_top")
    follow_live = st.toggle(
        "Preview today's unfinished candle", value=False, key="follow_live_v418",
        help="Off (recommended): the score and signals use completed daily candles only, so they cannot change "
             "during the day. On: today's still-forming candle is added to the chart and the score as a PREVIEW; "
             "a signal seen in the preview can disappear before the close. Either way the entry, stop and targets "
             "are fixed on the candle the buy signal started on (v4.18) and never follow the live price.")
    st.session_state["follow_live"] = bool(follow_live)

    years = st.select_slider("History to analyse", options=[2, 3, 5], value=3,
                             format_func=lambda y: f"{y} years")
    chart_months = st.select_slider("Chart window", options=[3, 6, 9, 12, 24], value=9,
                                    format_func=lambda m: f"{m} months")
    use_market = st.checkbox(
        "Market filter", value=True,
        help="Compares each symbol with the wider market (Bitcoin for crypto; a basket of the "
             "largest KMI-30 shares for PSX) and blocks Strong buys while that market is in a "
             "downtrend. On PSX the first load takes a little longer.")
    if st.button("Refresh data"):
        data.clear_cache()
        st.rerun()

    st.markdown("### Risk")
    if is_crypto:
        account = st.number_input("Trading capital (USD)", min_value=50, value=1_000, step=100, key="acct_c")
    else:
        account = st.number_input("Trading capital (PKR)", min_value=10_000, value=100_000,
                                  step=10_000, key="acct_p")
    risk_pct = st.slider("Risk per trade (% of capital)", 0.25, 3.0, 0.5, 0.25)
    if not is_crypto:
        st.caption(f"Planned maximum loss per trade: PKR {account * risk_pct / 100:,.0f}")
    max_pos = st.slider("Largest single position (% of capital)", 5, 100, 25, 5)

    st.markdown("### News")
    news_on = st.toggle("Check the news", value=True,
                        help="Fetch recent company, market and economy headlines (Google News, no key "
                             "needed) and add them to Trade readiness.")

    st.markdown("### AI analyst")
    provider = st.radio("AI provider", ["Claude (Anthropic)", "ChatGPT (OpenAI)"], horizontal=True)
    is_openai = provider.startswith("ChatGPT")
    key_name = "OPENAI_API_KEY" if is_openai else "ANTHROPIC_API_KEY"
    saved_key = env(key_name)
    # The saved key is never sent to the browser: it stays on the server.
    typed_key = st.text_input(
        f"{'OpenAI' if is_openai else 'Anthropic'} API key", type="password",
        placeholder="Using the saved key" if saved_key else "Optional",
        help="Optional. Every rule-based signal works without it.")
    api_key = typed_key.strip() or saved_key
    model = st.text_input("Model", value="gpt-4o-mini" if is_openai else "claude-sonnet-5-5",
                          help="If you get a 'model not found' error, enter a current model name.")
    lang = st.selectbox("Reply language", LANGS)

# ----------------------------------------------------------------------------
# Header and analysis
# ----------------------------------------------------------------------------
now_pk = pd.Timestamp.now(tz="Asia/Karachi")
st.markdown(
    '<div class="topbar"><div class="logo"><span class="mark">⚖️</span>Mizan '
    '<small>Shariah stock and crypto signals</small></div><div class="mkt">'
    f'<span>{"Crypto spot, 24/7" if is_crypto else "Pakistan Stock Exchange"}</span>'
    f'<span>{uni_name if is_crypto else ("All PSX stocks" if uni_name == data.ALL_PSX else uni_name)}</span>'
    f'<span>{now_pk:%a %d %b %Y, %H:%M} PKT</span></div></div>',
    unsafe_allow_html=True,
)


def fmt_big(x: float) -> str:
    """Compact volume / value: 1.2K, 3.4M, 5.6B."""
    if x is None or pd.isna(x):
        return "n/a"
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:,.2f}{unit}"
    return f"{x:,.0f}"


def tick_class(v: float) -> tuple[str, str]:
    if v is None or pd.isna(v) or v == 0:
        return "fl", MUTED
    return ("up", BUY) if v > 0 else ("dn", SELL)


# Market-watch ticker: filled from the latest Scanner run for this market.
if "scan" not in st.session_state:                 # page was reloaded: bring back the last scan
    _kept = data.recall_scan()
    if _kept is not None:
        st.session_state["scan"] = _kept
_scan = st.session_state.get("scan")
if _scan and _scan[0][:2] == (mkt.key, uni_name) and not _scan[1].empty:
    _t = _scan[1].assign(traded_value=pd.to_numeric(_scan[1].traded_value, errors="coerce")) \
        .sort_values("traded_value", ascending=False).head(40)
    items = "".join(
        f'<span class="it"><b>{r.symbol}</b>{px(r.close)} '
        f'<span style="color:{tick_class(r.change_pct)[1]}">'
        f'{"▲" if (r.change_pct or 0) > 0 else "▼" if (r.change_pct or 0) < 0 else "■"} '
        f'{(r.change_pct or 0):+.2f}%</span></span>'
        for r in _t.itertuples())
    st.markdown(f'<div class="ticker"><div class="run">{items}{items}</div></div>', unsafe_allow_html=True)

if not symbol:
    st.info("Pick a symbol in the sidebar to start.")
    st.stop()

with st.spinner(f"Downloading {symbol}…"):
    data.warm_up(mkt.key, symbol, years, use_market)   # this symbol and the market basket at the same time
    bench = fetch_bench(mkt, years) if use_market else None
    d, raw = get_analysis(mkt, symbol, years, bench)
if d is None:
    st.stop()
d_closed = d                                  # completed candles only: what the trade plan is locked to (v4.18)
if follow_live:
    # Preview: add today's live candle to the chart and the score. The trade plan below still comes from
    # completed candles only, so entry / stop / targets cannot slide with the price.
    raw_l = data.with_today(raw, data.today_bar(mkt.key, symbol))
    if raw_l is not raw:
        _b = raw_l.attrs["live_bar"]
        d = data.memo(("analyse_live", mkt.key, symbol, years, data_key(raw), data_key(bench),
                       str(_b["date"]), _b["open"], _b["high"], _b["low"], _b["close"], _b["volume"]),
                      lambda: engine.analyse(raw_l, mkt, bench))
        raw = raw_l
if use_market and bench is None:
    st.caption("The market filter couldn't load, so signals are shown without it.")
if len(d) < engine.MIN_DAYS:
    too_new_view(d, symbol)
    st.stop()

pair = raw.attrs.get("pair", symbol)
source = raw.attrs.get("source", "PSX")
snap = engine.snapshot(d)
label, tone = engine.label_for(d.score.iloc[-1])
brk = engine.breakout_view(d)
_dc = d_closed if len(d_closed) >= engine.MIN_DAYS else d
plan = engine.trade_plan(_dc, account, risk_pct, mkt, max_pos)


def _one_answer():
    """v4.19: direction once, from completed daily candles; the entry from the dashboard plan or the SMC setup."""
    tr_ = verdict.trend(_dc)
    an_ = smc.analyse(_dc[["date", "open", "high", "low", "close", "volume"]], symbol, mkt.key, "1d")
    if tr_.state < 0:
        smc.overrule(an_, tr_.why, tr_.turn)
    return verdict.final(_dc, plan, an_, tr_)


try:
    vd = data.memo(("one_answer", mkt.key, symbol, len(_dc), str(_dc.date.iloc[-1]), float(_dc.close.iloc[-1]),
                    smc.STRICT, plan.status, plan.signal_date, plan.grade, float(plan.entry)), _one_answer) \
        if verdict.ENABLED else None
except Exception:
    vd = None
if vd is not None and vd.action == "AVOID" and plan.grade != "No trade":
    plan = engine.replace(plan, grade="No trade",
                          grade_why=[f"daily trend is down: {vd.trend.why}"] + list(plan.grade_why))
_akey = ("an", mkt.key, symbol, years, data_key(raw), data_key(bench))   # memo key for this symbol's data
last = d.iloc[-1]
risk_atr = (plan.entry - plan.stop) / last.atr if last.atr and last.atr > 0 else 2.0


def _heavy():
    """Backtest and history checks: the slow part. Memoised, so it runs once per data download."""
    t_, b_, e_ = engine.backtest(d, mkt)
    odds_ = daytrade.target_odds(d, d.score >= engine.BUY, risk_atr, 1.5, plan.time_stop_bars, mkt.cost_per_side)
    pt_ = deepcheck.plan_trades(d, risk_atr, plan.time_stop_bars, mkt.cost_per_side)
    sim_ = deepcheck.similar_days(d, mkt.cost_per_side)
    vz_ = deepcheck.volume_zones(d, plan.stop, bars=mkt.bars_per_year)
    return dict(trades=t_, bt=b_, equity=e_, odds=odds_, ptrades=pt_, sim=sim_, vz=vz_,
                edge=deepcheck.recent_edge(pt_, d), dd=daytrade.add_short_term(d))


_hv = data.memo(_akey + ("heavy", round(float(risk_atr), 6), plan.time_stop_bars, float(plan.stop)), _heavy)
trades, bt, equity = _hv["trades"], _hv["bt"], _hv["equity"]
dd = _hv["dd"]
swing_odds = _hv["odds"]
mgr = alerts.manager(data.live_price)
sched = briefing.scheduler(lambda: mgr.channels)
ptrades, sim, vz, edge = _hv["ptrades"], _hv["sim"], _hv["vz"], _hv["edge"]


@st.fragment(run_every=board.LIVE_EVERY)
def live_price_strip(market_key: str, sym: str, ref_close: float, zone: tuple, stop: float, tgt: float,
                     on: bool) -> None:
    """Live price of the chosen symbol at the top of the page, refreshed every 15 seconds."""
    if not on:
        return
    store = st.session_state.setdefault("top_live", {})
    rec = store.get((market_key, sym))
    open_ = board.market_open(market_key)
    wait_s = board.LIVE_EVERY if open_ else board.LIVE_EVERY_CLOSED
    if rec is None or time.time() - rec["t"] >= wait_s - 1:
        try:
            lv = data.live_price(market_key, sym, board.session_start(market_key))
        except Exception as e:
            lv = dict(error=f"{type(e).__name__}")
        rec = store[(market_key, sym)] = dict(t=time.time(), lv=lv)
    lv = rec["lv"]
    if "error" in lv or not np.isfinite(lv.get("price", np.nan)):
        st.caption(f"Live price for {sym} unavailable right now ({lv.get('error', 'no data')}). Retrying.")
        return
    now_, hi_, lo_ = lv["price"], lv.get("high", lv["price"]), lv.get("low", lv["price"])
    chg = (now_ / ref_close - 1) * 100 if ref_close else np.nan
    col = BUY if chg > 0 else SELL if chg < 0 else MUTED
    if np.isfinite(stop) and now_ <= stop:
        where, wc = f"below the stop {px(stop)}", SELL
    elif np.isfinite(tgt) and now_ >= tgt:
        where, wc = f"at or above Target 1 {px(tgt)}", BUY
    elif zone[0] <= now_ <= zone[1]:
        where, wc = f"inside the buy zone {px(zone[0])}–{px(zone[1])}", BUY
    elif now_ > zone[1]:
        where, wc = f"{(now_ / zone[1] - 1) * 100:.1f}% above the buy zone", WAIT
    else:
        where, wc = f"{(zone[0] / now_ - 1) * 100:.1f}% below the buy zone", WAIT
    t_ = pd.Timestamp(rec["t"], unit="s", tz="UTC").tz_convert("Asia/Karachi")
    st.markdown(
        f'<div class="lvl" style="font-size:1.02rem"><span>🔴 <b>LIVE {sym}</b> '
        f'<b style="font-size:1.25rem">{px(now_)}</b> '
        f'<span style="color:{col};font-weight:600">{chg:+.2f}%</span> · today low {px(lo_)} · high {px(hi_)}'
        f'</span><span style="color:{wc};font-weight:600">{where}</span></div>'
        f'<div class="small" style="color:{MUTED}">Updated {t_:%H:%M:%S} PKT · '
        + ("refreshes every 15 s" if open_ else "PSX closed (Mon–Fri 09:30–15:30 PKT): last price, checked every 5 min")
        + f' · {lv.get("source", "")}</div>', unsafe_allow_html=True)


live_price_strip(mkt.key, symbol, float(raw.attrs.get("prev_close", last.close)), (float(plan.entry_zone[0]), float(plan.entry_zone[1])),
                 float(plan.stop), float(plan.target1), live_on)


def fetch_news(market_key: str, sym: str) -> dict:
    """Company, market and economy headlines, cached for 15 minutes (failures for 5)."""
    def go():
        from concurrent.futures import ThreadPoolExecutor
        name, sector = (sym, "") if market_key == "crypto" else news.psx_company(sym)
        qs = news.queries(market_key, sym, name)
        with ThreadPoolExecutor(3) as ex:
            res = dict(zip(qs, ex.map(lambda q: news.search(q), qs.values())))
        return dict(name=name, sector=sector, queries=qs, results=res, at=time.time())
    key = ("news", market_key, sym)
    out = data.background(key, 900, go, wait=2.5)
    if out is None:                          # still downloading in the background: show the rest now
        return dict(name=sym, sector="", queries={}, results={}, at=time.time(), loading=True)
    if not any(items for items, _ in out["results"].values()) and time.time() - out["at"] > 300:
        data._CACHE.pop(key, None)            # retry a failed fetch after 5 minutes
        out = data.cached(key, 900, go)
    return out


news_raw, news_tbl, news_mood, news_checks = None, {}, {}, []
if news_on:
    try:
        news_raw = fetch_news(mkt.key, symbol)
        ov = st.session_state.setdefault("news_ai", {})
        for part, (items, _) in news_raw["results"].items():
            news_tbl[part] = news.build(items, d, ov)
            news_mood[part] = news.mood(news_tbl[part])
        if any(not t.empty for t in news_tbl.values()):
            news_checks = news.readiness_checks(news_mood["company"], news_mood["market"],
                                                news_mood["economy"], news_tbl["company"], is_crypto)
    except Exception as e:                      # news must never break the signals
        news_raw = dict(error=f"{type(e).__name__}: {e}")
piv, live_pats, sr_levels = data.memo(
    _akey + ("patterns",), lambda: (lambda p_: (p_, patterns.detect(d, piv=p_), patterns.levels(d, p_)))(
        patterns.pivots(d)))
ready = deepcheck.readiness(d, plan, swing_odds, sim, vz, edge, snap,
                            news_checks + patterns.readiness_check(live_pats, plan.stop))

# ----------------------------------------------------------------------------
# Quote header (price, change, day stats, ranges)
# ----------------------------------------------------------------------------
_prev = d.close.iloc[-2] if len(d) > 1 else last.open
_chg = last.close - _prev
_chg_pct = _chg / _prev * 100 if _prev else 0
_cls, _ = tick_class(_chg)
_yr = d[d.date >= d.date.max() - pd.DateOffset(years=1)]
_hi52, _lo52 = _yr.high.max(), _yr.low.min()


def _range(lo: float, hi: float, v: float, title: str) -> str:
    pos = 50 if hi == lo else max(0, min(100, (v - lo) / (hi - lo) * 100))
    return (f'<div class="rng">{title}<div class="bar"><i style="left:{pos:.1f}%"></i></div>'
            f'<div class="ends"><span>{px(lo)}</span><span>{px(hi)}</span></div></div>')


_stats = [("Open", px(last.open)), ("High", px(last.high)), ("Low", px(last.low)),
          ("Prev. close", px(_prev)), ("Volume", fmt_big(last.volume)),
          ("Value traded", fmt_big(snap["traded_value"])), ("52-week high", px(_hi52)),
          ("52-week low", px(_lo52))]
st.markdown(
    f'<div class="quote"><div>'
    f'<div class="q-sym">{pair}<span class="q-tag">{"Spot" if is_crypto else "Shariah"}</span>'
    f'<span class="q-tag sig" style="color:{TONE[tone]}">{label}</span>'
    f'<span class="q-tag sig" style="color:{TONE[ready.tone]}">{ready.verdict}</span></div>'
    f'<div class="q-price">{px(last.close)}<span class="q-chg {_cls}">'
    f'{"▲" if _chg > 0 else "▼" if _chg < 0 else "■"} {abs(_chg):,.2f} ({_chg_pct:+.2f}%)</span></div>'
    f'<div class="small">{mkt.currency}, close of {snap["date"]}. Data: {source}</div>'
    + _range(last.low, last.high, last.close, "Day range")
    + _range(_lo52, _hi52, last.close, "52-week range")
    + '</div><div><div class="q-stats">'
    + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in _stats)
    + f'</div><div class="small" style="margin-top:.7rem">Signal score <b style="color:{TONE[tone]}">'
      f'{snap["score"]:+.1f}</b> of ±10. RSI {snap["rsi"] or 0:.0f}, '
      f'volume {snap["rel_volume"] or 0:.2f}× its 20-day average, breakout status: {brk.status.lower()}.</div>'
    '</div></div>',
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Zoom for candlestick charts (made for phones: big buttons, pinch, drag)
# ----------------------------------------------------------------------------
ZOOMS = {"1W": 7, "1M": 31, "3M": 92, "6M": 183, "1Y": 366, "2Y": 731, "All": None}
ZOOM_OUT, ZOOM_IN = "−", "+"
CHART_CFG = {"displaylogo": False, "scrollZoom": True, "displayModeBar": True,
             "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"]}


def zoom_control(key: str, default: str = "3M") -> str:
    """A row of buttons: − (zoom out), periods, + (zoom in). Returns the chosen period."""
    state, wkey = f"{key}_zoom", f"{key}_zoom_w"
    labels = list(ZOOMS)
    if state not in st.session_state or st.session_state[state] not in ZOOMS:
        st.session_state[state] = default if default in ZOOMS else "3M"

    def changed():
        v, cur = st.session_state.get(wkey), st.session_state[state]
        i = labels.index(cur)
        if v == ZOOM_OUT:
            cur = labels[min(i + 1, len(labels) - 1)]
        elif v == ZOOM_IN:
            cur = labels[max(i - 1, 0)]
        elif v in ZOOMS:
            cur = v
        st.session_state[state] = cur
        st.session_state[wkey] = cur

    if wkey not in st.session_state:
        st.session_state[wkey] = st.session_state[state]
    st.segmented_control("Zoom (− out, + in; on the chart: pinch or drag)", [ZOOM_OUT] + labels + [ZOOM_IN],
                         key=wkey, on_change=changed)
    return st.session_state[state]


def zoom_for(days: float) -> str:
    """The smallest zoom period that shows `days` of history."""
    for lab, dd_ in ZOOMS.items():
        if dd_ is not None and dd_ >= days:
            return lab
    return "All"


def apply_zoom(fig: go.Figure, frame: pd.DataFrame, label: str, end=None, extra=()) -> go.Figure:
    """Show the chosen period, with the price scale fitted to the candles in view (plus any
    levels listed in `extra` that sit near them). Older candles stay loaded: drag to see them."""
    days = ZOOMS.get(label)
    last_d = frame.date.max()
    start = frame.date.min() if days is None else max(frame.date.min(), last_d - pd.Timedelta(days=days))
    vis = frame[frame.date >= start]
    if vis.empty:
        return fig
    lo, hi = float(vis.low.min()), float(vis.high.max())
    span = hi - lo if hi > lo else abs(hi) * 0.02 or 1.0
    for y in extra:
        if y is not None and np.isfinite(y) and lo - span <= y <= hi + span:
            lo, hi = min(lo, y), max(hi, y)
    pad = (hi - lo) * 0.06 or abs(hi) * 0.01
    bar = pd.Timedelta(days=1)
    fig.update_xaxes(range=[start - bar * 0.6, (end if end is not None else last_d) + bar * 0.6])
    fig.layout.yaxis.range = [lo - pad, hi + pad]
    fig.update_layout(dragmode="pan")
    return fig


def base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor=INK, plot_bgcolor=INK,
        font=dict(family="IBM Plex Sans, sans-serif", color=TEXT, size=12),
        legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis_rangeslider_visible=False, hovermode="x unified", bargap=0.15)
    fig.update_xaxes(gridcolor=LINE, showspikes=True)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def price_chart(d: pd.DataFrame, trades: pd.DataFrame, months: int) -> go.Figure:
    v = d[d.date >= d.date.max() - pd.DateOffset(months=months)]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.025,
                        row_heights=[0.56, 0.12, 0.16, 0.16])
    fig.add_trace(go.Scatter(x=v.date, y=v.bb_up, line=dict(width=0), hoverinfo="skip",
                             showlegend=False), 1, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.bb_low, line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(31,95,168,0.07)", name="Bollinger", hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Candlestick(x=v.date, open=v.open, high=v.high, low=v.low, close=v.close,
                                 increasing_line_color=BUY, decreasing_line_color=SELL,
                                 increasing_fillcolor=BUY, decreasing_fillcolor=SELL, name="Price"), 1, 1)
    for col, color, name, dash in [("ema20", TEXT, "EMA 20", "solid"), ("sma50", BRASS, "SMA 50", "solid"),
                                   ("sma200", "#8E5BB5", "SMA 200", "solid"),
                                   ("res20", MUTED, "20-bar high", "dot")]:
        fig.add_trace(go.Scatter(x=v.date, y=v[col], line=dict(color=color, width=1.3, dash=dash),
                                 name=name), 1, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.supertrend.where(v.st_dir > 0), name="Supertrend (up)",
                             line=dict(color=BUY, width=1.6, dash="dash")), 1, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.supertrend.where(v.st_dir < 0), name="Supertrend (down)",
                             line=dict(color=SELL, width=1.6, dash="dash")), 1, 1)
    if not trades.empty:
        t = trades[trades.entry_date >= v.date.min()]
        fig.add_trace(go.Scatter(x=t.entry_date, y=t.entry * 0.97, mode="markers", name="Buy (backtest)",
                                 marker=dict(symbol="triangle-up", size=12, color=BUY,
                                             line=dict(color=INK, width=1))), 1, 1)
        tx = trades[(trades.exit_date >= v.date.min()) & (trades.reason != "Open")]
        fig.add_trace(go.Scatter(x=tx.exit_date, y=tx.exit * 1.03, mode="markers", name="Exit (backtest)",
                                 marker=dict(symbol="triangle-down", size=12, color=SELL,
                                             line=dict(color=INK, width=1))), 1, 1)
    fig.add_trace(go.Bar(x=v.date, y=v.volume, name="Volume", showlegend=False, opacity=0.8,
                         marker_color=[BUY if c >= o else SELL for c, o in zip(v.close, v.open)]), 2, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.vol_avg20, line=dict(color=BRASS, width=1),
                             name="Avg volume", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.rsi, line=dict(color=TEXT, width=1.3), name="RSI",
                             showlegend=False), 3, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.adx, line=dict(color=BRASS, width=1, dash="dot"),
                             name="ADX", showlegend=False), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color=LINE, dash="dash"), row=3, col=1)
    fig.add_trace(go.Bar(x=v.date, y=v.macd_hist, name="MACD hist", showlegend=False,
                         marker_color=[BUY if h >= 0 else SELL for h in v.macd_hist.fillna(0)]), 4, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.macd, line=dict(color=TEXT, width=1.2), name="MACD",
                             showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=v.date, y=v.macd_signal, line=dict(color=BRASS, width=1.2),
                             name="Signal", showlegend=False), 4, 1)
    base_layout(fig, 740)
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    for row, title in [(1, mkt.currency), (2, "Volume"), (3, "RSI · ADX"), (4, "MACD")]:
        fig.update_yaxes(title_text=title, row=row, col=1, title_font=dict(size=11, color=MUTED))
    return fig


def equity_chart(eq: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq.date, y=(eq.buy_hold - 1) * 100, name="Buy and hold",
                             line=dict(color=MUTED, width=1.3)))
    fig.add_trace(go.Scatter(x=eq.date, y=(eq.strategy - 1) * 100, name="Mizan signals",
                             line=dict(color=BRASS, width=2)))
    base_layout(fig, 320)
    fig.update_yaxes(title_text="Return %", title_font=dict(size=11, color=MUTED))
    return fig


# ----------------------------------------------------------------------------
# Candles
# ----------------------------------------------------------------------------
CDL_TONE = {1: BUY, -1: SELL, 0: WAIT}
ARROW = {"up": ("▲", BUY), "down": ("▼", SELL), "flat": ("▬", WAIT)}
cv = candles.candle_view(d, px)
ladder = candles.trend_ladder(d)


def candle_chart(d: pd.DataFrame, bars: int, neutral: bool) -> go.Figure:
    v = d.tail(bars)
    fig = go.Figure(go.Candlestick(x=v.date, open=v.open, high=v.high, low=v.low, close=v.close,
                                   increasing_line_color=BUY, decreasing_line_color=SELL,
                                   increasing_fillcolor=BUY, decreasing_fillcolor=SELL, name="Price"))
    fig.add_trace(go.Scatter(x=v.date, y=v.ema20, line=dict(color=TEXT, width=1.2), name="EMA 20"))
    pad = v.atr.fillna((v.high - v.low).mean()) * 0.6
    for bias, name, sym, y, pos in [(1, "Bullish pattern", "triangle-up", v.low - pad, "bottom center"),
                                    (-1, "Bearish pattern", "triangle-down", v.high + pad, "top center"),
                                    (0, "Neutral pattern", "circle", v.high + pad, "top center")]:
        if bias == 0 and not neutral:
            continue
        m = (v.cdl_name != "") & (v.cdl_bias == bias)
        if m.any():
            fig.add_trace(go.Scatter(
                x=v.date[m], y=y[m], mode="markers", name=name, text=v.cdl_name[m],
                hovertemplate="%{text}<extra></extra>",
                marker=dict(symbol=sym, size=11 if bias else 7, color=CDL_TONE[bias],
                            line=dict(color=INK, width=1))))
    base_layout(fig, 460)
    fig.update_layout(hovermode="closest")
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_yaxes(title_text=mkt.currency, title_font=dict(size=11, color=MUTED))
    if st.session_state.get("pat_cdl", True):
        draw_patterns(fig, live_pats, sr_levels, v.date.iloc[0], ext=8)
    return fig


def pattern_diagram(key: str) -> go.Figure:
    """A textbook drawing of one pattern: faded lead-in candles, then the pattern itself."""
    lead, pat = learn.ARCHETYPES[key]
    lead = lead[-6:]
    fig = go.Figure()
    for rows, x0, up, dn, name in [(lead, 0, ("#A9DCC3" if THEME_MODE == "light" else "#1F5A3E"),
                                    ("#F2B8B5" if THEME_MODE == "light" else "#6B2A2A"), "Before"),
                                   (pat, len(lead), BUY, SELL, "Pattern")]:
        o, h, l, c = zip(*rows)
        fig.add_trace(go.Candlestick(x=list(range(x0, x0 + len(rows))), open=o, high=h, low=l, close=c,
                                     increasing_line_color=up, decreasing_line_color=dn,
                                     increasing_fillcolor=up, decreasing_fillcolor=dn, name=name))
    fig.add_vrect(x0=len(lead) - 0.5, x1=len(lead) + len(pat) - 0.5, fillcolor=BRASS, opacity=0.08, line_width=0)
    base_layout(fig, 300)
    fig.update_layout(showlegend=False, hovermode=False)
    fig.update_xaxes(showticklabels=False, showgrid=False, showspikes=False)
    fig.update_yaxes(showticklabels=False)
    return fig


def new_quiz() -> None:
    keys = list(learn.ARCHETYPES)
    key = random.choice([k for k in keys if k != st.session_state.get("quiz", {}).get("key")])
    opts = random.sample([k for k in keys if k != key], 3) + [key]
    random.shuffle(opts)
    st.session_state["quiz"] = dict(key=key, opts=opts, picked=None,
                                    n=st.session_state.get("quiz", {}).get("n", 0) + 1)


# ----------------------------------------------------------------------------
# AI analyst
# ----------------------------------------------------------------------------
def day_ai() -> dict:
    p = daytrade.day_plan(dd, mkt.cost_per_side, account=account, risk_pct=risk_pct,
                          max_pos_pct=max_pos, fractional=mkt.fractional)
    return dict(setup=p.setup, tone=p.tone, why=p.why, bias=p.bias_label, entry_rule=p.entry_text,
                entry=p.entry, stop=p.stop, target=p.target, stretch_target=p.target2,
                odds_source=p.pick_from, notes=p.notes, pivots=daytrade.pivots(d),
                odds_per_target=p.levels[["tp_atr", "tp_pct", "n", "p_target", "lo", "hi", "p_stop",
                                          "p_both", "p_time", "avg"]].round(2).to_dict(orient="records"))


def ai_context() -> str:
    recent = d.tail(30)[["date", "open", "high", "low", "close", "volume"]].copy()
    recent["date"] = recent.date.dt.strftime("%Y-%m-%d")
    payload = dict(
        symbol=pair, market=mkt.name, currency=mkt.currency, data_source=source, indicators=snap,
        latest_candle=dict(shape=cv.plain, patterns=[
            {k: p[k] for k in ("name", "bias", "meaning", "watch", "seen", "next_up_pct", "next_avg", "five_avg")}
            for p in cv.patterns], context=cv.context, next_candle=cv.next_candle),
        trend_by_timeframe={a: f"{b}: {c}" for a, b, c in ladder},
        candle_pattern_history=candles.pattern_stats(d).round(2).to_dict(orient="records"),
        rule_groups={n: f"{p:+.0f} of ±{m}" for n, p, m in engine.pillars(d)},
        reasons=[t for t, _ in engine.reasons(d)],
        breakout=dict(status=brk.status, advice=brk.advice, notes=brk.notes),
        trade_plan=dict(setup=plan.setup, entry=plan.entry, entry_zone=plan.entry_zone,
                        stop=plan.stop, stop_basis=plan.stop_basis, target1=plan.target1,
                        target2=plan.target2, trailing_stop=plan.trailing),
        exit_checks={k: v for k, v in plan.exit_checks},
        swing_plan_extra=dict(grade=plan.grade, grade_why=plan.grade_why, buy_above=plan.buy_above,
                              dont_chase_above=plan.max_chase, first_resistance=plan.first_resistance,
                              resistance_name=plan.resistance_name, management=plan.management,
                              odds_target1_before_stop={k: swing_odds[k] for k in
                                                        ("n", "p_target", "lo", "hi", "p_stop", "p_both",
                                                         "p_time", "avg")}),
        next_day_trade=day_ai(),
        trade_readiness=dict(verdict=ready.verdict, checks=[dict(check=a, result=b, detail=c) for a, b, c in ready.checks]),
        similar_past_days=dict(verdict=sim.verdict, detail=sim.why,
                               table=sim.table.round(2).to_dict(orient="records") if sim.n else []),
        volume_zones=dict(busiest_price=vz.poc, support=vz.support, resistance=vz.resistance,
                          stop_protected=vz.stop_protected),
        plan_still_working=dict(verdict=edge.verdict, detail=edge.why),
        chart_patterns=[dict(name=p.name, usual_direction={1: "up", -1: "down", 0: "either"}[p.bias],
                             status=p.status, confirm_above=p.trigger_up, confirm_below=p.trigger_down,
                             target=p.target, wrong_if=p.invalid, touches=p.touches) for p in live_pats[:2]],
        support_resistance=[dict(kind=L.kind, price=round(L.price, 4), touches=L.touches) for L in sr_levels],
        news={part: dict(mood=news_mood[part].label, score=round(news_mood[part].score),
                         events=news_mood[part].events,
                         headlines=news_tbl[part].head(8)[["title", "source", "sentiment", "impact",
                                                           "reaction", "since_pct"]].to_dict(orient="records"))
              for part in news_tbl} if news_tbl else "not loaded",
        backtest_same_rules=bt,
        accuracy_on_this_symbol={k: v for k, v in engine.trade_summary(
            trades.ret_pct.tolist() if len(trades) else []).items() if k != "tone"}, last_30_bars=recent.to_dict(orient="records"),
    )
    return json.dumps(payload, default=str)


SYSTEM = """You are Mizan, a technical-analysis assistant for {what}. Rules:
- Use ONLY the data provided. Never invent prices, news, or fundamentals.
- Long-only, cash only. Never suggest short selling, futures, options, margin or leverage,
  or interest-bearing lending/staking products, because they are not Shariah-compliant.
- Be specific: quote the actual levels (entry zone, stop, targets, resistance, support).
- Weigh the evidence like a disciplined trader: trend first (daily and weekly), then momentum,
  volume, and the wider market. If 'held_back_by' is not empty, explain those points plainly
  and do not upgrade the rating yourself.
- Candles: explain what the latest candle says and what the next candle must do to confirm it.
  Quote 'candle_pattern_history' (times seen, next-candle results) and say plainly when a
  pattern has too few past cases (under 10) or doesn't beat the baseline on this symbol.
- If asked about accuracy or win rate, quote 'accuracy_on_this_symbol' (win rate, its likely
  range, average trade, verdict). Never promise a win rate, and point to the Accuracy tab's
  list-wide numbers as the better evidence.
- Mention the backtest honestly, including when the rules underperformed buy and hold.
- For day trades or short swings, use 'next_day_trade': quote the setup, entry rule, stop, target,
  and the replayed odds (hit-first %, its range, and average result after costs). If no target
  had a positive average after costs, say plainly that day-trading this symbol has not paid.
  Same-candle ties are counted as losses; say the odds are history, not a promise.
- Structure: one-line verdict; why (3-4 points); breakout view; entry, stop and targets;
  what would change the view; key risk. Under 250 words unless asked for more.
- Use 'chart_patterns' and 'support_resistance': name the pattern, say whether it is still forming
  or confirmed, quote the confirm level, target and 'wrong_if' level. A forming pattern is only a
  possibility.
- Use 'news' as a risk filter: mention fresh high-impact bad news and upcoming events (results,
  policy rate, IMF, budget). Good news alone is not a reason to buy; note when price fell on good news.
- Use 'trade_readiness' as the final filter: if it says Skip or Not a buy, say so plainly and name
  the failed checks. Quote 'similar_past_days' and 'volume_zones' where they help.
- If data_mode is "partial" or "new", say the signals are lower confidence and suggest a
  smaller position.
- Remind the user once, briefly, that this is educational analysis, not financial advice,
  and that {shariah_note}
- Reply in {lang}."""


def ask_ai(messages: list[dict]) -> str:
    """Send the chat to whichever AI provider is selected in the sidebar."""
    sys_prompt = SYSTEM.format(
        lang=lang,
        what=("spot cryptocurrencies, used by Shariah-conscious investors" if is_crypto
              else "Shariah-compliant shares on the Pakistan Stock Exchange"),
        shariah_note=("scholars differ on crypto, so they should confirm the coin's Shariah status."
                      if is_crypto else "they should confirm the stock's current Shariah status."),
    ) + "\n\nCurrent data (JSON):\n" + ai_context()
    if is_openai:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        msgs = [{"role": "system", "content": sys_prompt}] + messages
        try:
            resp = client.chat.completions.create(model=model, max_completion_tokens=1500, messages=msgs)
        except TypeError:   # older openai library
            resp = client.chat.completions.create(model=model, max_tokens=1500, messages=msgs)
        return resp.choices[0].message.content or ""
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(model=model, max_tokens=1500, system=sys_prompt, messages=messages)
    return "".join(b.text for b in resp.content if b.type == "text")


def rule_summary() -> str:
    lines = [f"**{pair}: {label}** (score {snap['score']:+.1f} out of ±10)."]
    lines += [f"- {t}" for t, _ in engine.reasons(d)]
    lines.append(f"- Breakout: {brk.status}. {brk.advice}")
    lines.append(f"- Plan: {plan.setup}. Stop {px(plan.stop)}, targets {px(plan.target1)} / "
                 f"{px(plan.target2)}, trail with {px(plan.trailing)}.")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Scanner worker (runs in threads, so no Streamlit calls in here)
# ----------------------------------------------------------------------------
def scan_one(sym: str, mkt: engine.Market, bench, years: int) -> dict | None:
    raw = fetch(mkt, sym, years)
    if raw is None or raw.empty:
        return None
    dd = engine.analyse(raw, mkt, bench)
    if len(dd) < engine.MIN_DAYS or pd.isna(dd.score.iloc[-1]):
        return None
    s = engine.snapshot(dd)
    t, b, _ = engine.backtest(dd, mkt)
    s.update(symbol=sym, bt_trades=b["trades"], bt_avg=b["avg"] if b["trades"] else None,
             bt_rets=t.ret_pct.tolist() if len(t) else [],
             bt_years=pd.to_datetime(t.exit_date).dt.year.tolist() if len(t) else [],
             bt_total=b["total"], bt_hold=b["buy_hold"],
             events=engine.signal_events(dd), base=engine.baseline_events(dd),
             above_200=None if s["sma200"] is None else s["close"] > s["sma200"])
    s["pat_hist"] = patterns.history(dd, cost=mkt.cost_per_side)
    pats_ = patterns.detect(dd)
    if pats_:
        p0 = pats_[0]
        w0 = patterns.watch(dd, p0, s["score"])
        s.update(pattern=p0.name, pat_bias=p0.bias, pat_status=p0.status, pat_early=p0.early,
                 pat_up=w0.dist_up_pct, pat_dn=w0.dist_dn_pct,
                 pat_gap_atr=np.nanmin([w0.dist_up_atr, w0.dist_dn_atr, np.inf]),
                 pat_near=w0.near, pat_lean=w0.lean, pat_target=p0.target)
    else:
        s.update(pattern="", pat_bias=0, pat_status="", pat_early=False, pat_up=np.nan, pat_dn=np.nan,
                 pat_gap_atr=np.inf, pat_near="", pat_lean=0, pat_target=np.nan)
    dp = daytrade.day_plan(daytrade.add_short_term(dd), mkt.cost_per_side)
    pk = dp.pick
    s.update(grade=engine.trade_plan(dd, 1e9, 1.0, mkt).grade, day_setup=dp.setup, day_tone=dp.tone,
             day_odds=None if pk is None else float(pk.p_target),
             day_tp_pct=None if pk is None else float(pk.tp_pct),
             day_avg=None if pk is None else float(pk.avg))
    return s


def run_scan(scan_id) -> None:
    """Analyse and backtest the whole list, then keep the result for the Scanner and Accuracy tabs."""
    rows, failed = [], []
    bar = st.progress(0.0, text="Starting…")
    scan_bench = fetch_bench(mkt, years) if use_market else None
    pool = ThreadPoolExecutor(max_workers=5 if is_crypto else 4)
    try:
        futs = {pool.submit(scan_one, s, mkt, scan_bench, years): s for s in universe}
        for i, fut in enumerate(as_completed(futs), 1):
            sym = futs[fut]
            bar.progress(i / len(universe), text=f"Analysed {sym} ({i}/{len(universe)})")
            try:
                res = fut.result()
                (rows.append(res) if res else failed.append(sym))
            except Exception:
                failed.append(sym)
    finally:
        # Page reloaded or another click mid-scan: drop the downloads not started yet instead of
        # finishing hundreds of them in the background (they blocked the reloaded page's own data).
        pool.shutdown(wait=False, cancel_futures=True)
    bar.empty()
    res_ = pd.DataFrame(rows)
    if not is_crypto and uni_name == data.ALL_PSX and not res_.empty:
        known_ = data.shariah_set()
        res_["shariah"] = [data.shariah_label(x, known_) for x in res_.symbol]
    st.session_state["scan"] = (scan_id, res_, sorted(failed))
    data.remember_scan(st.session_state["scan"])     # survives a page reload (kept for 6 hours)


def accuracy_view(tbl: pd.DataFrame) -> None:
    st.dataframe(
        tbl, hide_index=True, width="stretch",
        column_config={
            "signal": "Signal", "meaning": st.column_config.TextColumn("Counts as right when"),
            "count": st.column_config.NumberColumn("Times given"),
            "right_5": st.column_config.NumberColumn("Right after 5 bars", format="%.0f%%"),
            "right_10": st.column_config.NumberColumn("Right after 10 bars", format="%.0f%%"),
            "right_20": st.column_config.NumberColumn("Right after 20 bars", format="%.0f%%"),
            "avg_10": st.column_config.NumberColumn("Avg move after 10 bars", format="%+.2f%%"),
        })


def trade_report(ts: dict) -> None:
    st.markdown(f'<div class="status" style="color:{TONE[ts["tone"]]}">{ts["verdict"]}</div>'
                f'<p>{ts["why"]}</p>', unsafe_allow_html=True)
    c = st.columns(5)
    c[0].metric("Win rate", f"{ts['win_rate']:.0f}%" if ts["trades"] else "n/a",
                help="Share of backtest trades that closed with a profit after costs.")
    c[1].metric("Likely true range", f"{ts['lo']:.0f}–{ts['hi']:.0f}%" if ts["trades"] else "n/a",
                help="95% range. With few trades the real win rate could be anywhere in here.")
    c[2].metric("Trades", ts["trades"])
    c[3].metric("Average trade", f"{ts['avg']:+.2f}%" if ts["trades"] else "n/a",
                help="After costs. This, not the win rate, decides whether you make money.")
    c[4].metric("Profit factor", f"{ts['profit_factor']:.2f}" if ts["profit_factor"] else "n/a",
                help="Total gains ÷ total losses. Above 1.3 is decent; below 1 loses money.")
    if ts["trades"] and ts["breakeven"] is not None and ts["wins"]:
        st.caption(
            f"Average win {ts['avg_win']:+.1f}%, average loss {ts['avg_loss']:+.1f}%. With wins and "
            f"losses of that size, the rules need to win more than {ts['breakeven']:.0f}% of the time "
            f"to break even; they won {ts['win_rate']:.0f}%.")


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
def future_dates(last: pd.Timestamp, k: int) -> list:
    rng = (pd.date_range(last, periods=k + 1, freq="D") if is_crypto
           else pd.bdate_range(last, periods=k + 1))
    return list(rng[1:])


def draw_patterns(fig: go.Figure, pats: list, lv: list, first_date, ext: int = 12,
                  swings: bool = False, max_pats: int = 2) -> go.Figure:
    """Draw support/resistance, chart-pattern lines, the breakout levels, target arrows and the
    'wrong if' level onto any price chart (the first row of a subplot figure)."""
    n = len(d)
    dates = list(d.date) + future_dates(d.date.iloc[-1], ext)
    X = lambda i: dates[max(0, min(int(round(i)), len(dates) - 1))]
    lo = int(np.searchsorted(d.date.to_numpy(), np.datetime64(pd.Timestamp(first_date))))
    end = n - 1 + ext
    for L in lv:
        col = BUY if L.kind == "support" else SELL
        fig.add_shape(type="line", x0=first_date, x1=X(end), y0=L.price, y1=L.price, xref="x", yref="y",
                      line=dict(color=col, width=1 + min(L.touches, 5) * 0.35, dash="dot"), opacity=0.7)
        fig.add_annotation(x=first_date, y=L.price, xref="x", yref="y", xanchor="left", yanchor="bottom",
                           showarrow=False, font=dict(size=10, color=col),
                           text=f"{'Support' if L.kind == 'support' else 'Resistance'} {px(L.price)} ×{L.touches}")
    if swings:
        ps = [q for q in piv if q.i >= lo]
        for kind, sym, col in (("H", "triangle-down", SELL), ("L", "triangle-up", BUY)):
            q = [x for x in ps if x.kind == kind]
            if q:
                fig.add_trace(go.Scatter(x=[X(x.i) for x in q],
                                         y=[x.price * (1.006 if kind == "H" else 0.994) for x in q],
                                         mode="markers", marker=dict(symbol=sym, size=7, color=col, opacity=0.55),
                                         name="Swing high" if kind == "H" else "Swing low", hoverinfo="skip"))
    for k, p in enumerate(pats[:max_pats]):
        col = BUY if p.bias > 0 else SELL if p.bias < 0 else WAIT
        end_lines = end
        if p.upper and p.lower and p.upper[0] != p.lower[0]:
            apex = (p.lower[1] - p.upper[1]) / (p.upper[0] - p.lower[0])
            if n - 1 < apex < end:
                end_lines = apex
        x0p = max(p.start_i, lo)
        # shade the pattern while it is still forming
        if p.status == "forming" and p.upper and p.lower:
            xs = list(range(x0p, n))
            fig.add_trace(go.Scatter(x=[X(i) for i in xs], y=[p.line("upper", i) for i in xs], mode="lines",
                                     line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=[X(i) for i in xs], y=[p.line("lower", i) for i in xs], mode="lines",
                                     line=dict(width=0), fill="tonexty", fillcolor="rgba(31,95,168,0.10)",
                                     showlegend=False, hoverinfo="skip"))
        for which in ("upper", "lower", "neck"):
            ab = {"upper": p.upper, "lower": p.lower, "neck": p.neckline}[which]
            if not ab:
                continue
            x0 = x0p if which != "neck" else max(p.points[0][0], lo)
            fig.add_trace(go.Scatter(x=[X(x0), X(n - 1)], y=[p.line(which, x0), p.line(which, n - 1)],
                                     mode="lines", line=dict(color=BRASS, width=2), showlegend=False,
                                     hovertemplate=f"{p.name} {which}: %{{y:,.2f}}<extra></extra>"))
            le = end_lines if which != "neck" else end
            fig.add_trace(go.Scatter(x=[X(n - 1), X(le)], y=[p.line(which, n - 1), p.line(which, le)],
                                     mode="lines", line=dict(color=BRASS, width=1.5, dash="dash"),
                                     showlegend=False, hoverinfo="skip"))
        if p.name in patterns.REVERSALS:
            pts_in = [(i, y) for i, y in p.points if i >= lo]
            if pts_in:
                fig.add_trace(go.Scatter(x=[X(i) for i, _ in pts_in], y=[y for _, y in pts_in], mode="lines+markers",
                                         line=dict(color=BRASS, width=1.5), marker=dict(size=7, color=BRASS),
                                         showlegend=False, hoverinfo="skip"))
        mid = (x0p + n - 1) / 2
        ytop = max((y for i, y in p.points if i >= lo), default=float(d.high.iloc[lo:].max()))
        tag = f"<b>{p.name}</b>" + (" · forming" if p.status == "forming" else
                                     f" · broke {'up' if p.status == 'up' else 'down'}")
        fig.add_annotation(x=X(mid), y=ytop, xref="x", yref="y", yshift=18 + 16 * k, showarrow=False,
                           text=tag, font=dict(size=12, color=col), bgcolor=INK, opacity=0.92)
        if p.status == "forming":
            for lvl, word, cc in ((p.trigger_up, "Breaks up above", BUY), (p.trigger_down, "Breaks down below", SELL)):
                if np.isfinite(lvl):
                    fig.add_annotation(x=X(n - 1 + ext * 0.5), y=lvl, xref="x", yref="y", xanchor="right",
                                       showarrow=False, yshift=9 if cc == BUY else -9, text=f"{word} {px(lvl)}",
                                       font=dict(size=10, color=cc), bgcolor=INK)
        if np.isfinite(p.target):
            base = float(d.close.iloc[-1])
            tc = BUY if p.target > base else SELL
            xa = X(n - 1 + ext * 0.6)
            fig.add_annotation(x=xa, y=p.target, ax=xa, ay=base, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.5, arrowcolor=tc,
                               text="", opacity=0.55 if p.status == "forming" else 1)
            fig.add_shape(type="line", x0=X(n - 1), x1=X(end), y0=p.target, y1=p.target, xref="x", yref="y",
                          line=dict(color=tc, width=1.5, dash="dot"))
            fig.add_annotation(x=X(end), y=p.target, xref="x", yref="y", xanchor="right", yanchor="bottom",
                               showarrow=False, font=dict(size=11, color=tc),
                               text=("If it breaks: target " if p.status == "forming" else "Target ") + px(p.target))
        if np.isfinite(p.invalid):
            fig.add_shape(type="line", x0=X(n - 1), x1=X(end), y0=p.invalid, y1=p.invalid, xref="x", yref="y",
                          line=dict(color=MUTED, width=1, dash="dot"))
            fig.add_annotation(x=X(end), y=p.invalid, xref="x", yref="y", xanchor="right", yanchor="top",
                               showarrow=False, text=f"Wrong if {px(p.invalid)}", font=dict(size=10, color=MUTED))
    fig.update_xaxes(range=[first_date, X(end)])
    return fig


def pattern_chart(pats: list, lv: list, ext: int = 12) -> go.Figure:
    n = len(d)
    lo = max(0, n - 520)
    v = d.iloc[lo:]
    fig = go.Figure(go.Candlestick(x=v.date, open=v.open, high=v.high, low=v.low, close=v.close, name="Price",
                                   increasing_line_color=BUY, decreasing_line_color=SELL,
                                   increasing_fillcolor=BUY, decreasing_fillcolor=SELL))
    cp = d.iloc[max(lo, n - 30):]
    cp = cp[(cp.cdl_name != "") & (cp.cdl_bias != 0)] if "cdl_name" in cp else cp.iloc[0:0]
    if len(cp):
        up_ = cp.cdl_bias > 0
        fig.add_trace(go.Scatter(x=cp.date, y=np.where(up_, cp.low * 0.985, cp.high * 1.015), mode="markers",
                                 marker=dict(symbol="circle", size=6, color=np.where(up_, BUY, SELL).tolist(),
                                             line=dict(width=1, color=INK)),
                                 text=cp.cdl_name, hovertemplate="%{text}<extra>Candle pattern</extra>",
                                 name="Candle pattern"))
    draw_patterns(fig, pats, lv, v.date.iloc[0], ext, swings=True)
    base_layout(fig, 560)
    fig.update_layout(hovermode="x", legend=dict(orientation="h", y=1.04, x=0))
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


# Lazy tabs: only the tab you are looking at runs (on_change="rerun" + .open). Before v4 every tab
# (backtests, scanners, pattern charts, live boards...) ran on every click, and the Dashboard, drawn
# last, appeared only after all of them had finished.
tab_dash, tab_today, top_an, top_trade, top_scan, tab_ai, top_learn = st.tabs(
    ["⚖ Dashboard", "Today", "Analysis", "Plan & trade", "Scanner", "AI analyst", "Learn"],
    key="mz_nav", on_change="rerun")
with top_an:
    tab_sig, tab_chk, tab_pat, tab_cdl, tab_news = st.tabs(
        ["Signal", "Trade check", "Chart patterns", "Candles", "News"], key="mz_nav_an", on_change="rerun")
with top_trade:
    tab_plan, tab_day, tab_scalp, tab_bt, tab_spot = st.tabs(
        ["Profit planner", "Day & swing trade", "Scalping", "Backtest", "Spot orders"],
        key="mz_nav_tr", on_change="rerun")
with top_scan:
    tab_scan, tab_acc, tab_calls = st.tabs(["Scanner", "Accuracy", "Call tracker"], key="mz_nav_sc",
                                           on_change="rerun")
with top_learn:
    tab_learn, tab_how = st.tabs(["Learn", "How it works"], key="mz_nav_le", on_change="rerun")


EAGER_TABS = os.environ.get("MIZAN_EAGER_TABS", "").lower() in ("1", "true", "yes")


def is_open(*tabs_) -> bool:
    """True when every tab in the path is the selected one (lazy rendering).
    MIZAN_EAGER_TABS=1 draws every tab on every run, like v3 (for tests and debugging)."""
    return EAGER_TABS or all(getattr(t_, "open", True) is not False for t_ in tabs_)


# ----------------------------------------------------------------------------
# Advanced dashboard: drawn FIRST, right under the tab bar
# ----------------------------------------------------------------------------
_dash_ctx = dashboard.Ctx(
    T=_T, mkt=mkt, symbol=symbol, d=d, raw=raw, plan=plan, snap=snap, brk=brk, ready=ready, levels=sr_levels,
    account=float(account), risk_pct=float(risk_pct), max_pos=float(max_pos), universe=list(universe),
    uni_name=uni_name, years=int(years), bench=bench,
    fetch=lambda s_, _m=mkt, _y=years: fetch(_m, s_, _y), env=env, alert_channels=mgr.channels.active(),
    ai_on=bool(api_key), news_tbl=news_tbl, alerts_mgr=mgr, news_loading=bool((news_raw or {}).get("loading")),
    verdict=vd)

if is_open(tab_dash):
    with tab_dash:
        dashboard.render(_dash_ctx)


def today_chart() -> go.Figure:
    v = d[d.date >= d.date.max() - pd.DateOffset(months=24)]
    fig = go.Figure(go.Candlestick(x=v.date, open=v.open, high=v.high, low=v.low, close=v.close, name="Price",
                                   increasing_line_color=BUY, decreasing_line_color=SELL,
                                   increasing_fillcolor=BUY, decreasing_fillcolor=SELL))
    draw_patterns(fig, live_pats[:1], sr_levels, v.date.iloc[0], ext=10)
    end = future_dates(d.date.iloc[-1], 10)[-1]
    if ready.tone == "buy":
        fig.add_shape(type="rect", x0=d.date.iloc[-1], x1=end, y0=plan.entry_zone[0], y1=plan.entry_zone[1],
                      fillcolor="rgba(11,154,87,0.15)", line=dict(width=0))
        for y, word, cc in ((plan.stop, "Stop", SELL), (plan.target1, "Target 1", BUY)):
            fig.add_shape(type="line", x0=d.date.iloc[-1], x1=end, y0=y, y1=y, line=dict(color=cc, width=2))
            fig.add_annotation(x=end, y=y, xanchor="right", yanchor="bottom", showarrow=False,
                               text=f"{word} {px(y)}", font=dict(size=11, color=cc))
    base_layout(fig, 380)
    fig.update_layout(hovermode="x", showlegend=False)
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def briefing_view(last: dict, s_: "briefing.Settings") -> None:
    b_ = briefing.Briefing(last.get("when", ""), last.get("market", ""), last.get("universe", ""),
                           last.get("rows", []), last.get("failed", []), last.get("market_up"))
    sec = briefing.sections(b_, s_)
    mood = {True: ("Market in an uptrend", BUY), False: ("Market in a downtrend: trade smaller", SELL),
            None: ("Market trend unknown", MUTED)}[b_.market_up]
    st.markdown(f'<div class="small">Briefing from {b_.when} PKT, {len(b_.rows)} symbols checked. '
                f'<b style="color:{mood[1]}">{mood[0]}</b>.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    def box(col, title, df, cols, cfg, empty):
        with col, st.container(border=True):
            st.markdown(f"**{title}** ({len(df)})")
            if df.empty:
                st.caption(empty)
            else:
                st.dataframe(df[cols].head(s_.max_items + 3), hide_index=True, width="stretch", column_config=cfg)

    num = lambda t: st.column_config.NumberColumn(t, format="%.4g")
    box(c1, "Ready to buy", sec["ready"], ["symbol", "close", "zone_lo", "zone_hi", "stop", "target1", "grade"],
        {"symbol": "Symbol", "close": num("Close"), "zone_lo": num("Buy from"), "zone_hi": num("to"),
         "stop": num("Stop"), "target1": num("Target"), "grade": "Grade"},
        "None today. Holding cash is a position too.")
    pat = sec["patterns"].assign(usually=lambda x: x.pat_bias.map({1: "▲ up", -1: "▼ down", 0: "◆ either"})) \
        if len(sec["patterns"]) else sec["patterns"]
    box(c2, "Patterns about to break", pat, ["symbol", "pattern", "usually", "pat_up", "pat_dn"],
        {"symbol": "Symbol", "pattern": "Pattern", "usually": "Usually",
         "pat_up": st.column_config.NumberColumn("To break up", format="%+.1f%%"),
         "pat_dn": st.column_config.NumberColumn("To break down", format="%+.1f%%")},
        "No forming pattern within 5% of a break.")
    c3, c4 = st.columns(2)
    box(c3, "Dip-buy orders to place", sec["dips"], ["symbol", "close", "dip_buy", "dip_gap", "dip_sell"],
        {"symbol": "Symbol", "close": num("Close"), "dip_buy": num("Buy at"),
         "dip_gap": st.column_config.NumberColumn("From close", format="%+.1f%%"), "dip_sell": num("Sell at")},
        f"No dip orders within {s_.dip_near_pct:g}% of the price, in an uptrend, with a profitable record.")
    av = sec["avoid"].assign(why=lambda x: np.where(x.pat_status == "down", x.pattern + " broke down", x.label)) \
        if len(sec["avoid"]) else sec["avoid"]
    box(c4, "Avoid or exit", av, ["symbol", "close", "score", "why"],
        {"symbol": "Symbol", "close": num("Close"), "score": st.column_config.NumberColumn("Score", format="%+.1f"),
         "why": "Why"}, "Nothing flagged.")
    nw = last.get("news") or {}
    if nw:
        with st.container(border=True):
            st.markdown("**News today**")
            mark = {"positive": (BUY, "▲"), "negative": (SELL, "▼"), "neutral": (MUTED, "•")}
            for part, ttl in (("market", "Crypto market" if b_.market == "crypto" else "PSX market"),
                              ("economy", "Rates and regulation" if b_.market == "crypto" else "Economy")):
                nb = nw.get(part)
                if not nb:
                    continue
                st.markdown(f'<div class="small"><b>{ttl}: {html.escape(nb["mood"].lower())}</b>'
                            + (f' · events: {html.escape(", ".join(nb.get("events", [])))}' if nb.get("events") else "")
                            + "</div>" + "".join(
                                f'<div class="small"><b style="color:{mark.get(sg, mark["neutral"])[0]}">'
                                f'{mark.get(sg, mark["neutral"])[1]}</b> {html.escape(t)} <i>({html.escape(src)})</i></div>'
                                for sg, t, src in nb.get("headlines", [])[:4]),
                            unsafe_allow_html=True)



BOARD_HELP = {
    "plan": "Dip orders: a limit buy a few % under the 20-day high, a limit sell at your profit, and a stop. "
            "Quick trades: the setup each symbol shows today, bought in the next session, with a target "
            "and a stop sized by its own volatility.",
    "show": "Best right now: the strongest plans only (for dips, also close to today's price). Every symbol "
            "with an edge: all plans that made money in the replay. Everything: every symbol, with the "
            "reason it has no edge.",
    "edge": "Quick trade: a buy setup, 30+ past cases, average ≥ +0.10% after costs, and the target hit "
            "first at least 25% of the time. The target shown is the most reliable one that still keeps "
            "at least half of the best average.",
}


def _session_start(market_key: str) -> float:
    return board.session_start(market_key)


def live_many(market_key: str, syms: list[str]) -> dict:
    since = _session_start(market_key)

    def one(sym_):
        try:
            return sym_, data.live_price(market_key, sym_, since)
        except Exception as e:
            return sym_, dict(error=f"{type(e).__name__}")
    with ThreadPoolExecutor(6) as ex:
        return dict(ex.map(one, syms))


LIVE_TONE = {"buy": BUY, "tp": BUY, "stop": SELL, "wait": WAIT, "none": MUTED}


def live_board_panel(key: str, b_: pd.DataFrame, plan_type: str, m_: engine.Market) -> None:
    """Live price, today's low/high, buy / TP / stop and what to do now, refreshed every 15 s."""
    with st.container(border=True):
        st.markdown(f"#### 🔴 Live board: refreshes every {board.LIVE_EVERY} seconds")
        c1, c2, c3 = st.columns([0.9, 1.2, 2])
        on = c1.toggle("Auto-refresh", value=True, key=f"lb_on_{key}")
        n = c2.slider("Stocks on the live board", 5, 60, min(20, max(5, len(b_))), 5, key=f"lb_n_{key}",
                      help="Each refresh asks for one price per stock, so keep this to the ones you'd trade.")
        goal = "goal_ok" in b_
        c3.caption("TP = " + ("the sell price for your profit goal (set above the board)." if goal else
                              "each plan's tested target. Set a profit goal above the board to size TP "
                              "for a fixed amount, e.g. PKR 500 or 1,000."))
        _live_board_frag(key, b_.head(n), plan_type, m_, goal, on)


@st.fragment(run_every=board.LIVE_EVERY)
def _live_board_frag(key: str, b_: pd.DataFrame, plan_type: str, m_: engine.Market, goal: bool,
                     on: bool) -> None:
    store = st.session_state.setdefault("lb_store", {})
    sk = (key, plan_type)
    syms = b_.symbol.tolist()
    rec = store.get(sk)
    open_ = board.market_open(m_.key)
    wait_s = board.LIVE_EVERY if open_ else board.LIVE_EVERY_CLOSED
    manual = st.button("Refresh now", key=f"lb_now_{key}")
    stale = rec is None or rec["syms"] != syms or time.time() - rec["t"] >= wait_s - 1
    if manual or (on and stale):
        live = live_many(m_.key, syms)
        prev = {s_: a_ for s_, a_ in (rec or {}).get("acts", {}).items()}
        rec = store[sk] = dict(t=time.time(), syms=syms, live=live, acts=prev)
    if rec is None:
        st.caption("Auto-refresh is off. Press 'Refresh now' to load live prices.")
        return
    lb = board.live_board(b_, plan_type, rec["live"], m_.cost_per_side, m_.key)
    if lb.empty:
        return
    # pop a toast when a stock newly enters the buy zone or touches its TP / stop
    acts = rec.setdefault("acts", {})
    for r_ in lb.itertuples():
        old = acts.get(r_.symbol)
        if old is not None and old != r_.tone and r_.tone in ("buy", "tp", "stop"):
            st.toast(f"{r_.symbol}: {r_.action}", icon={"buy": "🟢", "tp": "🎯", "stop": "⚠️"}[r_.tone])
        acts[r_.symbol] = r_.tone

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("In the buy zone", int((lb.tone == "buy").sum()))
    k2.metric("TP hit today", int((lb.tone == "tp").sum()))
    k3.metric("Stop hit today", int((lb.tone == "stop").sum()))
    k4.metric("No live price", int((lb.tone == "none").sum()))
    when = pd.Timestamp(rec["t"], unit="s", tz="UTC").tz_convert("Asia/Karachi")
    srcs = ", ".join(sorted({s_ for s_ in lb.source if s_})) or "-"
    state = ("Market open" if open_ else
             f"PSX is closed (Mon–Fri 09:30–15:30 PKT): showing the last price, checked every "
             f"{board.LIVE_EVERY_CLOSED // 60} minutes")
    st.caption(f"Updated {when:%H:%M:%S} PKT · {state} · auto-refresh {'on' if on else 'off'} · source: {srcs}")

    cols = ["symbol"] + (["tier"] if "tier" in lb else []) + (["shariah"] if "shariah" in lb else []) + \
        ["action", "now", "chg_pct", "t_low", "t_high", "buy", "to_buy_pct", "tp", "tp_pct", "stop",
         "qty", "profit", "loss"] + (["vs_tested"] if goal else [])
    num = lambda t, h=None: st.column_config.NumberColumn(t, format="%.2f" if m_.key == "psx" else "%.6g", help=h)
    cur = m_.currency
    cfg = {"symbol": "Stock" if m_.key == "psx" else "Coin", "action": "What to do now",
           "now": num("Live price"),
           "chg_pct": st.column_config.NumberColumn("Change", format="%+.2f%%", help="Versus the last close."),
           "t_low": num("Today low"), "t_high": num("Today high"),
           "buy": num("Buy at", "The plan's buy price. 'At the open' plans: buy near this price."),
           "to_buy_pct": st.column_config.NumberColumn("To buy", format="%+.1f%%",
                                                      help="How far the live price must move to reach the buy."),
           "tp": num("TP (sell at)"), "tp_pct": st.column_config.NumberColumn("TP %", format="%+.2f%%"),
           "stop": num("Stop"),
           "qty": st.column_config.NumberColumn(m_.unit.capitalize(), format="%d" if m_.key == "psx" else "%.6g"),
           "profit": st.column_config.NumberColumn(f"Profit at TP ({cur})", format="%.0f"),
           "loss": st.column_config.NumberColumn(f"Loss at stop ({cur})", format="%.0f"),
           "shariah": "Shariah?", "tier": "Signal type",
           "vs_tested": st.column_config.TextColumn("Realistic?", help="Is the move your goal needs within the "
                                                    "plan's tested target? Bigger moves happen less often.")}
    tones = lb.tone.tolist()
    sty = lb[cols].style.apply(
        lambda s_: [f"color:{LIVE_TONE[t]}; font-weight:600" for t in tones], subset=["action"])
    st.dataframe(sty, hide_index=True, width="stretch", column_config=cfg,
                 height=min(38 * (len(lb) + 1) + 4, 760))
    st.caption("Green = buy zone or TP reached, red = stop reached, amber = wait. 'Buy zone' means the live "
               f"price is at the buy price or up to {board.BUY_ZONE_PCT:g}% above it. Use limit orders, and place "
               "the TP and stop as soon as the buy fills. PSX prices come from the PSX data portal and can "
               "lag a few seconds; this is a plan, not financial advice.")


def safety_banner(rows_: pd.DataFrame, market_up, bset_: "briefing.Settings", key: str):
    """Market health and circuit breaker (methods from tradermonty/claude-trading-skills, MIT)."""
    hl = discipline.breadth(rows_, market_up)
    br = briefing.breaker_now(bset_, "psx")
    on = st.toggle("Protect my money (market health sizing + circuit breaker)", value=bset_.protect,
                   key=f"sp_prot_{key}")
    c1, c2 = st.columns(2)
    zc = {"Healthy": BUY, "Neutral": WAIT, "Weak": SELL, "Critical": SELL}.get(hl["zone"], MUTED)
    p_ = hl["parts"]
    fmt = lambda v: "n/a" if v != v else f"{v:.0f}%"
    c1.markdown(f'<div class="lvl"><span><b>Market health</b> {hl["score"]:.0f}/100</span>'
                f'<span style="color:{zc};font-weight:700">{hl["zone"]}: use {hl["exposure"] * 100:.0f}% of your amount'
                f'</span></div>' if hl["score"] == hl["score"] else
                '<div class="lvl"><span><b>Market health</b></span><span>unknown</span></div>', unsafe_allow_html=True)
    c1.caption(f"Above 50-day avg {fmt(p_.get('above50', np.nan))} · above 200-day {fmt(p_.get('above200', np.nan))}"
               f" · rose last day {fmt(p_.get('advancing', np.nan))} · index "
               + ("up" if market_up else "down" if market_up is False else "n/a") + f" ({hl['n']} stocks)")
    bc = {"TRADING ALLOWED": BUY, "COOLDOWN": WAIT, "HALTED": SELL}[br.state]
    c2.markdown(f'<div class="lvl"><span><b>Circuit breaker</b></span><span style="color:{bc};font-weight:700">'
                f'{br.state}{" until " + br.until if br.until else ""}</span></div>', unsafe_allow_html=True)
    c2.caption("; ".join(br.reasons) + f" Based on {br.source}.")
    return hl, br, on


def safe_penny_panel(key: str, rows_: pd.DataFrame, bset_: "briefing.Settings", market_up=None,
                     model_: dict | None = None) -> None:
    """Shariah penny stocks with a safe one-day plan and a step-by-step order guide."""
    with st.container(border=True):
        st.markdown("#### 💰 Small-profit day trades (Shariah, in and out the same day)")
        st.caption("For every Shariah stock at any price: the small target that was hit first most often in its own "
                   "history, a tight stop, shares sized so a stop loses only a small part of your amount, and costs "
                   "that include the broker's minimum per share. Buy at the open; the limit sell takes the small "
                   "profit by itself as soon as price gets there (minutes or hours), then you're out.")
        p0, p1, p2, p3, p4 = st.columns([1.1, 1, 1, 1.2, 1])
        rng_ = p0.radio("Stocks", ["All prices", "Penny only"], key=f"sp_rng_{key}", horizontal=True)
        dflt_ = f"+{bset_.small_tp_pct:g}%" if bset_.small_tp_pct else board.TARGET_CHOICES[0]
        tgt_ = p1.selectbox("Take-profit target", board.TARGET_CHOICES,
                            index=board.TARGET_CHOICES.index(dflt_) if dflt_ in board.TARGET_CHOICES else 2,
                            key=f"sp_tgt_{key}",
                            help="A fixed small target (e.g. +1.5%) tested on each stock's own history: only stocks "
                                 "where that exact target was reached first often enough are listed. 'Most "
                                 "reliable' lets each stock use its own best small target.")
        tpct_ = None if tgt_ == board.TARGET_CHOICES[0] else float(tgt_.strip("+%"))
        amt_ = p1.number_input("Amount (PKR)", 1_000.0, 1e9, float(bset_.capital), 5_000.0, key=f"sp_amt_{key}")
        mx_ = p2.number_input("Penny means under (PKR)", 1.0, 1000.0, float(bset_.penny_max), 1.0,
                              key=f"sp_max_{key}", disabled=rng_ != "Penny only")
        ex_ = p0.select_slider("Sell by (if TP not reached)", ["12:00", "13:30", "15:20"], "15:20", key=f"sp_ex_{key}",
                               help="Half day = 12:00. The odds were tested holding up to the close; exiting earlier "
                                    "gives the target less time, so it will be reached a little less often.")
        ml_ = p3.slider("Max loss if stopped (% of amount)", 0.25, 3.0, board.SAFE_MAX_LOSS_PCT, 0.25,
                        key=f"sp_loss_{key}", help="Shares are cut so a stop never loses more than this.")
        mc_ = p4.number_input("Broker minimum per share (PKR)", 0.0, 1.0, board.MIN_COMM_PER_SHARE, 0.005,
                              format="%.3f", key=f"sp_comm_{key}",
                              help="Ask your broker. Many charge a minimum per share on low-priced shares.")
        hl, br, prot = safety_banner(rows_, market_up, bset_, key)
        if "pn_tp" not in rows_ or (tpct_ and f"{board._fx(tpct_)}_p" not in rows_):
            st.info("This scan was made before small-profit plans were added. Run the briefing again.")
            return
        use_amt = amt_ * (hl["exposure"] if prot else 1.0)
        if prot and (not br.allowed or use_amt <= 0):
            st.error("No new trades today: " + ("; ".join(br.reasons) if not br.allowed else
                                                "market health is critical.")
                     + " Protecting the money comes first. You can still look at the plans below.")
        burst_only = st.toggle("Only stocks that made a momentum burst (A / A- / B)", value=False,
                               key=f"sp_burst_{key}",
                               help="Stockbee-style Momentum Burst: a 4% breakout or range expansion on rising volume, "
                                    "after a quiet base, closing near the high. Scored 0-100.")
        sp = board.safe_penny(rows_, max(use_amt, 1.0), mx_ if rng_ == "Penny only" else None, ml_, mc_, tpct_,
                              model_)
        mline = briefing.model_line(model_, tpct_ or 1.5)
        if mline:
            m_ = (model_ or {}).get(str(float(tpct_ or 1.5)), {})
            (st.success if m_.get("lift", 0) >= analog.MIN_LIFT else st.warning)(
                "🧠 " + mline.replace("ANALOG ENGINE CHECK", "Analog engine check"))
        elif "_pool" in (model_ or {}):
            st.caption(f"🧠 Analog engine: only {model_['_pool']:,} past stock-days in this scan, too few to compare "
                       f"(needs {5 * analog.K:,}+). Scan KMI All Share for a big pool of similar days.")
        elif "an15_p" not in rows_:
            st.caption("🧠 Analog engine: run the briefing again to score today's stocks against every similar past day.")
        top_only = st.toggle("Only grade A+ and A", value=False, key=f"sp_grade_{key}",
                             help="A+: every safety check, the most similar past days across all stocks agree, a "
                                  "momentum burst, and the engine beat ordinary days in the last 60 sessions. "
                                  "A: every safety check and the similar days agree. B: safety checks only.")
        if top_only and len(sp) and "grade" in sp:
            sp = sp[sp.grade.isin(["A+", "A"])]
        if prot and hl["exposure"] < 1 and hl["score"] == hl["score"]:
            st.caption(f"Market health is {hl['zone'].lower()}: sizes below use PKR {use_amt:,.0f} "
                       f"({hl['exposure'] * 100:.0f}% of PKR {amt_:,.0f}).")
        if burst_only and len(sp) and "mb_rating" in sp:
            sp = sp[sp.mb_rating.isin(["A", "A-", "B"])]
        if sp.empty:
            st.info("No Shariah stock" + (f" under PKR {mx_:g}" if rng_ == "Penny only" else "")
                    + " has a one-day buy setup with a positive tested average in this scan.")
            return
        sp["guide"] = [board.order_guide(r, ex_) for r in sp.itertuples()]
        show_all = st.toggle("Show the ones that failed a check too", value=False, key=f"sp_all_{key}")
        good = sp[sp.safe]
        view_ = sp if show_all else good
        st.caption(f"{len(good)} of {len(sp)} small-profit plans pass every check "
                   f"(scan from {pd.Timestamp.now(tz='Asia/Karachi'):%d %b}, prices from the last close).")
        if view_.empty:
            st.warning("None passed every check today. Keeping your money is the safe trade.")
            return
        n2 = lambda t: st.column_config.NumberColumn(t, format="%.2f")
        cols = ["symbol"] + (["grade", "an_p", "an_ps", "an_avg"] if "grade" in view_ else []) + ["safe_checks"] + \
               (["mb_rating", "mb_score"] if "mb_rating" in view_ else []) + \
               ["pn_entry", "buy_max", "pn_tp", "pn_stop", "qty", "invest", "profit", "loss", "expected",
                "pn_tp_pct", "pn_p", "pn_p_stop", "pn_n", "vol_share"] + (["safe_why"] if show_all else [])
        st.dataframe(view_[cols], hide_index=True, width="stretch", height=min(38 * (len(view_) + 1) + 4, 460),
                     column_config={
                         "symbol": "Stock", "safe_checks": "Checks", "pn_entry": n2("Plan buy"),
                         "mb_rating": st.column_config.TextColumn("Burst", help="Momentum Burst rating (A best)."),
                         "grade": st.column_config.TextColumn("Grade", help="A+ / A / B, see 'Only grade A+ and A'."),
                         "an_p": st.column_config.NumberColumn("Similar days: TP first", format="%.0f%%",
                             help="Of the 150 most similar past days across every scanned stock, the share where the "
                                  "target came before the stop next session."),
                         "an_ps": st.column_config.NumberColumn("Similar days: stopped", format="%.0f%%"),
                         "an_avg": st.column_config.NumberColumn("Similar days: avg", format="%+.2f%%",
                             help="Average next-session result of those similar days, after costs."),
                         "mb_score": st.column_config.NumberColumn("Burst score", format="%d"),
                         "buy_max": n2("Limit buy (max)"), "pn_tp": n2("Sell at (TP)"), "pn_stop": n2("Stop"),
                         "qty": st.column_config.NumberColumn("Shares", format="%d"),
                         "invest": st.column_config.NumberColumn("Invest (PKR)", format="%.0f"),
                         "profit": st.column_config.NumberColumn("Profit at TP (PKR)", format="%.0f"),
                         "loss": st.column_config.NumberColumn("Loss at stop (PKR)", format="%.0f"),
                         "expected": st.column_config.NumberColumn("Expected per trade (PKR)", format="%+.0f",
                             help="From the past odds: target-hit share × profit + stop share × loss."),
                         "pn_tp_pct": st.column_config.NumberColumn("TP", format="+%.2f%%"),
                         "pn_p": st.column_config.NumberColumn("Target first", format="%.0f%%"),
                         "pn_p_stop": st.column_config.NumberColumn("Stopped", format="%.0f%%"),
                         "pn_n": st.column_config.NumberColumn("Past cases", format="%d"),
                         "vol_share": st.column_config.NumberColumn("% of day volume", format="%.1f%%"),
                         "safe_why": st.column_config.TextColumn("Failed", width="large")})
        st.markdown("**Order guide: where to buy, where to exit**")
        for r in good.head(10).itertuples():
            with st.expander((f"[{r.grade}] " if getattr(r, "grade", "") else "") +
                             f"{r.symbol}: buy ≤ {r.buy_max:.2f} · TP {r.pn_tp:.2f} (+PKR {r.profit:,.0f}) · "
                             f"stop {r.pn_stop:.2f} (−PKR {abs(r.loss):,.0f})"):
                import re as _re
                for part in _re.split(r" (?=\d\) [A-Z])", r.guide):
                    st.markdown(f"- {part}")
                st.markdown("**Before you place the order**")
                ans_ = [st.checkbox(q_, key=f"sp_chk_{key}_{r.symbol}_{i_}")
                        for i_, q_ in enumerate(discipline.CHECKLIST)]
                dec_, why_ = discipline.gate(ans_, br if prot else discipline.BreakerState(),
                                             hl if prot else {}, False)
                st.markdown(f'<b style="color:{BUY if dec_ == "GO" else SELL}">{dec_}</b> '
                            + ("· place the order as written" if dec_ == "GO" else "· " + "; ".join(why_)),
                            unsafe_allow_html=True)
                if st.button(f"Watch {r.symbol}: alert at TP or stop, reminder at {ex_}", key=f"sp_w_{key}_{r.symbol}",
                             disabled=dec_ != "GO"):
                    hh_, mm_ = (int(x) for x in ex_.split(":"))
                    sq = (pd.Timestamp.now(tz="Asia/Karachi").normalize() + pd.Timedelta(hours=hh_, minutes=mm_))
                    if pd.Timestamp.now(tz="Asia/Karachi") > sq:
                        sq += pd.Timedelta(days=1)
                    mgr.add(alerts.Watch(symbol=r.symbol, market="psx", entry=float(r.pn_entry), target=float(r.pn_tp),
                                         stop=float(r.pn_stop), qty=float(r.qty), kind="day",
                                         square_off_utc=sq.timestamp()))
                    st.success("Watching. Set up phone alerts in Plan & trade → Day & swing trade.")
        st.caption("Educational, not financial advice. Only limit orders, never more than the shares shown, skip "
                   "any stock that opens at the upper limit, and never hold a day trade overnight.")


def board_tab(key: str, saved: dict, plan_type: str, show: str, near: float, bset_: "briefing.Settings") -> None:
    m_ = engine.CRYPTO if saved.get("market") == "crypto" else engine.PSX
    rows_ = pd.DataFrame(saved.get("rows", []))
    quick = plan_type == board.PLAN_TYPES[1]
    if quick and not board.has_quick(rows_):
        st.info("This scan was made before quick trades were added. Run the briefing again to fill them in.")
        return
    a1, a1b, a2, a3 = st.columns([1, 1, 0.8, 1.6])
    amt = a1.number_input(f"Amount per trade ({m_.currency})", min_value=10.0 if m_.key == "crypto" else 1_000.0,
                          value=float(bset_.capital), step=100.0 if m_.key == "crypto" else 5_000.0,
                          key=f"bd_amt_{key}")
    goal = a1b.number_input(f"Profit goal per trade ({m_.currency}, 0 = tested target)", min_value=0.0,
                            value=float(bset_.profit_goal), step=100.0 if m_.key == "psx" else 5.0,
                            key=f"bd_goal_{key}",
                            help="e.g. 500 or 1000. TP becomes the exact sell price that makes this profit after "
                                 "costs on the shares the amount buys.")
    only_ok = a1b.checkbox("Only where the goal is realistic", value=True, key=f"bd_goal_ok_{key}",
                           disabled=goal <= 0,
                           help="Hide plans whose goal needs a bigger move than the plan's tested target.")
    a2.write("")
    check = a2.button("Check today's live prices", key=f"bd_live_{key}")
    tier_ = a2.selectbox("Signals", board.TIERS, index=1, key=f"bd_tier_{key}", disabled=not quick,
                         help="Validated only: quick trades that pass every check: edge, TP inside the daily price limit, "
                                f"target hit first ≥ {board.VALID_HIT:g}%, average ≥ +{board.VALID_AVG:g}%, "
                                f"{board.VALID_N}+ past cases, still working on recent cases, uptrend, liquid, "
                                "no resistance before TP, not overbought, market not in a downtrend. "
                                f"Momentum (high risk): strong movers ({', '.join(board.MOMENTUM_SETUPS)}) with an "
                                f"average ≥ +{board.MOM_AVG:g}% that still works recently; target hit less often.")
    val_only = tier_ != board.TIERS[2]
    a3.caption(f"Scan from {saved.get('when', '?')} PKT. Press 'Check today's live prices' to see today's high "
               "and low next to each plan, and whether it has filled, hit the target or the stop.")
    cost = m_.cost_per_side

    if m_.key == "psx":
        safe_penny_panel(key, rows_, bset_, saved.get("market_up"), saved.get("model"))

    # ---- price range: all, penny stocks, or a custom min-max -------------------------------
    r1, r2, r3, r4 = st.columns([1.5, 0.8, 0.8, 1.1])
    rng = r1.radio("Price range", board.PRICE_RANGES, horizontal=True, key=f"bd_rng_{key}",
                   help="Penny stocks: last close under the price you set. Custom range: any min and max price.")
    lo = hi = None
    if rng == board.PRICE_RANGES[1]:
        hi = r2.number_input(f"Penny means under ({m_.currency})", min_value=0.01,
                             value=float(board.PENNY_MAX[m_.key] if m_.key == "crypto" else bset_.penny_max),
                             step=0.5 if m_.key == "crypto" else 1.0, key=f"bd_penny_{key}")
        r3.write("")
    elif rng == board.PRICE_RANGES[2]:
        lo = r2.number_input(f"Min price ({m_.currency})", min_value=0.0, value=0.0,
                             step=1.0 if m_.key == "psx" else 0.1, key=f"bd_lo_{key}")
        hi = r3.number_input(f"Max price ({m_.currency})", min_value=0.0, value=100.0 if m_.key == "psx" else 10.0,
                             step=5.0 if m_.key == "psx" else 1.0, key=f"bd_hi_{key}",
                             help="0 means no upper limit.")
        if hi and lo and hi < lo:
            st.warning("Max price is below min price, so nothing can match. Swap them.")
    thin_ = board.THIN_VALUE[m_.key]
    skip_thin = r4.checkbox(f"Hide thinly traded (under {m_.currency} {thin_ / 1e6:g}M a day)", value=False,
                            key=f"bd_thin_{key}",
                            help="20-day average traded value. Thin stocks fill badly and can gap past a stop.")
    all_rows = rows_
    rows_ = board.in_range(rows_, lo, hi or None, thin_ if skip_thin else None)
    if rng != board.PRICE_RANGES[0] or skip_thin:
        st.caption(f"{len(rows_)} of {len(all_rows)} scanned symbols in this range.")
    if rows_.empty:
        st.info("No scanned symbol in this price range.")
        return

    if rng == board.PRICE_RANGES[1]:
        pl = board.penny_list(rows_, hi, amt, cost, near, m_.key, m_.fractional)
        with st.container(border=True):
            n_plan = int((pl.quick_edge | pl.dip_edge).sum())
            st.markdown(f"**Penny stocks list** ({len(pl)} under {m_.currency} {hi:g}, {n_plan} with a plan "
                        "that has an edge)")
            pl = pl.assign(qe=np.where(pl.quick_edge, "Yes", "No"), de=np.where(pl.dip_edge, "Yes", "No"))
            st.dataframe(
                pl[["symbol", "close", "chg_pct", "label", "ready", "qt_setup", "qe", "dip_buy", "de", "avg_value",
                    "liquid", "qty"]],
                hide_index=True, width="stretch", height=min(38 * (len(pl) + 1) + 4, 420),
                column_config={
                    "symbol": "Symbol", "close": st.column_config.NumberColumn("Close", format="%.2f"),
                    "chg_pct": st.column_config.NumberColumn("Change", format="%+.2f%%"),
                    "label": "Signal", "ready": "Trade check", "qt_setup": "Setup today",
                    "qe": "Quick trade edge?", "dip_buy": st.column_config.NumberColumn("Dip buy at", format="%.2f"),
                    "de": "Dip order edge?",
                    "avg_value": st.column_config.NumberColumn(f"Avg traded/day ({m_.currency})", format="compact"),
                    "liquid": "Liquidity",
                    "qty": st.column_config.NumberColumn(f"{m_.unit.capitalize()} for the amount", format="%d")})
            st.caption("Penny stocks move a lot in percent terms, which is why their targets look big. They are "
                       "also easier to push around and often thinly traded: use limit orders, smaller amounts, "
                       "and check the Liquidity column before trusting a plan.")

    if quick:
        full = board.quick_board(rows_, amt, cost, m_.fractional)
    else:
        full = board.dip_board(rows_, amt, cost, near, m_.fractional, bset_.sl_pct)
    if full.empty:
        st.info("Nothing to show for this scan.")
        return
    b_ = board.view(full, plan_type, show)
    mup = saved.get("market_up")
    if quick and not b_.empty:
        b_ = board.validate(b_, m_.key, mup)
        if val_only:
            n_before = len(b_)
            b_ = board.tier_filter(b_, tier_)
            if b_.empty and n_before:
                st.warning(f"No {'validated' if tier_ == board.TIERS[0] else 'validated or momentum'} quick trade "
                           f"in this scan. {n_before} plan(s) failed a check: choose 'Every signal with an edge' to "
                           "see which check each one failed. If this scan was made with an older version, run the "
                           "briefing again so every check can be made.")
    if goal > 0 and not b_.empty:
        b_ = board.apply_goal(b_, plan_type, goal, cost, m_.key)
        n_all = len(b_)
        if only_ok:
            b_ = b_[b_.goal_ok]
        st.caption(f"TP set for {m_.currency} {goal:,.0f} profit after costs on {m_.currency} {amt:,.0f} per trade. "
                   + (f"{len(b_)} of {n_all} plans can reach it within their tested move." if only_ok else
                      "'Realistic?' shows whether each move is within the plan's tested target."))

    k1, k2, k3 = st.columns(3)
    k1.metric("Symbols scanned", len(all_rows) if len(all_rows) == len(rows_) else f"{len(rows_)} of {len(all_rows)}")
    if quick:
        k2.metric("Quick trades with an edge", int(full.edge.sum()), help=BOARD_HELP["edge"])
        fv_ = board.validate(full[full.edge], m_.key, saved.get("market_up"))
        k3.metric("Validated signals (pass every check)", int(fv_.valid.sum()) if len(fv_) else 0,
                  help="See 'Validated signals only' above the table for the list of checks.")
    else:
        k2.metric("Dip orders with an edge", int(full.edge.sum()),
                  help="Long-term uptrend, no Exit signal, 3+ completed past cycles and a total profit.")
        k3.metric(f"Within {near:g}% of today's price", int((full.edge & full.close_to).sum()))

    if b_.empty:
        st.info("No plan passes today. That's normal on many days: cash waiting for a better setup is fine."
                if show != board.SHOWS[2] else "Nothing to show.")
        return

    live_board_panel(key, b_, plan_type, m_)
    st.markdown("**Full board** (press 'Check today's live prices' above to add today's high, low and status)")

    live_store = st.session_state.setdefault("board_live", {})
    if check:
        with st.spinner(f"Checking {min(len(b_), 60)} live prices…"):
            live_store[(key, plan_type)] = live_many(m_.key, b_.symbol.head(60).tolist())
    live = live_store.get((key, plan_type))
    b_ = b_.copy()
    if live:
        b_["now"] = [live.get(s_, {}).get("price", np.nan) for s_ in b_.symbol]
        b_["t_low"] = [live.get(s_, {}).get("low", np.nan) for s_ in b_.symbol]
        b_["t_high"] = [live.get(s_, {}).get("high", np.nan) for s_ in b_.symbol]
        b_["status"] = [board.live_status(r_, plan_type, live.get(r_.symbol)) for r_ in b_.itertuples()]
    b_["edge_txt"] = np.where(b_.edge, "Yes", "No")
    b_["liquid"] = [board.liquidity(v, m_.key) for v in
                    (pd.to_numeric(b_.avg_value, errors="coerce") if "avg_value" in b_ else [np.nan] * len(b_))]
    num = lambda t: st.column_config.NumberColumn(t, format="%.2f")
    cur = m_.currency
    money_ = lambda t: st.column_config.NumberColumn(t, format="%.0f")
    live_cols = ["now", "t_low", "t_high", "status"] if live else []
    live_cfg = {"now": num("Now"), "t_low": num("Today low"), "t_high": num("Today high"), "status": "Status"}
    if quick:
        cols = ["symbol", "qt_setup", "edge_txt", "buy_how", "qt_entry", "qt_target", "qt_stop", "profit", "loss",
                "qt_tp_pct", "qt_p", "qt_avg", "qt_n", "qt_from", "liquid"] + live_cols \
            + (["why_not"] if show == board.SHOWS[2] else [])
        cfg = {"symbol": "Symbol", "qt_setup": "Setup today", "edge_txt": "Edge?", "buy_how": "Buy",
               "qt_entry": num("Buy near"), "qt_target": num("Sell at"), "qt_stop": num("Stop"),
               "profit": money_(f"Profit if target ({cur})"), "loss": money_(f"Loss if stopped ({cur})"),
               "qt_tp_pct": st.column_config.NumberColumn("Target", format="%+.2f%%"),
               "qt_p": st.column_config.NumberColumn("Target first", format="%.0f%%",
                                                     help="Share of past cases where the target came before the stop."),
               "qt_avg": st.column_config.NumberColumn("Avg result", format="%+.2f%%",
                                                       help="Average result per trade after costs, wins and losses."),
               "qt_n": st.column_config.NumberColumn("Past cases", format="%d"),
               "qt_from": "Based on", "liquid": "Liquidity", "why_not": "Why no edge", **live_cfg}
    else:
        cols = ["symbol", "edge_txt", "close", "dip_buy", "dip_gap", "dip_sell", "dip_stop", "profit", "loss",
                "dip_win", "dip_trades", "dip_past", "liquid"] + live_cols + (["why_not"] if show == board.SHOWS[2] else [])
        cfg = {"symbol": "Symbol", "edge_txt": "Edge?", "close": num("Close"), "dip_buy": num("Buy at (limit)"),
               "dip_gap": st.column_config.NumberColumn("From close", format="%+.1f%%"),
               "dip_sell": num("Sell at"), "dip_stop": num("Stop"),
               "profit": money_(f"Profit if sold ({cur})"), "loss": money_(f"Loss if stopped ({cur})"),
               "dip_win": st.column_config.NumberColumn("Past win rate", format="%.0f%%"),
               "dip_trades": st.column_config.NumberColumn("Past cycles", format="%d"),
               "dip_past": money_(f"Replay profit ({cur})"), "liquid": "Liquidity", "why_not": "Why no edge",
               **live_cfg}
    if "shariah" in b_:
        cols.insert(1, "shariah")
        cfg["shariah"] = "Shariah?"
    if quick and "checks_passed" in b_:
        cols.insert(cols.index("edge_txt") + 1, "checks_passed")
        cols.insert(cols.index("edge_txt") + 1, "tier")
        cfg["checks_passed"] = st.column_config.TextColumn("Checks", help="Validation checks passed.")
        cfg["tier"] = st.column_config.TextColumn("Signal type", help="Validated: passed every check. Momentum "
                                                  "(high risk): strong mover, target hit less often; use half size "
                                                  "and skip it if it opens at the upper limit.")
        if not val_only:
            cols.append("val_why")
            cfg["val_why"] = st.column_config.TextColumn("Why not validated", width="large")
    if "goal_ok" in b_:
        b_ = b_.assign(goal_txt=np.where(b_.goal_ok, "Within tested move", "Bigger than tested move"))
        cols.insert(cols.index("loss") + 1, "goal_txt")
        cfg["goal_txt"] = st.column_config.TextColumn("Realistic?", help="Is the move the profit goal needs within "
                                                      "the plan's tested target?")
    st.dataframe(b_[cols], hide_index=True, width="stretch", column_config=cfg,
                 height=min(38 * (len(b_) + 1) + 4, 640))

    if quick:
        n_open = int((b_.edge & (b_.qt_mode == "open")).sum())
        st.caption(f"'At the open' plans assume you buy near the open ({n_open} today); if it opens far from "
                   "'Buy near', the target and stop move with it by the same amounts. 'Above today's high' is a "
                   "buy-stop: no fill, no trade. Sell at the close if neither target nor stop is hit.")
    else:
        st.caption("Place the buy as a limit order. When it fills, place the sell (limit) and the stop at once. "
                   "A plan with 'From close' at or above 0% would fill at the open.")
    d1, d2 = st.columns(2)
    d1.download_button("Download this board (CSV)", b_[cols].to_csv(index=False).encode(),
                       file_name=f"mizan-board-{key.replace(':', '-')}.csv", mime="text/csv", key=f"bd_csv_{key}")
    ok_ = bool(mgr.channels.active())
    if d2.button("Send this board to my phone", key=f"bd_send_{key}", disabled=not ok_,
                 help=None if ok_ else "Set up ntfy, Telegram or WhatsApp first."):
        title = f"Mizan {'quick trades' if quick else 'dip orders'}: {len(b_)} ({datetime.now():%a %d %b})"
        lines = board.text(b_[b_.edge] if show != board.SHOWS[2] else b_, plan_type, cur, px, 15)
        st.write(alerts.send(mgr.channels, "\n".join(lines) or "Nothing to place today.", call=False,
                             title=title, priority=3, tags=["clipboard"]))


RESULT_TONE = {"Target hit": BUY, "Stop hit": SELL, "Stop (both touched)": SELL, "Closed at the close": TEXT,
               "Opened locked at the upper limit": WAIT,
               "Not triggered": MUTED, "Waiting": MUTED, "No data": MUTED}


def track_record(bset_: "briefing.Settings") -> None:
    """Every quick-trade signal, checked against the real next-session candle."""
    st.markdown("### Track record: did the signals really work?")
    st.caption("Every quick-trade signal with an edge is saved when a scan runs. Press the button to check each one "
               "against the real candle of the next session: did it reach the target, hit the stop, or end at the "
               "close? If target and stop were both touched the same day, it counts as a loss.")
    c1, c2, c3, c4 = st.columns([1.1, 1, 1, 1.3])
    go_ = c1.button("Check results with real prices", type="primary", key="tr_check")
    who = c2.radio("Signals", ["Validated signals", "Momentum (high risk)", "Small-profit day trades",
                               "All signals with an edge"], key="tr_who")
    amt_ = c3.number_input(f"Amount per trade ({mkt.currency})", 1_000.0 if not is_crypto else 10.0, 1e9,
                           float(bset_.capital), 5_000.0 if not is_crypto else 100.0, key="tr_amt")
    days = c4.select_slider("Period", [7, 30, 90, 365, 3650], 30, key="tr_days",
                            format_func=lambda x: "All" if x == 3650 else f"Last {x} days")
    if go_:
        bar = st.progress(0.0, text="Checking…")
        fetch_next = lambda mk_, sym_, after_: briefing.next_bar(
            mk_, sym_, after_, (lambda s__, y__: fetch(engine.CRYPTO if mk_ == "crypto" else engine.PSX, s__, y__)))
        j = briefing.journal_check(fetch_next, lambda i, n_, sym_: bar.progress(i / n_, text=f"{sym_} ({i}/{n_})"))
        bar.empty()
    else:
        j = briefing.journal()
    sm_j = [e for e in j if e["market"] == mkt.key and briefing._tier_of(e) == "Small profit" and e.get("result")
            and e["result"] not in ("Waiting", "No data")]
    if sm_j and mkt.key == "psx":
        with st.expander("Trades I actually took (for the circuit breaker)"):
            lab = lambda e: f'{e["date"]} {e["symbol"]} → {e["result"]}'
            opts = [lab(e) for e in sm_j]
            picked = st.multiselect("Mark the small-profit trades you took", opts,
                                    default=[lab(e) for e in sm_j if e.get("taken")], key="tr_taken")
            acct = st.number_input("My whole trading account (PKR)", 1_000.0, 1e10,
                                   float(bset_.account_size or 5 * bset_.capital), 10_000.0, key="tr_acct",
                                   help="The circuit breaker stops new trades after losing 2% of this in a day, 5% in "
                                        "a week or 8% in a month, or after 2 losses in a row.")
            if st.button("Save", key="tr_taken_save"):
                briefing.set_taken({(e["date"], e["symbol"]) for e in sm_j if lab(e) in picked})
                s2, _ = briefing.load()
                s2.account_size = acct
                briefing.save(s2)
                st.success("Saved.")
    cutoff = str((pd.Timestamp.now() - pd.Timedelta(days=days)).date())
    j = [e for e in j if e["market"] == mkt.key and e["date"] >= cutoff]
    if not j:
        st.info("No signals saved yet for this market. Run the briefing (it saves every quick-trade signal), "
                "then come back after the next session and press the button.")
        return
    tier_w = {"Validated signals": "Validated", "Momentum (high risk)": "Momentum (high risk)",
              "Small-profit day trades": "Small profit"}.get(who)
    vo = tier_w is not None
    sm = briefing.journal_summary(j, amt_, tier=tier_w)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Signals traded", sm["traded"],
              help=f"{sm['not_triggered']} had no fill: {sm['locked']} opened locked at the upper limit, the rest "
                   "were buy-stops that never triggered.")
    m2.metric("Target hit", f"{sm['hit_rate']:.0f}%" if sm["traded"] else "n/a",
              help=f"{sm['target']} target, {sm['stop']} stop, {sm['closed']} closed at the close.")
    m3.metric("Profitable", f"{sm['profitable']:.0f}%" if sm["traded"] else "n/a",
              help="Target hits plus trades that closed in profit.")
    m4.metric("Average per trade", f"{sm['avg']:+.2f}%" if sm["traded"] else "n/a", help="After costs.")
    m5.metric(f"Total ({mkt.currency})", f"{sm['money']:+,.0f}" if sm["traded"] else "n/a",
              help=f"If every signal was traded with {mkt.currency} {amt_:,.0f}.")
    if vo:
        sa = briefing.journal_summary(j, amt_)
        if sa["traded"] and sm["traded"]:
            st.caption(f"For comparison, all signals with an edge: target hit {sa['hit_rate']:.0f}%, average "
                       f"{sa['avg']:+.2f}% over {sa['traded']} trades.")
        elif sa["traded"]:
            st.caption(f"No {who.lower()} has a result yet. All signals with an edge: target hit "
                       f"{sa['hit_rate']:.0f}%, average {sa['avg']:+.2f}% over {sa['traded']} trades.")
    if tier_w == "Small profit":
        parts_ = []
        for g_ in ("A+", "A", "B"):
            sg_ = briefing.journal_summary([e for e in j if e.get("grade") == g_], amt_, tier="Small profit")
            if sg_["traded"]:
                parts_.append(f"grade {g_}: {sg_['traded']} trades, target {sg_['hit_rate']:.0f}%, "
                              f"avg {sg_['avg']:+.2f}%")
        if parts_:
            st.caption("By grade: " + " · ".join(parts_) + ". If A+ and A don't beat B over 30+ trades, the "
                       "grades aren't helping: use the safety checks alone.")
    keep_ = (lambda e: briefing._tier_of(e) == tier_w) if vo else (lambda e: briefing._tier_of(e) != "Small profit")
    tb = pd.DataFrame([e for e in j if keep_(e)])
    if tb.empty:
        st.caption(f"No {who.lower()} in this period yet.")
        return
    tb["tier"] = [briefing._tier_of(e) for e in tb.to_dict("records")]
    vol_ = pd.to_numeric(tb["v"], errors="coerce") if "v" in tb else pd.Series(np.nan, index=tb.index)
    tb["v"] = vol_
    want = amt_ / pd.to_numeric(tb.entry, errors="coerce")
    tb["fill"] = np.where(vol_.isna(), "", np.where(vol_ >= 2 * want, "Yes", "Thin: hard to fill"))
    tb = tb.sort_values(["date", "symbol"], ascending=[False, True])
    tb["money"] = pd.to_numeric(tb.ret, errors="coerce") / 100 * amt_
    tb["result"] = tb.result.replace("", "Not checked yet")
    if "grade" not in tb:
        tb["grade"] = ""
    cols = ["date", "day", "symbol", "tier", "grade", "setup", "checks", "entry", "tp", "stop", "o", "h", "l", "c",
            "result", "ret", "money", "v", "fill"] + ([] if vo else ["why"])
    tones = tb.result.map(RESULT_TONE).fillna(MUTED).tolist()
    sty = tb[cols].style.apply(lambda _: [f"color:{t}; font-weight:600" for t in tones], subset=["result"])
    n2 = lambda t: st.column_config.NumberColumn(t, format="%.2f")
    st.dataframe(sty, hide_index=True, width="stretch", height=min(38 * (len(tb) + 1) + 4, 560), column_config={
        "date": "Signal from", "day": "Traded on", "symbol": "Symbol", "setup": "Setup", "tier": "Signal type",
        "grade": "Grade",
        "v": st.column_config.NumberColumn("Volume", format="%d", help="Shares traded that session."),
        "fill": st.column_config.TextColumn("Could you fill?", help="Yes when the session traded at least twice "
                                            "the shares your amount buys."),
        "checks": "Checks", "entry": n2("Buy near"), "tp": n2("Target"), "stop": n2("Stop"), "o": n2("Open"),
        "h": n2("High"), "l": n2("Low"), "c": n2("Close"), "result": "Result",
        "ret": st.column_config.NumberColumn("Result %", format="%+.2f%%"),
        "money": st.column_config.NumberColumn(f"{mkt.currency}", format="%+.0f"),
        "why": st.column_config.TextColumn("Why not validated", width="large")})
    st.caption("A good record needs time: judge it after 30+ traded signals, not a handful. If the validated "
               "signals stop making money over a month, stop trading them until the record recovers.")


# ----------------------------------------------------------------------------
# Ready-made signals: the clock, the cards, the technical rating
# ----------------------------------------------------------------------------
def timing_strip(market_key: str, key: str) -> None:
    """Where we are in the trading day (Pakistan time) and what to do now."""
    tm = signals.timing(market_key)
    col = BUY if tm["open"] else MUTED
    st.markdown(f'<div class="tile" style="margin:.2rem 0 .6rem"><div class="small">Market timing · {tm["now"]} '
                f'Pakistan time · {html.escape(tm["next"])}</div><div class="tv" style="font-size:1.05rem;color:{col}">'
                f'{html.escape(tm["phase"])}</div><div class="small">{html.escape(tm["do"])}</div></div>',
                unsafe_allow_html=True)
    with st.expander("The whole day: when to place orders, when to enter, when to get out"):
        st.dataframe(pd.DataFrame(tm["windows"], columns=["From", "To", "Part of the day", "What to do"]),
                     hide_index=True, width="stretch", key=f"tm_tbl_{key}")
        st.caption("Pakistan time. " + ("PSX hours change now and then (Fridays, Ramadan, half days): confirm with "
                                        "your broker and edit PSX_HOURS at the top of signals.py."
                                        if market_key == "psx" else
                                        "Crypto never closes; these are the hours when volume is usually low or high."))


def signal_card_html(r, unit: str) -> str:
    kind_col = {"Swing": BUY, "Day trade": BUY, "Momentum (high risk)": WAIT, "Scalp (same day)": BUY}.get(r.kind, BUY)
    ta_col = TONE[signals.ta_tone(r.ta_label)] if r.ta_label else MUTED
    lvl = lambda a, b, c_=None: (f'<div class="lvl"><span>{a}</span><span'
                                 + (f' style="color:{c_}"' if c_ else "") + f'>{b}</span></div>')
    entry = px(r.entry_lo) if r.entry_lo == r.entry_hi else f"{px(r.entry_lo)} – {px(r.entry_hi)}"
    take = getattr(r, "take", None)
    badge = "" if take is None else (
        f' · <b style="color:{BUY}">TAKE TODAY</b>' if take else
        f' · <b style="color:{WAIT}">SKIP TODAY</b> ({html.escape(str(getattr(r, "skip_why", "")))})')
    near_ = getattr(r, "tier", signals.TIER_FULL) == signals.TIER_NEAR
    if near_:
        kind_col = WAIT
    out = (f'<div class="meta">{html.escape(r.kind)} · strength {r.strength:.0f}/100 ({r.rating}){badge}</div>'
           f'<div class="status" style="color:{kind_col}">BUY {html.escape(str(r.symbol))}'
           + (' <span style="font-size:.7em">· best available, half size</span>' if near_ else "") + '</div>'
           + lvl("Entry", entry)
           + lvl("Take profit (TP)", f"{px(r.tp1)} ({r.tp1_pct:+.1f}%)", BUY)
           + (lvl("TP2 (rest of the position)", px(r.tp2), BUY) if np.isfinite(r.tp2) else "")
           + lvl("Stop loss (SL)", f"{px(r.sl)} ({r.sl_pct:+.1f}%)", SELL)
           + (lvl("Reward : risk", f"{r.rr:.1f}") if np.isfinite(r.rr) else "")
           + (lvl("Tested: target first", f"{r.p:.0f}% of {int(r.n)}") if np.isfinite(r.p) and r.n else "")
           + (lvl("Needs to break even", f"{r.breakeven:.0f}% wins",
                  SELL if np.isfinite(r.margin) and r.margin < 0 else None) if np.isfinite(r.breakeven) else "")
           + (lvl("Technical rating", html.escape(r.ta_label), ta_col) if r.ta_label else "")
           + (lvl("Size", f"{r.qty:,.6g}") + lvl("At TP / at SL", f"+{unit} {r.profit:,.0f} / -{unit} {abs(r.loss):,.0f}")
              if r.qty and np.isfinite(r.profit) and np.isfinite(r.loss) else "")
           + f'<div class="small" style="margin-top:.5rem"><b>How:</b> '
             f'{html.escape(r.entry_how.format(lo=px(r.entry_lo), hi=px(r.entry_hi)))}.<br><b>When:</b> '
             f'{html.escape(r.when)}<br><b>Hold:</b> {html.escape(r.hold)}.'
           + (f"<br>{html.escape(r.note)}" if r.note else "") + "</div>")
    return out


def signals_panel(last: dict, s_: "briefing.Settings") -> None:
    """Today's ready-made signals from the latest scan: entry, TP, SL, size and when to act."""
    st.markdown("### Today's signals: entry, take profit, stop loss")
    timing_strip(last.get("market", mkt.key), "sig")
    rows_ = pd.DataFrame(last.get("rows") or [])
    mk_ = last.get("market", mkt.key)
    unit = "USD" if mk_ == "crypto" else "PKR"
    try:
        cards = briefing.signal_cards(rows_, s_, mk_, last.get("market_up"), last.get("model"))
    except Exception as e:
        st.warning(f"The signals couldn't be built from this scan ({type(e).__name__}). Run the briefing again.")
        return
    if cards.empty:
        st.info("No plan in this scan has a tested edge, not even at half size. That is an answer too: no trade "
                "today. Scan a bigger list (KMI All Share covers every Shariah stock) to find more.")
        wl_ = signals.watchlist(rows_, px, max(s_.watch_n, 5))
        if wl_:
            st.markdown("**" + wl_[0] + "**\n" + "\n".join(wl_[1:]))
        return
    f1, f2, f3 = st.columns([2, 1, 1])
    kinds_have = [k_ for k_ in signals.KINDS if (cards.kind == k_).any()]
    kinds = f1.multiselect("Signal types", kinds_have, default=kinds_have, key="sg_kinds",
                           help="Swing: days to weeks. Day trade: bought and sold in one session. Momentum: strong "
                                "movers, hit less often, half size. Scalp: small same-day target with a tight stop.")
    one = f2.toggle("One per symbol", value=True, key="sg_one", help="Show only each symbol's strongest plan.")
    strong = f3.toggle("Strong and good only", value=False, key="sg_strong",
                       help=f"Hide signals with a strength under {signals.GOOD:g}.")
    v_ = cards[cards.kind.isin(kinds)]
    n_full_ = int((v_.tier == signals.TIER_FULL).sum())
    if (v_.tier == signals.TIER_NEAR).any():
        near_on = st.toggle(f"Show best available trades too ({int((v_.tier == signals.TIER_NEAR).sum())}): a tested "
                            "edge that missed a quality check, half size", value=True, key="sg_near",
                            help="Without these, most days say 'no signal'. They have a positive tested result after "
                                 "costs and a hit rate at or above break-even, but missed one to three quality checks "
                                 "(named on each card). They lose more often than the strict signals.")
        if not near_on:
            v_ = v_[v_.tier == signals.TIER_FULL]
        elif not n_full_:
            st.warning("No signal passed every check in this scan. The trades below are the best available: each "
                       "has a tested edge but missed a check. Half size, and always place the stop.")
    acct_ = briefing.account_of(s_)
    plan_ = signals.budget(v_, acct_, s_.max_risk_pct, s_.max_trades)       # which ones to take today
    line_ = signals.budget_line(plan_, unit, acct_, s_.max_risk_pct, s_.max_trades)
    if one:
        v_ = plan_
    else:
        v_ = v_.assign(also="").merge(plan_[["symbol", "kind", "take", "skip_why"]], on=["symbol", "kind"], how="left")
        v_["skip_why"] = v_.skip_why.fillna("the symbol's stronger plan comes first")
        v_["take"] = v_["take"].fillna(False).astype(bool)
    if strong:
        v_ = v_[v_.strength >= signals.GOOD]
    if v_.empty:
        st.caption("Nothing matches these filters.")
        return
    if line_:
        (st.success if plan_["take"].any() else st.warning)(
            line_ + " Change the limits in Automatic briefings, below.")
    top = list(v_.head(3).itertuples())
    for col_, r in zip(st.columns(len(top)), top):
        with col_, st.container(border=True):
            st.markdown(signal_card_html(r, unit), unsafe_allow_html=True)
    num = lambda t: st.column_config.NumberColumn(t, format="%.4g")
    pct = lambda t: st.column_config.NumberColumn(t, format="%+.1f%%")
    st.dataframe(v_[["take", "symbol", "kind", "tier", "strength", "ta_label", "entry_lo", "entry_hi", "tp1", "tp2", "sl",
                     "tp1_pct", "sl_pct", "rr", "p", "breakeven", "qty", "profit", "loss", "missed"]],
                 hide_index=True, width="stretch", key="sg_table", column_config={
                     "take": st.column_config.CheckboxColumn("Take today", help="Inside today's risk budget."),
                     "breakeven": st.column_config.NumberColumn(
                         "Needs to break even", format="%.0f%%",
                         help="The win rate this TP and SL need, from the highest price you'd pay, after costs. "
                              "Compare it with 'Tested: target first'."),
                     "symbol": "Symbol", "kind": "Type", "tier": "Tier",
                     "missed": st.column_config.TextColumn("Missed checks", width="large"),
                     "strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=100, format="%.0f"),
                     "ta_label": "Technical rating", "entry_lo": num("Entry from"), "entry_hi": num("Entry up to"),
                     "tp1": num("TP"), "tp2": num("TP2"), "sl": num("SL"), "tp1_pct": pct("TP %"), "sl_pct": pct("SL %"),
                     "rr": st.column_config.NumberColumn("Reward:risk", format="%.1f"),
                     "p": st.column_config.NumberColumn("Tested: target first", format="%.0f%%"),
                     "qty": st.column_config.NumberColumn("Size", format="%.6g"),
                     "profit": st.column_config.NumberColumn(f"At TP ({unit})", format="%.0f"),
                     "loss": st.column_config.NumberColumn(f"At SL ({unit})", format="%.0f")})
    st.caption(f"{len(v_)} signal{'s' if len(v_) != 1 else ''}, strongest first. TP %, SL % and the money are worked "
               "from the highest price you'd pay, after costs. Strength ranks the signals (checks passed, edge "
               "margin, technical rating, market trend); it is not the chance of winning. The tested hit rate is how "
               "often the target came before the stop on similar past days; 'needs to break even' is the win rate "
               "that TP and SL require. A close target with a far stop wins often and can still lose money."
               + ("" if (cards.ta_label != "").any() else " Run the briefing again to add the technical rating."))
    if st.button("Send these signals to my phone", key="sg_send", disabled=not mgr.channels.active(),
                 help=None if mgr.channels.active() else "Set up a phone channel first (Get Mizan on your phone, below)."):
        body = "\n".join(signals.text(cards[cards.kind.isin(kinds)], unit, px, max(s_.signals_n, 5), acct_,
                                      s_.max_risk_pct, s_.max_trades))
        st.success("Sent: " + "; ".join(alerts.send(mgr.channels, body.split("\n", 1)[1], call=False,
                                                    title=body.split("\n", 1)[0], priority=3,
                                                    tags=["chart_with_upwards_trend"])))


def ta_card(frame: pd.DataFrame) -> None:
    """Automatic technical-analysis recommendation for the chosen symbol."""
    votes = signals.ta_votes(frame)
    if not votes:
        return
    ta = signals.ta_rating(frame)
    col = TONE[signals.ta_tone(ta["ta_label"])]
    pin = (ta["ta_score"] + 1) / 2 * 100
    with st.container(border=True):
        st.markdown(
            f'<div class="meta">Technical rating for {pair} (automatic: 12 moving averages + 8 oscillators)</div>'
            f'<div class="status" style="color:{col}">{ta["ta_label"]}</div>'
            f'<div class="meter"><div class="pin" style="left:{pin:.1f}%"></div></div>'
            '<div class="scale"><span>Strong sell</span><span>Sell</span><span>Neutral</span><span>Buy</span>'
            '<span>Strong buy</span></div>'
            f'<div class="lvl" style="margin-top:.6rem"><span>Moving averages</span><span>{ta["ta_ma"]}</span></div>'
            f'<div class="lvl"><span>Oscillators</span><span>{ta["ta_osc"]}</span></div>'
            f'<div class="small" style="margin-top:.4rem">A second opinion next to Mizan\'s own signal '
            f'({label}, {snap["score"]:+.1f}). When the two agree, the signal is stronger; when they disagree, '
            'trade smaller or wait. Mizan is long-only: "Sell" means don\'t buy, or consider exiting.</div>',
            unsafe_allow_html=True)
        with st.expander("Every indicator's vote"):
            word = {1: "Buy", 0: "Neutral", -1: "Sell"}
            st.dataframe(pd.DataFrame([dict(Group="Moving average" if g == "ma" else "Oscillator", Indicator=n_,
                                            Value=v_, Vote=word[x]) for g, n_, v_, x in votes]),
                         hide_index=True, width="stretch", key="ta_votes_tbl",
                         column_config={"Value": st.column_config.NumberColumn("Value", format="%.4g")})


def order_board(bset_: "briefing.Settings") -> None:
    boards = briefing.load_boards()
    st.markdown("### Order board: what to place for the next session")
    if not boards:
        st.info("The board fills in from the morning briefing. Run the briefing above (choose KMI All Share in the "
                "sidebar to cover every Shariah stock), then come back here.")
        return
    c1, c2, c3 = st.columns([1, 1.4, 1])
    plan_type = c1.radio("Plan type", board.PLAN_TYPES, index=1, key="bd_plan", help=BOARD_HELP["plan"])
    show = c2.radio("Board shows", board.SHOWS, index=1, key="bd_show", horizontal=True, help=BOARD_HELP["show"])
    near = c3.slider("Dip order 'close' means within (%)", 0.5, 10.0, float(bset_.dip_near_pct), 0.5, key="bd_near",
                     disabled=plan_type != board.PLAN_TYPES[0])
    here = f"{mkt.key}:{uni_name}"
    keys = sorted(boards, key=lambda k_: (k_ != here, k_))
    nice = lambda n_: "All PSX stocks" if n_ == data.ALL_PSX else n_
    labels = [f"{(engine.CRYPTO if k_.startswith('crypto') else engine.PSX).name}: {nice(k_.split(':', 1)[1])} (daily)"
              for k_ in keys]
    for k_, tab_ in zip(keys, st.tabs(labels)):
        with tab_:
            board_tab(k_, boards[k_], plan_type, show, near, bset_)

if is_open(tab_today):
    with tab_today:
        # ---- the decision for the chosen symbol --------------------------------------------------
        p0 = live_pats[0] if live_pats else None
        half_ok = (ready.tone == "wait" and snap["score"] >= engine.BUY and plan.grade != "No trade"
                   and not (p0 is not None and p0.status == "down"))
        if ready.tone == "buy":
            word, wcol = "BUY TODAY", BUY
        elif half_ok:
            # A Buy signal with no failed check, only cautions. This used to say WAIT.
            word, wcol = "BUY, HALF SIZE", BUY
        elif tone == "sell" or (p0 is not None and p0.status == "down"):
            word, wcol = "AVOID / EXIT", SELL
        else:
            word, wcol = "WAIT", WAIT
        dip_today = cycles.run(d, account, 4.0, 3.0, 8.0, 20, 20, "dip", True, True, mkt.cost_per_side * 100, 1,
                               mkt.fractional)
        todo = []
        if word == "BUY TODAY":
            todo += [f"Buy {plan.units:,.6g} {mkt.unit} between <b>{px(plan.entry_zone[0])}</b> and "
                     f"<b>{px(plan.entry_zone[1])}</b>, or on a trade above {px(plan.buy_above)} for confirmation"
                     + (" (today's high already ran past the chase line, so only buy a pullback into the zone)"
                        if plan.trigger_conflict else "") + ".",
                     f"Place the stop-loss at <b>{px(plan.stop)}</b> as soon as you're filled.",
                     f"Sell half at Target 1 <b>{px(plan.target1)}</b>, then trail the rest toward {px(plan.target2)}."]
        elif word == "BUY, HALF SIZE":
            half_u = plan.units / 2 if mkt.fractional else float(int(plan.units / 2))
            cautions = [n_ for n_, st_, _ in ready.checks if st_ == "warn"]
            todo += [f"The signal is a Buy and no check fails, but {len(cautions)} need care: "
                     + ", ".join(cautions).lower() + ". So take <b>half</b> the normal size.",
                     f"Buy {half_u:,.6g} {mkt.unit} between <b>{px(plan.entry_zone[0])}</b> and "
                     f"<b>{px(plan.entry_zone[1])}</b>"
                     + (" (only on a pullback into the zone: today's high already ran past the chase line)"
                        if plan.trigger_conflict else f", or on a trade above {px(plan.buy_above)} for confirmation") + ".",
                     f"Place the stop-loss at <b>{px(plan.stop)}</b> as soon as you're filled.",
                     f"Sell half at Target 1 <b>{px(plan.target1)}</b>, move the stop to your buy price, then trail the "
                     f"rest toward {px(plan.target2)}."]
        elif word == "WAIT":
            if snap["score"] < engine.BUY:
                todo.append(f"No buy yet: the signal is {label} ({snap['score']:+.1f}); a Buy needs +{engine.BUY:g}.")
                if tone != "sell" and np.isfinite(plan.buy_above):
                    todo.append(f"Price to watch: a trade above <b>{px(plan.buy_above)}</b> (today's high) is the first "
                                "sign buyers are back. Set an alert there and check this screen again when it rings.")
            else:
                fails = [n_ for n_, st_, _ in ready.checks if st_ == "fail"]
                todo.append("The signal is a Buy, but these checks fail: " + ", ".join(fails).lower() + ".")
            if p0 is not None and p0.status == "forming" and p0.bias >= 0 and np.isfinite(p0.trigger_up):
                todo.append(f"Watch the {p0.name.lower()}: a close above <b>{px(p0.trigger_up)}</b> would be an "
                            "upward breakout.")
            if dip_today.filter_ok and np.isfinite(dip_today.next_buy) and dip_today.total > 0:
                todo.append(f"Or place a dip-buy order at <b>{px(dip_today.next_buy)}</b> "
                            f"({(dip_today.next_buy / last.close - 1) * 100:+.1f}%), sell at "
                            f"{px(dip_today.next_buy * 1.03)} (Plan & trade → Profit planner → Repeat).")
            todo.append("Otherwise nothing to do today. Not trading is a decision too.")
        else:
            todo.append("Don't buy it today.")
            todo.append(f"If you hold it: sell, or at least keep a stop at <b>{px(plan.trailing)}</b> (the trailing stop).")
            if p0 is not None and p0.status == "down":
                todo.append(f"The {p0.name.lower()} broke down; its textbook target is {px(p0.target)}.")
        nm = news_mood.get("company") if news_tbl else None
        pat_txt = ("None" if p0 is None else f"{p0.name}" + (" (forming)" if p0.status == "forming" else
                                                              f" (broke {'up' if p0.status == 'up' else 'down'})"))
        t1_, t2_ = st.columns([1.15, 1])
        with t1_, st.container(border=True):
            st.markdown(
                f'<div class="meta">Today for {pair} · close {px(last.close)}</div>'
                f'<div class="sigword" style="color:{wcol}">{word}</div>'
                f'<p class="small">{ready.summary}</p>'
                + "".join(f'<div class="reason"><b style="flex:0 0 1.4rem;color:{wcol}">{k_}.</b><span>{t_}</span></div>'
                          for k_, t_ in enumerate(todo, 1))
                + '<div class="tiles" style="margin-top:.8rem">'
                + "".join(f'<div class="tile"><div class="small">{a_}</div><div class="tv" style="color:{c_};'
                          f'font-size:1.05rem">{b_}</div></div>' for a_, b_, c_ in [
                    ("Signal", f"{label} ({snap['score']:+.1f})", TONE[tone]),
                    ("Trade check", f"{ready.passed}/{ready.total} pass", TONE[ready.tone]),
                    ("Chart pattern", pat_txt, TONE[{1: "buy", -1: "sell", 0: "wait"}[p0.bias]] if p0 else MUTED),
                    ("News", nm.label if nm else "Off", TONE[nm.tone] if nm else MUTED)])
                + "</div>", unsafe_allow_html=True)
            st.caption("Details: Analysis → Signal, Trade check, Chart patterns. Planning: Plan & trade.")
        with t2_, st.container(border=True):
            z_td = zoom_control("today", "3M")
            fig_t = today_chart()
            apply_zoom(fig_t, d[d.date >= d.date.max() - pd.DateOffset(months=24)], z_td,
                       future_dates(d.date.iloc[-1], 10)[-1],
                       extra=[plan.stop, plan.target1] if ready.tone == "buy" or half_ok else ())
            st.plotly_chart(fig_t, width="stretch", config=CHART_CFG)
        ta_card(d)

        # ---- the market briefing -----------------------------------------------------------------
        st.markdown("### Morning and evening briefing")
        bset, blast = briefing.load()
        bset_view = briefing.Settings(**{**briefing.asdict(bset), "market": mkt.key,
                                         "universe": uni_name if not is_crypto else bset.universe,
                                         "crypto_list": crypto_key if is_crypto else bset.crypto_list})
        b1, b2, b2e, b3 = st.columns([1, 1, 1.1, 1.6])
        run_now = b1.button("Run the briefing now", type="primary", key="br_run")
        send_ok = bool(mgr.channels.active())
        send_now = b2.button("Run and send to my phone", key="br_send", disabled=not send_ok,
                             help=None if send_ok else "Set up Telegram or WhatsApp in Plan & trade → Day & swing trade.")
        eve_now = b2e.button("Evening review + plan for tomorrow", key="br_eve",
                             help="Checks how the last scan's plans did today (TP hit, stop hit, still open) against "
                                  "today's live high and low, then runs a fresh scan for the next session."
                                  + ("" if send_ok else " Set up a phone channel to also receive it as a message."))
        b3.caption(f"Scans all {len(universe)} "
                   f"{'coins (' + uni_name + ')' if is_crypto else 'stocks in ' + ('all of PSX' if uni_name == data.ALL_PSX else uni_name)}"
                   " with every check: Ready to buy, quick trades for the next session, patterns about to break, "
                   "dip-buy orders, and what to avoid.")
        if eve_now:
            bar = st.progress(0.0, text="Checking today's result…")
            prog = lambda i, n_, sym_: bar.progress(i / n_, text=f"Scanning for tomorrow: {sym_} ({i}/{n_})")
            fetch_ = lambda sym_, y_: fetch(mkt, sym_, y_)
            bench_ = lambda y_: fetch_bench(mkt, y_) if use_market else None
            b_, text_, sent_ = briefing.run_evening(bset_view, mgr.channels, fetch_, bench_, list(universe), prog)
            bar.empty()
            if send_ok:
                st.success("Sent: " + "; ".join(sent_))
            blast = dict(when=b_.when, market=b_.market, universe=b_.universe, rows=b_.rows, failed=b_.failed,
                         market_up=b_.market_up, news=b_.news, model=b_.model, text=text_, kind="evening")
        if run_now or send_now:
            bar = st.progress(0.0, text="Starting…")
            prog = lambda i, n_, sym_: bar.progress(i / n_, text=f"Checked {sym_} ({i}/{n_})")
            fetch_ = lambda sym_, y_: fetch(mkt, sym_, y_)
            bench_ = lambda y_: fetch_bench(mkt, y_) if use_market else None
            if send_now:
                b_, text_, sent_ = briefing.run_and_send(bset_view, mgr.channels, fetch_, bench_, list(universe), prog)
                st.success("Sent: " + "; ".join(sent_))
            else:
                b_ = briefing.run(bset_view, fetch_, bench_, list(universe), prog)
                text_ = briefing.compose(b_, bset_view)
                briefing.save(bset, dict(when=b_.when, market=b_.market, universe=b_.universe, rows=b_.rows,
                                         failed=b_.failed, market_up=b_.market_up, news=b_.news, model=b_.model, text=text_, sent=[]))
            bar.empty()
            blast = dict(when=b_.when, market=b_.market, universe=b_.universe, rows=b_.rows, failed=b_.failed,
                         market_up=b_.market_up, news=b_.news, model=b_.model, text=text_)
        if blast and blast.get("market") == mkt.key and blast.get("rows"):
            signals_panel(blast, bset_view)
            st.markdown("#### Details: every section the signals were picked from")
            briefing_view(blast, bset_view)
            with st.expander("The message as it's sent"):
                st.code(blast.get("text", ""), language=None)
        else:
            st.info("No briefing yet for this market. Run it now, or switch on the automatic morning briefing below.")

        order_board(bset)
        track_record(bset)

        with st.expander("Get Mizan on your phone (app icon + notifications)",
                         expanded=not mgr.channels.ntfy_topic):
            if "ntfy_suggest" not in st.session_state:
                import secrets as _sec
                st.session_state["ntfy_suggest"] = f"mizan-{_sec.token_hex(5)}"
            topic = mgr.channels.ntfy_topic or st.session_state["ntfy_suggest"]
            st.markdown(f"""
**1. App icon.** Open your online Mizan link on the phone (see DEPLOY.md). Android Chrome: **⋮ → Add to
Home screen**. iPhone Safari: **Share → Add to Home Screen**. Mizan now opens from its own icon, full screen.

**2. Notifications in your notification bar.** Install the free **ntfy** app (Play Store / App Store).
Tap **+**, and subscribe to this topic:

`{topic}`

Keep the name private: anyone who knows it could read your notifications. No account or key needed.

**3. Tell Mizan the topic.** Online: add `NTFY_TOPIC = "{topic}"` and `MIZAN_APP_URL = "your Mizan link"` to
the app's Secrets and to the GitHub secrets (DEPLOY.md). For now, the button below uses it straight away.

Then the morning report (signals, news, patterns, dip orders) and every alert (dip reached, target, stop,
breakout) arrive as notifications. Tap one to read it in full; **Open Mizan** opens the app.
""")
            n1, n2 = st.columns(2)
            if n1.button("Use this topic and send a test notification", key="nt_test"):
                c0 = mgr.channels
                mgr.channels = alerts.Channels(c0.tg_token, c0.tg_chat, c0.call_user, c0.wa_phone, c0.wa_key,
                                               topic, c0.ntfy_server, c0.app_url)
                st.write(alerts.notify(mgr.channels, f"Notifications for Mizan are working. Close of {pair}: "
                                                     f"{px(last.close)}, signal {label}.", "Mizan test", 3,
                                       ["white_check_mark"]))
            n2.caption("Didn't arrive? In the ntfy app, check you subscribed to exactly the same topic, and that "
                       "notifications for ntfy are allowed in your phone's settings.")

        with st.expander("Automatic briefings: morning" + (" ON" if bset.enabled else " off") + ", evening"
                         + (" ON" if bset.evening_enabled else " off")):
            a1, a2, a3 = st.columns(3)
            en = a1.toggle("Send it every morning", value=bset.enabled, key="br_en")
            tm = a1.time_input("At (Pakistan time)", value=datetime.strptime(bset.time, "%H:%M").time(),
                               step=300, key="br_time")
            ev_en = a1.toggle("Send an evening briefing too", value=bset.evening_enabled, key="br_ev_en",
                              help="After the close: how today's plans did (TP hit, stop hit, still open, with money) "
                                   "and the plan for the next session.")
            ev_tm = a1.time_input("Evening at (Pakistan time)", value=datetime.strptime(bset.evening_time, "%H:%M").time(),
                                  step=300, key="br_ev_time", help="PSX closes at 15:30. 16:30 gives the data time to settle.")
            vo_ = a3.toggle("Quick trades: validated signals only", value=bset.validated_only, key="br_val",
                            help="Send only quick trades that pass every validation check.")
            mo_ = a3.toggle("Also send momentum (high-risk) signals", value=bset.include_momentum, key="br_mom",
                            help="Strong movers in their own section, e.g. stocks that may run to the upper limit.")
            nm_ = a3.toggle("Also show best available trades (half size)", value=bset.near_miss, key="br_near",
                            help="When few or no signals pass every check, list the plans that still have a tested edge "
                                 "after costs but missed one to three quality checks. Half size, missed checks named.")
            stp_ = a3.selectbox("Small-profit day trades: target", board.TARGET_CHOICES,
                                index=board.TARGET_CHOICES.index(f"+{bset.small_tp_pct:g}%")
                                if bset.small_tp_pct and f"+{bset.small_tp_pct:g}%" in board.TARGET_CHOICES else 0,
                                key="br_stp")
            goal_ = a3.number_input("Quick trades: profit goal per trade (0 = tested target)", 0.0, 1e7,
                                    float(bset.profit_goal), 100.0, key="br_goal",
                                    help="e.g. 500 or 1000 PKR. The briefing then sets each TP for that profit after costs "
                                         "and lists only the trades where that move is realistic.")
            mk_ = a2.radio("Market", ["psx", "crypto"], index=0 if bset.market == "psx" else 1,
                           format_func=lambda x: "PSX" if x == "psx" else "Crypto", key="br_mkt", horizontal=True)
            un_ = a2.radio("List", list(data.PSX_UNIVERSES.values()),
                           index=list(data.PSX_UNIVERSES.values()).index(bset.universe)
                           if bset.universe in data.PSX_UNIVERSES.values() else 0,
                           key="br_uni", horizontal=True, disabled=mk_ == "crypto",
                           format_func=lambda x: {"ALL": "All PSX (Shariah + non-Shariah)"}.get(x, x))
            cl_ = a2.radio("Coin list", list(data.CRYPTO_LISTS.values()),
                           index=list(data.CRYPTO_LISTS.values()).index(bset.crypto_list)
                           if bset.crypto_list in data.CRYPTO_LISTS.values() else 0,
                           format_func=lambda x: {v: k for k, v in data.CRYPTO_LISTS.items()}[x],
                           key="br_clist", disabled=mk_ != "crypto")
            cap_ = a3.number_input("Amount per trade (for share counts)", 1_000.0, 1e9, float(bset.capital), 10_000.0,
                                   key="br_cap")
            dp_ = a3.slider("Dip-buy order: % below the 20-day high", 1.0, 15.0, float(bset.dip_pct), 0.5, key="br_dip")
            tp_ = a3.slider("Dip-buy order: take profit %", 0.5, 20.0, float(bset.tp_pct), 0.5, key="br_tp")
            pn_on = a1.toggle("Include penny stocks", value=bset.penny_section, key="br_pn_on")
            sg_on = a1.toggle("Start with today's signals (entry, TP, SL)", value=bset.signals_top, key="br_sig",
                              help="The strongest ready-made signals go at the top of the message, each with entry, "
                                   "take profit, stop loss, size and when to act.")
            tm_on = a1.toggle("Add the market timing clock", value=bset.timing_section, key="br_tm",
                              help="A short list of the day's windows: when to place orders, enter and get out.")
            sg_n = a2.slider("Signals in the message", 3, 10, int(bset.signals_n), 1, key="br_sig_n")
            acct_in = a3.number_input("My whole trading account", 1_000.0, 1e10,
                                      float(bset.account_size or 5 * bset.capital), 10_000.0, key="br_acct",
                                      help="Used for the daily risk budget and the circuit breaker.")
            rb_ = a3.slider("Risk budget: most I can lose in a day (% of account)", 0.5, 5.0, float(bset.max_risk_pct), 0.5,
                            key="br_rb", help="Signals are taken strongest first until the money lost, if every stop were "
                                              "hit, reaches this share of the account. The rest are marked 'skip today'.")
            mt_ = a3.slider("Most new trades a day", 1, 10, int(bset.max_trades), 1, key="br_mt")
            pn_ = a2.number_input("Penny means under (PKR)", 1.0, 1000.0, float(bset.penny_max), 1.0, key="br_pn")
            if st.button("Save briefing settings", key="br_save"):
                ns = briefing.Settings(**{**briefing.asdict(bset), "enabled": en, "time": tm.strftime("%H:%M"),
                                          "market": mk_, "universe": un_, "capital": cap_, "dip_pct": dp_,
                                          "tp_pct": tp_, "penny_section": pn_on, "penny_max": pn_,
                                          "crypto_list": cl_, "profit_goal": goal_, "evening_enabled": ev_en,
                                          "evening_time": ev_tm.strftime("%H:%M"), "validated_only": vo_,
                                          "include_momentum": mo_, "near_miss": nm_, "signals_top": sg_on,
                                          "timing_section": tm_on,
                                          "signals_n": int(sg_n), "account_size": float(acct_in),
                                          "max_risk_pct": float(rb_), "max_trades": int(mt_),
                                          "small_tp_pct": 0.0 if stp_ == board.TARGET_CHOICES[0]
                                          else float(stp_.strip("+%"))})
                briefing.save(ns)
                days = " on weekdays." if mk_ == "psx" else " every day."
                st.success("Saved." + (f" Morning at {ns.time} PKT{days}" if en else "")
                           + (f" Evening at {ns.evening_time} PKT{days}" if ev_en else ""))
            chans = mgr.channels.active()
            st.caption(f"Status: {sched.status}. Sends to: {', '.join(chans) if chans else 'no channel set up yet'}.")
            st.caption("It runs while this app's server is running. To get it even when the app is closed, schedule "
                       "`python briefing.py --send` (morning) and `python briefing.py --evening --send` (evening) "
                       "with Windows Task Scheduler (or cron), or use the GitHub workflow, and put "
                       "your Telegram / WhatsApp keys in the environment (see the README). Channels typed into the "
                       "app are kept only until the app restarts; for daily use, set them in the environment.")

scan_id = (mkt.key, uni_name, use_market, years)

if is_open(top_an, tab_sig):
    with tab_sig:
        if snap["data_mode"] != "full":
            st.info(f"**New listing mode**: {snap['trading_days']} bars of history. "
                    f"{engine.MODE_TEXT[snap['data_mode']]}")
        left, right = st.columns([1.15, 1])
        with left, st.container(border=True):
            pin = (snap["score"] + 10) / 20 * 100
            chg = snap["change_pct"] or 0
            st.markdown(
                f'<div class="meta">{pair} closed at <b>{mkt.currency} {px(last.close)}</b> '
                f'({chg:+.2f}%) on {snap["date"]}</div>'
                f'<div class="sigword" style="color:{TONE[tone]}">{label}</div>'
                f'<div class="meta">Signal score {snap["score"]:+.1f} on a scale from −10 to +10</div>'
                f'<div class="meter"><div class="pin" style="left:{pin:.1f}%"></div></div>'
                f'<div class="scale"><span>Exit</span><span>Wait</span><span>Buy</span></div>',
                unsafe_allow_html=True,
            )
            bars = ""
            for name, pts, mx in engine.pillars(d):
                w = abs(pts) / mx * 50
                pos = f"left:50%;width:{w:.0f}%" if pts >= 0 else f"left:{50 - w:.0f}%;width:{w:.0f}%"
                bars += (f'<div class="pil"><span>{name}</span><div class="track"><div class="mid"></div>'
                         f'<div class="fill" style="{pos};background:{BUY if pts > 0 else SELL}"></div></div>'
                         f'<span>{pts:+.0f}/{mx}</span></div>')
            checks = [("Fresh trigger", bool(last.trigger)),
                      ("Long-term uptrend", not bool(last.g_downtrend)),
                      ("Weekly trend not down", not bool(last.g_weekly_down)),
                      ("Not overstretched", not bool(last.g_extended)),
                      ("Liquid enough", not bool(last.g_illiquid))]
            if snap["market_up"] is not None:
                checks.append(("Market supportive", snap["market_up"]))
            chips = "".join(f'<span class="chip" style="color:{BUY if ok else SELL}">{"✓" if ok else "✕"} {t}</span>'
                            for t, ok in checks)
            st.markdown(f'<div style="margin-top:1rem">{bars}</div><div class="chips">{chips}</div>',
                        unsafe_allow_html=True)
            st.caption("A Strong buy needs a score of 5 or more and every check above passing.")
            st.markdown(
                f'<div class="small" style="margin-top:.4rem"><b style="color:{CDL_TONE[int(last.cdl_bias)]}">'
                f'Latest candle: {last.cdl_name or "no named pattern"}</b>. {cv.plain} '
                "Open the Candles tab for what to watch next.</div>", unsafe_allow_html=True)

        with right, st.container(border=True):
            short = snap["trading_days"] <= 21
            st.markdown(
                f'<div class="meta">Breakout guidance</div>'
                f'<div class="status" style="color:{TONE[brk.tone]}">{brk.status}</div>'
                f"<p>{brk.advice}</p>"
                f'<div class="lvl"><span>Resistance ({"high since listing" if short else "20-bar high"})</span>'
                f"<span>{px(brk.resistance)}</span></div>"
                f'<div class="lvl"><span>Support ({"low since listing" if short else "20-bar low"})</span>'
                f"<span>{px(brk.support)}</span></div>"
                f'<div class="lvl"><span>Volume vs 20-bar average</span><span>{snap["rel_volume"] or 0:.2f}×</span></div>'
                f'<div class="lvl"><span>Typical daily swing (ATR)</span><span>{snap["atr_pct"] or 0:.1f}%</span></div>'
                + (f'<div class="lvl"><span>Distance from 1-year high</span><span>{snap["from_1y_high_pct"]:+.1f}%</span></div>'
                   if snap["from_1y_high_pct"] is not None else ""),
                unsafe_allow_html=True,
            )
            for n in brk.notes:
                st.info(n)

        with st.expander("Why this signal: every rule, in plain words", expanded=True):
            rows = "".join(
                f'<div class="reason"><span class="dot" style="background:'
                f'{BUY if s > 0 else SELL if s < 0 else MUTED}"></span><span>{t}</span></div>'
                for t, s in engine.reasons(d))
            st.markdown(rows, unsafe_allow_html=True)

        show_pat = st.toggle("Draw chart patterns and support / resistance on the chart", value=True, key="pat_sig")
        z_sig = zoom_control("sig", zoom_for(chart_months * 30.5))
        load_m = max(chart_months, 24)
        fig_main = price_chart(d, trades, load_m)
        end_sig = d.date.iloc[-1]
        if show_pat:
            first = d.date[d.date >= d.date.max() - pd.DateOffset(months=load_m)].iloc[0]
            draw_patterns(fig_main, live_pats, sr_levels, first)
            end_sig = future_dates(d.date.iloc[-1], 12)[-1]
        apply_zoom(fig_main, d[d.date >= d.date.max() - pd.DateOffset(months=load_m)], z_sig, end_sig,
                   extra=[p.target for p in live_pats[:1]] if show_pat else ())
        st.plotly_chart(fig_main, width="stretch", config=CHART_CFG)
        if show_pat and live_pats:
            p0 = live_pats[0]
            if p0.status == "forming":
                w0 = patterns.watch(d, p0, snap["score"])
                near = {"up": " Price is right at the upper line now.", "down": " Price is right at the lower line now."}.get(w0.near, "")
                st.caption(f"Pattern forming: {p0.name} (usually breaks "
                           f"{ {1: 'up', -1: 'down', 0: 'either way'}[p0.bias] }). "
                           + (f"Breaks up above {px(p0.trigger_up)} ({w0.dist_up_pct:+.1f}%). " if np.isfinite(p0.trigger_up) else "")
                           + (f"Breaks down below {px(p0.trigger_down)} ({w0.dist_dn_pct:+.1f}%). " if np.isfinite(p0.trigger_down) else "")
                           + near + " Details in the Chart patterns tab.")

        st.markdown("### Entry and exit plan")
        if vd is not None:
            {"buy": st.success, "sell": st.warning}.get(vd.tone, st.info)(
                verdict.markdown(vd, float(account), float(risk_pct), float(max_pos), mkt.cost_per_side))
        why_txt = "; ".join(plan.grade_why)
        why_txt = why_txt[:1].upper() + why_txt[1:]
        g_col = {"A": BUY, "B": BRASS, "C": WAIT, "No trade": SELL}[plan.grade]
        st.markdown(
            f'<div class="meta">Chart shape: {plan.setup.lower()} (where price sits, not a buy call)</div>'
            f'<div class="status" style="color:{g_col}">'
            f'{"Decision: wait, don\'t buy today" if plan.grade == "No trade" else f"Decision: buy setup, grade {plan.grade}"}'
            f'</div><div class="small">{why_txt}.</div>', unsafe_allow_html=True)
        if plan.locked:
            (st.warning if plan.status == "STOPPED" else st.info)(plan.status_note)
        elif plan.grade == "No trade":
            st.warning(f"No buy signal now. The levels below are a reference from the last completed candle (they "
                       f"change every candle), not an entry. Watch for a strong-volume close above "
                       f"{px(plan.buy_above if not plan.resistance_name else plan.first_resistance)}."
                       + (f" {plan.last_signal}" if plan.last_signal else ""))

        def pct(x):
            return f"{(x / plan.entry - 1) * 100:+.1f}% from {'the signal close' if plan.locked else 'close'}"

        tiles = [
            ("Entry zone", f"{px(plan.entry_zone[0])}–{px(plan.entry_zone[1])}",
             ("Closed signal: no new entry" if plan.locked else "Only if it turns Buy") if plan.grade == "No trade"
             else f"Fixed on {plan.signal_date}" if plan.locked else "Buy within this range",
             MUTED if plan.grade == "No trade" else TEXT),
            ("Stop-loss", px(plan.stop), f"{plan.stop_basis}, {pct(plan.stop)}", SELL),
            ("Target 1", px(plan.target1), f"1.5R, {pct(plan.target1)}", BUY),
            ("Target 2", px(plan.target2), f"3R, {pct(plan.target2)}", BUY),
            ("Trailing stop", px(plan.trailing), "22-bar high − 3 × ATR", BRASS),
            ("Buy above", px(plan.buy_above),
             "Already above the chase line: skip this trigger, buy only a pullback into the zone"
             if plan.trigger_conflict else "Confirmation: trades above today's high",
             MUTED if plan.trigger_conflict else TEXT),
            ("Don't chase above", px(plan.max_chase), "Stop would be too far away", WAIT),
            ("First resistance", px(plan.first_resistance) if plan.resistance_name else "None near",
             f"{plan.resistance_name}, {plan.rr_to_resistance:.1f}R away" if plan.resistance_name
             else "Open sky above", MUTED),
        ]
        so = swing_odds
        if so["n"]:
            tiles.append(("Target 1 before stop", f"{so['p_target']:.0f}%",
                          f"{so['n']} past Buy days, range {so['lo']:.0f}–{so['hi']:.0f}%",
                          BUY if so["avg"] > 0 and so["p_target"] >= 40 else WAIT if so["avg"] > 0 else SELL))
        st.markdown('<div class="tiles">' + "".join(
            f'<div class="tile"><div class="small">{a}</div>'
            f'<div class="tv" style="color:{col}">{b}</div><div class="small">{c}</div></div>'
            for a, b, c, col in tiles) + "</div>", unsafe_allow_html=True)
        if so["n"]:
            st.caption(
                f"Replayed on this symbol: after every past Buy-rated day, buying the next open with the same "
                f"stop and Target-1 distance, Target 1 came first {so['p_target']:.0f}% of the time, the stop "
                f"{so['p_stop'] + so['p_both']:.0f}%, and {so['p_time']:.0f}% were still open after "
                f"{plan.time_stop_bars} bars. Average result {so['avg']:+.2f}% per trade after costs"
                + (" (fewer than 30 cases, so treat it as a rough guide)." if so["n"] < 30 else "."))

        # Plain definitions of every tile above, in the same order.
        defs = [
            ("Entry zone", "The price range where buying makes sense today. In a breakout it runs from the old "
             "resistance up to today's close; in a pullback it sits around the 20-bar EMA. Buying inside it keeps "
             "the stop close."),
            ("Stop-loss", "The price where you sell to cut the loss if the trade goes wrong. Usually 2 × ATR below "
             "entry, or just under the recent 10-bar swing low when that is a better spot. Place it the same day "
             "you buy."),
            ("Target 1", "First place to book profit: entry + 1.5 × risk (1.5R). Sell half here, then move the stop "
             "on the rest up to your entry price, so the trade can no longer lose."),
            ("Target 2", "Second profit target: entry + 3 × risk (3R). The half you kept aims for this, protected "
             "by the trailing stop."),
            ("Trailing stop", "The highest high of the last 22 bars minus 3 × ATR (the chandelier line). As price "
             "climbs, raise your stop to this line; never lower it. A close below it means the uptrend has "
             "likely ended, so exit what you still hold."),
            ("Buy above", "A confirmation trigger: price trades a little above today's high. Waiting for it means "
             "you buy only once buyers prove they are still in control."),
            ("Don't chase above", "The highest price worth paying. Above it the stop would sit too far below your "
             "entry, the risk gets too big, and the odds of profit drop. If price jumps past it, skip the trade."),
            ("First resistance", "The nearest higher level where sellers stepped in before (20-bar, 55-bar or "
             "1-year high). The R number shows how many times your risk you could gain before reaching it. Under "
             "1.5R there is little room to profit."),
            ("Target 1 before stop", "How often, in this symbol's own history, Target 1 was hit before the "
             "stop-loss after a Buy signal, using the same distances. The range is the likely true value. Under "
             "40% is weak."),
            ("R (risk)", "One R is the distance from entry to stop-loss, which is the most you plan to lose per "
             "share. 1.5R means a gain one and a half times that risk."),
            ("ATR", "Average True Range: the stock's typical daily move in price over the last 14 bars. Stops and "
             "targets use it so they fit how much this stock normally swings."),
        ]
        with st.expander("What these numbers mean", expanded=True):
            st.markdown('<div class="defs">' + "".join(
                f"<div><b>{t}</b><p>{x}</p></div>" for t, x in defs) + "</div>", unsafe_allow_html=True)

        p1, p2 = st.columns(2)
        with p1, st.container(border=True):
            st.markdown("**Position size**")
            qty = f"{plan.units:,.6f}".rstrip("0").rstrip(".") if mkt.fractional else f"{plan.units:,.0f}"
            st.markdown(
                f'<div class="lvl"><span>{mkt.unit.capitalize()} to buy</span><span>{qty}</span></div>'
                f'<div class="lvl"><span>Capital used</span><span>{money(plan.capital_needed, mkt)}</span></div>'
                f'<div class="lvl"><span>Loss if stop is hit</span><span>{money(plan.risk_amount, mkt)}</span></div>',
                unsafe_allow_html=True)
            if plan.capped:
                st.caption(f"Capped at {max_pos}% of capital, so the real risk is below your {risk_pct}%.")
            st.caption("Spot and cash only: no futures, margin or leverage. Crypto trades all weekend and can "
                       "gap through a stop, so keep size small." if is_crypto else
                       "Sized so a stop-out costs about your chosen risk %. Round to PSX market lots and use "
                       "cash only: interest-based margin (MTS) isn't Shariah-compliant. A share locked at its "
                       "lower circuit can't be sold that day, so a stop can fill worse than planned.")
        with p2, st.container(border=True):
            st.markdown("**Exit checklist for holders**")
            hits = 0
            for text, hit in plan.exit_checks:
                hits += bool(hit)
                mark = f'<span style="color:{SELL}">● Triggered</span>' if hit else \
                       f'<span style="color:{MUTED}">○ Not triggered</span>'
                st.markdown(f'<div class="check">{mark}&nbsp;&nbsp;{text}</div>', unsafe_allow_html=True)
            st.caption("Two or more triggered usually means take profit or tighten your stop."
                       if hits < 2 else "Several exit warnings are active. Consider booking profit or exiting.")

        with st.container(border=True):
            st.markdown("**How to manage this trade, step by step**")
            st.markdown("\n".join(f"{i}. {m}" for i, m in enumerate(plan.management, 1)))
            if st.button(f"📞 Watch this swing trade and alert me at Target 1", key="watch_swing",
                         disabled=plan.grade == "No trade"):
                mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=float(plan.entry),
                                     target=float(plan.target1), stop=float(plan.stop),
                                     qty=float(plan.units), kind="swing"))
                st.success("Watching. Open the Day & swing tab to see it and set up phone calls.")

def beep() -> None:
    """Three short beeps in the browser (best effort: some browsers block sound until you click)."""
    js = ("<script>try{const C=new (window.AudioContext||window.webkitAudioContext)();"
          "[0,.35,.7].forEach(t=>{const o=C.createOscillator(),g=C.createGain();o.frequency.value=880;"
          "o.connect(g);g.connect(C.destination);g.gain.setValueAtTime(.25,C.currentTime+t);"
          "o.start(C.currentTime+t);o.stop(C.currentTime+t+.25);});}catch(e){}</script>")
    if hasattr(st, "iframe"):
        st.iframe(js, height=1)
    else:
        components.html(js, height=0)


STATUS_TONE = {"watching": BRASS, "target": BUY, "stop": SELL, "square-off": WAIT}


@st.fragment(run_every=10)
def watch_panel() -> None:
    """Live list of watched trades; refreshes itself every 10 seconds."""
    seen = st.session_state.setdefault("seen_ev", time.time())
    new = mgr.events_since(seen)
    if new:
        st.session_state["seen_ev"] = max(e["time"] for e in new)
        for e in new:
            st.toast(e["text"], icon="🎯" if e["kind"] == "target" else "⚠️")
            (st.success if e["kind"] in ("target", "near") else st.warning)(e["text"])
        beep()
    ws = mgr.list()
    if not ws:
        st.caption("No trades are being watched.")
        return
    for w in ws:
        cur = w.last_price
        move = f"{(cur / w.entry - 1) * 100:+.2f}%" if cur else "waiting for first price"
        prog = ""
        if cur and w.target > w.entry:
            prog = f" · {max(0, min(100, (cur - w.entry) / (w.target - w.entry) * 100)):.0f}% of the way to target"
        c1, c2 = st.columns([6, 1])
        c1.markdown(
            f'<div class="lvl"><span><b>{w.symbol}</b> ({w.kind}) · entry {px(w.entry)} · '
            f'target <span style="color:{BUY}">{px(w.target)}</span> · stop '
            f'<span style="color:{SELL}">{px(w.stop)}</span></span>'
            f'<span style="color:{STATUS_TONE.get(w.status, MUTED)}">{w.status.upper()} · '
            f'{px(cur) if cur else ""} {move}{prog}</span></div>'
            + (f'<div class="small" style="color:{SELL}">Price check failed: {w.error}</div>' if w.error else ""),
            unsafe_allow_html=True)
        if c2.button("Remove", key=f"rm_{w.id}"):
            mgr.remove(w.id)
            st.rerun(scope="fragment")
    st.caption(f"Checked every {alerts.CHECK_EVERY[mkt.key]} seconds by the server, even with this tab closed "
               "(as long as the app itself keeps running).")



def profile_chart(z: deepcheck.Zones) -> go.Figure:
    pr = z.profile
    heavy = {round(p, 8) for zz in z.zones for p in pr.price if zz["lo"] <= p <= zz["hi"]}
    cols = [BRASS if round(p, 8) in heavy else LINE for p in pr.price]
    fig = go.Figure(go.Bar(x=pr.share, y=pr.price, orientation="h", marker_color=cols,
                           hovertemplate="%{y:,.2f}: %{x:.1f}% of volume<extra></extra>", name="Volume"))
    for y, name, col in [(last.close, "Price", TEXT), (plan.stop, "Stop", SELL),
                         (plan.target1, "Target 1", BUY), (plan.target2, "Target 2", BUY)]:
        fig.add_hline(y=y, line=dict(color=col, width=1.4, dash="solid" if name == "Price" else "dash"),
                      annotation_text=f"{name} {px(y)}", annotation_position="top right",
                      annotation_font=dict(color=col, size=11))
    base_layout(fig, 420)
    fig.update_layout(showlegend=False, hovermode="closest", bargap=0.05)
    fig.update_xaxes(title_text="% of volume traded at this price", title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(title_text=mkt.currency, title_font=dict(size=11, color=MUTED))
    return fig


def outcome_chart(s: deepcheck.Similar) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=s.baseline10, name="Any day", histnorm="percent", marker_color=LINE,
                               opacity=0.9, nbinsx=30))
    fig.add_trace(go.Histogram(x=s.outcomes10, name="Days like today", histnorm="percent",
                               marker_color=BRASS, opacity=0.75, nbinsx=20))
    fig.add_vline(x=0, line=dict(color=MUTED, dash="dot"))
    base_layout(fig, 300)
    fig.update_layout(barmode="overlay", hovermode="closest", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.14, x=0))
    fig.update_xaxes(title_text="Result 10 bars later, after costs (%)", title_font=dict(size=11, color=MUTED))
    fig.update_yaxes(title_text="% of cases", title_font=dict(size=11, color=MUTED))
    return fig


if is_open(top_an, tab_chk):
    with tab_chk:
        st.markdown(f"### Should I take this trade on {pair}?")
        st.caption("Every check below looks only at the past. Together they show when a signal is worth "
                   "trusting. No check can make a trade certain, so the stop-loss always stays.")
        MARK = {"pass": ("✓", BUY), "warn": ("!", WAIT), "fail": ("✕", SELL)}
        cl, cr = st.columns([1.05, 1])
        with cl, st.container(border=True):
            st.markdown(
                f'<div class="meta">Trade readiness: {ready.passed} of {ready.total} checks pass</div>'
                f'<div class="sigword" style="color:{TONE[ready.tone]};font-size:2rem">{ready.verdict}</div>'
                f'<p class="small">{ready.summary}</p>'
                + "".join(f'<div class="reason"><b style="color:{MARK[stt][1]};width:1.1rem;flex:0 0 auto">'
                          f'{MARK[stt][0]}</b><span><b>{name}.</b> {why}</span></div>'
                          for name, stt, why in ready.checks),
                unsafe_allow_html=True)
        with cr, st.container(border=True):
            st.markdown('<div class="meta">Days most like today</div>', unsafe_allow_html=True)
            if sim.n:
                st.markdown(f'<div class="status" style="color:{TONE[sim.tone]}">{sim.verdict}</div>'
                            f'<p class="small">{sim.why}</p>', unsafe_allow_html=True)
                st.plotly_chart(outcome_chart(sim), width="stretch", config={"displayModeBar": False})
            else:
                st.markdown(f'<div class="status" style="color:{WAIT}">Not enough history</div>'
                            f'<p class="small">{sim.why}</p>', unsafe_allow_html=True)

        if sim.n:
            st.markdown("#### What happened after similar days")
            st.dataframe(sim.table, hide_index=True, width="stretch", column_config={
                "horizon": "Held for", "cases": "Cases",
                "up_pct": st.column_config.NumberColumn("Higher after", format="%.0f%%"),
                "median": st.column_config.NumberColumn("Typical (median)", format="%+.2f%%"),
                "average": st.column_config.NumberColumn("Average", format="%+.2f%%"),
                "worst_quarter": st.column_config.NumberColumn("Bad case (25th pct)", format="%+.2f%%"),
                "best_quarter": st.column_config.NumberColumn("Good case (75th pct)", format="%+.2f%%"),
                "any_day_up_pct": st.column_config.NumberColumn("Any day: higher after", format="%.0f%%"),
                "any_day_median": st.column_config.NumberColumn("Any day: median", format="%+.2f%%"),
            })
            with st.expander(f"The {sim.n} matching days, and what they were compared on"):
                st.caption("Compared on: " + ", ".join(sim.features) + ". Matches are kept at least 5 bars "
                           "apart so one stretch of days isn't counted several times.")
                st.dataframe(sim.matches, hide_index=True, width="stretch", column_config={
                    "date": "Date", "similarity": st.column_config.ProgressColumn("Similarity", min_value=0, max_value=1, format="%.2f"),
                    "score": st.column_config.NumberColumn("Score then", format="%+.1f"),
                    "after_5": st.column_config.NumberColumn("After 5", format="%+.2f%%"),
                    "after_10": st.column_config.NumberColumn("After 10", format="%+.2f%%"),
                    "after_20": st.column_config.NumberColumn("After 20", format="%+.2f%%")})

        st.markdown("#### Volume zones: where buyers and sellers really traded")
        vl, vr = st.columns([1.4, 1])
        with vl, st.container(border=True):
            if vz.zones:
                st.plotly_chart(profile_chart(vz), width="stretch", config={"displayModeBar": False})
            else:
                st.info(vz.note or "No volume profile yet.")
        with vr, st.container(border=True):
            if vz.zones:
                def zone_row(t, z):
                    return (f'<div class="lvl"><span>{t}</span><span>{px(z["lo"])}–{px(z["hi"])} '
                            f'({z["share"]:.0f}% of volume)</span></div>') if z else \
                           f'<div class="lvl"><span>{t}</span><span>None near</span></div>'
                st.markdown(
                    f'<div class="lvl"><span>Busiest price of the past year</span><span>{px(vz.poc)}</span></div>'
                    + zone_row("Nearest support zone", vz.support) + zone_row("Nearest resistance zone", vz.resistance)
                    + f'<div class="lvl"><span>Stop protected by a zone</span><span style="color:'
                      f'{BUY if vz.stop_protected else WAIT}">{"Yes" if vz.stop_protected else "Inside a zone" if vz.stop_inside else "No"}</span></div>'
                    + (f'<div class="lvl"><span>Safer stop (just under that zone)</span><span>{px(vz.safer_stop)}</span></div>'
                       if vz.stop_inside else ""),
                    unsafe_allow_html=True)
                st.caption("Highlighted bars are heavy-volume zones. Many traders bought or sold there, so price "
                           "often pauses or turns at them. A stop under a support zone is harder to hit; a target "
                           "inside a resistance zone may stall.")

        st.markdown("#### Is the plan still working on this symbol?")
        e1, e2 = st.columns(2)
        with e1, st.container(border=True):
            st.markdown(f'<div class="status" style="color:{TONE[edge.tone]}">{edge.verdict}</div>'
                        f'<p class="small">{edge.why}</p>', unsafe_allow_html=True)
            if edge.recent:
                st.dataframe(pd.DataFrame([
                    dict(period="Last 12 months", trades=edge.recent["trades"], win_rate=edge.recent["win_rate"],
                         avg=edge.recent["avg"], pf=edge.recent["profit_factor"]),
                    dict(period="Before that", trades=edge.earlier["trades"], win_rate=edge.earlier["win_rate"],
                         avg=edge.earlier["avg"], pf=edge.earlier["profit_factor"])]),
                    hide_index=True, width="stretch", column_config={
                        "period": "Period", "trades": "Trades",
                        "win_rate": st.column_config.NumberColumn("Win rate", format="%.0f%%"),
                        "avg": st.column_config.NumberColumn("Average trade", format="%+.2f%%"),
                        "pf": st.column_config.NumberColumn("Profit factor", format="%.2f")})
            st.caption("Trades: the swing plan (same stop, Target 1, time stop) taken after every past Buy day, "
                       "one trade at a time, with costs.")
        with e2, st.container(border=True):
            sr = deepcheck.streak_risk(ptrades.ret_pct.tolist(), risk_pct)
            st.markdown(f'<div class="meta">What to expect over your next {sr.n_trades} trades '
                        f'at {risk_pct:g}% risk each</div>', unsafe_allow_html=True)
            if sr.ok:
                st.markdown(
                    f'<div class="lvl"><span>Losing streak, typical</span><span>{sr.losing_streak_typical} in a row</span></div>'
                    f'<div class="lvl"><span>Losing streak, bad case (1 in 20)</span><span>{sr.losing_streak_bad} in a row</span></div>'
                    f'<div class="lvl"><span>Deepest drop in capital, typical</span><span>−{sr.drawdown_typical:.1f}%</span></div>'
                    f'<div class="lvl"><span>Deepest drop, bad case</span><span style="color:{SELL}">−{sr.drawdown_bad:.1f}%</span></div>'
                    f'<div class="lvl"><span>Account after {sr.n_trades} trades, typical</span>'
                    f'<span style="color:{BUY if sr.result_typical > 0 else SELL}">{sr.result_typical:+.1f}%</span></div>'
                    f'<div class="lvl"><span>Chance of being down after {sr.n_trades} trades</span><span>{sr.chance_down:.0f}%</span></div>',
                    unsafe_allow_html=True)
                st.caption("Built by reshuffling this symbol's past plan trades 3,000 times. If the bad-case drop "
                           "would make you quit, lower the risk per trade in the sidebar. Losing streaks are normal "
                           "even when the rules work.")
            else:
                st.info(sr.note)

        with st.expander("What these checks mean", expanded=False):
            defs2 = [
                ("Trade readiness", "All checks combined. 'Ready' needs a Buy signal, no failed checks and at most "
                 "one caution. A failed check means skip; cautions mean a smaller size or wait for confirmation."),
                ("Days most like today", "The past days on this symbol whose readings (score, RSI, trend "
                 "strength, volume, distance from averages and highs, money flow, weekly trend, strength vs "
                 "market) were closest to today's. Their results are compared with any random day; a real edge "
                 "shows up as doing clearly better than any day."),
                ("Median and bad case", "Median is the middle result: half did better, half worse. The bad case "
                 "(25th percentile) means a quarter of cases did this badly or worse."),
                ("Volume zones", "Volume-by-price for the last year. Price ranges where the most volume traded. "
                 "They act as support below price and resistance above it."),
                ("Stop protected", "A heavy-volume zone sits fully between today's price and your stop, so buyers "
                 "are likely to defend it before the stop is reached. A stop inside a zone is weaker: price often "
                 "dips into the middle of a zone before turning, so the app suggests a safer stop just under it."),
                ("Is the plan still working", "Past plan trades split into the last 12 months and before. Rules "
                 "that worked years ago but lose money lately should not be trusted now."),
                ("Profit factor", "Total gains divided by total losses. Above 1.3 is decent; below 1 loses money."),
                ("Next 50 trades", "A simulation of many possible futures using this symbol's real past trade "
                 "results, sized at your risk per trade. It shows the losing streaks and capital drops you "
                 "should be ready to sit through."),
            ]
            st.markdown('<div class="defs">' + "".join(f"<div><b>{t}</b><p>{x}</p></div>" for t, x in defs2)
                        + "</div>", unsafe_allow_html=True)


def ai_once(prompt: str) -> str:
    """One-shot call to the selected AI provider (used for rating headlines)."""
    if is_openai:
        from openai import OpenAI
        r = OpenAI(api_key=api_key).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""
    import anthropic
    r = anthropic.Anthropic(api_key=api_key).messages.create(
        model=model, max_tokens=2000, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if b.type == "text")


def ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    sec = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(ts)).total_seconds()
    if sec < 3600:
        return f"{max(1, int(sec // 60))} min ago"
    if sec < 86400:
        return f"{int(sec // 3600)} h ago"
    return f"{int(sec // 86400)} d ago"


SENT = {"positive": (BUY, "Positive"), "negative": (SELL, "Negative"), "neutral": (MUTED, "Neutral")}


def news_rows(df: pd.DataFrame, limit: int = 12) -> str:
    out = []
    for r in df.head(limit).itertuples():
        col, word = SENT[r.sentiment]
        rx = "" if pd.isna(r.since_pct) else (
            f'<span style="color:{BUY if r.since_pct > 0 else SELL}">{r.reaction}: '
            f'{r.since_pct:+.1f}% since</span>')
        ev = "".join(f'<span class="chip">{e}</span>' for e in r.events)
        why = f'<div class="small">{html.escape(r.why)}</div>' if r.why else ""
        out.append(
            f'<div class="nrow"><div class="nmeta"><span class="q-tag sig" style="color:{col}">{word}</span>'
            f'<span class="q-tag sig" style="color:{WAIT if r.impact == "high" else MUTED}">{r.impact} impact</span>'
            f'{ev}<span class="small">{html.escape(r.source)} · {ago(r.published)}</span></div>'
            f'<a href="{html.escape(r.link)}" target="_blank" rel="noopener">{html.escape(r.title)}</a>'
            f'{why}<div class="small">{rx}</div></div>')
    return "".join(out) or '<p class="small">No headlines found in the last two weeks.</p>'


if is_open(top_an, tab_news):
    with tab_news:
        st.markdown(f"### News and its likely impact on {pair}")
        st.caption("Headlines from the last two weeks, rated good or bad for the price, with how the market "
                   "actually reacted. Use news as a risk filter: bad news or a big event is a reason to wait, "
                   "but good news alone is never a reason to buy.")
        if not news_on:
            st.info("News is switched off in the sidebar.")
        elif news_raw and news_raw.get("loading"):
            with st.spinner("Downloading headlines…"):
                data.wait_for(("news", mkt.key, symbol), 25)
            st.rerun()
        elif not news_raw or "error" in news_raw:
            st.warning("Couldn't load the news right now. Signals are unaffected. "
                       + (news_raw or {}).get("error", ""))
        else:
            TITLES = {"company": f"{news_raw['name']}" + (f" ({news_raw['sector']})" if news_raw["sector"] else ""),
                      "market": "Crypto market" if is_crypto else "PSX market",
                      "economy": "Rates and regulation" if is_crypto else "Pakistan economy"}
            cols = st.columns(3)
            for col, part in zip(cols, ("company", "market", "economy")):
                m = news_mood[part]
                pos = (m.score + 100) / 2
                with col, st.container(border=True):
                    st.markdown(
                        f'<div class="meta">{html.escape(TITLES[part])}</div>'
                        f'<div class="status" style="color:{TONE[m.tone]}">{m.label}</div>'
                        f'<div class="meter" style="margin:.6rem 0 .3rem"><div class="pin" style="left:{pos:.0f}%"></div></div>'
                        f'<div class="scale"><span>Negative</span><span>Positive</span></div>'
                        f'<p class="small" style="margin-top:.5rem">{m.pos} good, {m.neg} bad, {m.neu} neutral'
                        + (f". Events: {', '.join(m.events)}" if m.events else "") + "</p>",
                        unsafe_allow_html=True)

            ai_rated = any(news_tbl[p].rated_by.eq("AI").any() for p in news_tbl if not news_tbl[p].empty)
            b1, b2 = st.columns([1, 3])
            with b1:
                if st.button("Rate headlines with AI", disabled=not api_key,
                             help="Uses the AI provider and key from the sidebar for smarter ratings."
                             if api_key else "Add an API key in the sidebar to use this."):
                    rated_ok = False
                    with st.spinner("Rating headlines…"):
                        try:
                            for part, tbl in news_tbl.items():
                                who = (f"{news_raw['name']} ({symbol})" if part == "company" else TITLES[part])
                                st.session_state["news_ai"].update(news.ai_rate(tbl, who, ai_once))
                            rated_ok = True
                        except Exception as e:
                            st.error(f"AI rating failed: {e}")
                    if rated_ok:
                        st.rerun()
            b2.caption(("Ratings by: AI where shown, word list elsewhere." if ai_rated else
                        "Ratings by: a finance word list. It can misread a headline, so open it before acting.")
                       + " Sources: " + ", ".join(sorted({src for _, src in news_raw["results"].values()})) + ".")

            with st.container(border=True):
                st.markdown("**How to trade around news**")
                st.markdown(
                    "- **Good news, price up on strong volume:** the market agrees. A Buy signal is more believable.\n"
                    "- **Good news, price falls (sold on the news):** buyers already got in earlier. Don't chase; "
                    "this often marks a short-term top.\n"
                    "- **Bad news, price holds above support:** sellers are tired. Watch for a Buy signal.\n"
                    "- **Bad news, price breaks support on heavy volume:** exit or stay out.\n"
                    "- **Before results, dividends, the SBP rate decision, the budget or an IMF review:** don't "
                    "open a new full-size trade. Price can gap past your stop. Wait for the reaction, or halve the size."
                    if not is_crypto else
                    "- **Good news, price up on strong volume:** the market agrees. A Buy signal is more believable.\n"
                    "- **Good news, price falls (sold on the news):** don't chase; this often marks a short-term top.\n"
                    "- **Bad news, price holds above support:** sellers are tired. Watch for a Buy signal.\n"
                    "- **Hacks, lawsuits, exchange problems:** stay out until the dust settles.\n"
                    "- **Before US Fed decisions and inflation data:** crypto often swings hard; trade smaller.")

            for part in ("company", "market", "economy"):
                st.markdown(f"#### {html.escape(TITLES[part])}")
                items, src = news_raw["results"][part]
                if not items:
                    st.caption(f"No headlines loaded ({src}).")
                st.markdown(news_rows(news_tbl[part]), unsafe_allow_html=True)


def guide_fig(name: str) -> go.Figure:
    g = patterns.GUIDE[name]
    fig = go.Figure()
    xs, ys = zip(*g["path"])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=TEXT, width=2)))
    for ln in (g["upper"], g["lower"], g["neck"]):
        if ln:
            (x0, y0), (x1, y1) = ln
            fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=BRASS, width=1.5, dash="dash")))
    (bx0, by0), (bx1, by1) = g["brk"]
    if g["dir"] == 0:
        for yy in (by1, by0 - (by1 - by0)):
            fig.add_annotation(x=bx1, y=yy, ax=bx0, ay=by0, xref="x", yref="y", axref="x", ayref="y",
                               arrowhead=3, arrowwidth=2, arrowcolor=WAIT, showarrow=True, text="")
    else:
        col = BUY if g["dir"] > 0 else SELL
        fig.add_annotation(x=bx1, y=by1, ax=bx0, ay=by0, xref="x", yref="y", axref="x", ayref="y",
                           arrowhead=3, arrowwidth=2.5, arrowcolor=col, showarrow=True, text="")
    fig.update_layout(height=150, margin=dict(l=4, r=4, t=4, b=4), showlegend=False, paper_bgcolor=INK,
                      plot_bgcolor=INK)
    fig.update_xaxes(visible=False, range=[-0.3, 11])
    fig.update_yaxes(visible=False)
    return fig


@st.cache_data(show_spinner=False, max_entries=64)
def pattern_history_cached(key: tuple, frame: pd.DataFrame, cost: float) -> pd.DataFrame:
    return patterns.history(frame, cost=cost)


if is_open(top_an, tab_pat):
    with tab_pat:
        st.markdown(f"### Chart patterns, support and resistance on {pair}")
        st.caption("Lines are drawn automatically from the swing highs and lows. A pattern is only a "
                   "possibility until price closes beyond its line; each one comes with the level that "
                   "confirms it, a target, and the level where the idea is wrong.")
        span_days = ((d.date.iloc[-1] - d.date.iloc[min(p.start_i for p in live_pats)]).days + 20) if live_pats else 150
        z_pat = zoom_control("pat", zoom_for(span_days))
        fig_p = pattern_chart(live_pats, sr_levels)
        apply_zoom(fig_p, d.tail(520), z_pat, future_dates(d.date.iloc[-1], 12)[-1],
                   extra=[x for p in live_pats[:2] for x in (p.target, p.invalid)])
        st.plotly_chart(fig_p, width="stretch", config=CHART_CFG)
        hist = pattern_history_cached((mkt.key, pair, len(d), str(d.date.iloc[-1])),
                                      d[["date", "open", "high", "low", "close", "atr"]], mkt.cost_per_side)
        htab = patterns.history_table(hist)

        def hist_line(name: str) -> str:
            r = htab[htab.pattern == name]
            if r.empty:
                return "Not seen on this symbol in the tested history, so there is no local track record."
            r = r.iloc[0]
            few = " Too few cases to rely on." if r.seen < 10 else ""
            exp = "" if pd.isna(r.expected_dir_pct) else f"broke the textbook way {r.expected_dir_pct:.0f}% of the time, "
            return (f"On this symbol: seen {int(r.seen)} times, {exp}reached its target first "
                    f"{r.target_first_pct:.0f}%, average move after costs {r.avg_move:+.1f}%.{few}")

        if not live_pats:
            st.info("No clear chart pattern right now. The support and resistance lines still show where price "
                    "has turned before.")
        for p in live_pats[:2]:
            bias_w = {1: ("Usually breaks UP", BUY), -1: ("Usually breaks DOWN", SELL), 0: ("Can break either way", WAIT)}[p.bias]
            if p.status == "forming":
                parts = []
                if np.isfinite(p.trigger_up):
                    parts.append(f"a close above {px(p.trigger_up)} confirms an upward break")
                if np.isfinite(p.trigger_down):
                    parts.append(f"a close below {px(p.trigger_down)} confirms a downward break")
                stat = "Forming: " + " and ".join(parts) + "."
                stat_col = WAIT
            else:
                when = d.date.iloc[p.break_i].strftime("%d %b %Y")
                stat = f"Broke {'UP' if p.status == 'up' else 'DOWN'} on {when}."
                stat_col = BUY if p.status == "up" else SELL
            _, meaning, nxt, how = patterns.INFO[p.name]
            with st.container(border=True):
                st.markdown(
                    f'<div class="q-sym" style="font-size:1.3rem">{p.name}'
                    f'<span class="q-tag sig" style="color:{bias_w[1]}">{bias_w[0]}</span>'
                    f'<span class="q-tag sig" style="color:{stat_col}">{"Forming" if p.status == "forming" else "Confirmed"}</span>'
                    + (f'<span class="q-tag sig" style="color:{MUTED}">Early: last swing not yet confirmed</span>' if p.early else "")
                    + '</div>'
                    f'<p style="margin:.5rem 0 .2rem;color:{stat_col};font-weight:600">{stat}</p>'
                    f'<div class="tiles" style="margin-top:.6rem">'
                    f'<div class="tile"><div class="small">Target</div><div class="tv" style="color:{BUY if p.target > last.close else SELL}">{px(p.target)}</div>'
                    f'<div class="small">{(p.target / last.close - 1) * 100:+.1f}% from close</div></div>'
                    f'<div class="tile"><div class="small">Idea is wrong if price reaches</div><div class="tv">{px(p.invalid)}</div>'
                    f'<div class="small">{(p.invalid / last.close - 1) * 100:+.1f}% from close</div></div>'
                    f'<div class="tile"><div class="small">Swing points on the lines</div><div class="tv">{p.touches}</div>'
                    f'<div class="small">More touches = more reliable</div></div></div>'
                    f'<div class="reason"><b style="flex:0 0 7.5rem">What it is</b><span>{meaning}</span></div>'
                    f'<div class="reason"><b style="flex:0 0 7.5rem">What usually follows</b><span>{nxt}</span></div>'
                    f'<div class="reason"><b style="flex:0 0 7.5rem">How to trade it</b><span>{how}</span></div>'
                    f'<div class="reason"><b style="flex:0 0 7.5rem">Track record</b><span>{hist_line(p.name)}</span></div>',
                    unsafe_allow_html=True)
                if p.status == "forming":
                    tr = htab[htab.pattern == p.name]
                    track = None if tr.empty else dict(seen=int(tr.iloc[0].seen),
                                                       expected_dir_pct=float(tr.iloc[0].expected_dir_pct))
                    w = patterns.watch(d, p, snap["score"], track)
                    lean_w = {1: ("Leaning UP", BUY), -1: ("Leaning DOWN", SELL), 0: ("No clear lean yet", WAIT)}[w.lean]
                    near_w = {"up": f"Price is within half a day's swing of the upper line ({px(p.trigger_up)}).",
                              "down": f"Price is within half a day's swing of the lower line ({px(p.trigger_down)})."}.get(w.near, "")
                    tiles = []
                    if np.isfinite(w.dist_up_pct):
                        tiles.append(("Needed to break UP", f"{w.dist_up_pct:+.1f}%", f"close above {px(p.trigger_up)}", BUY))
                    if np.isfinite(w.dist_dn_pct):
                        tiles.append(("Needed to break DOWN", f"{w.dist_dn_pct:+.1f}%", f"close below {px(p.trigger_down)}", SELL))
                    if np.isfinite(w.maturity):
                        tiles.append(("How mature", f"{w.maturity:.0f}%", "of the way to where the lines meet", TEXT))
                    if np.isfinite(w.volume_ratio):
                        tiles.append(("Volume lately", f"{w.volume_ratio:.2f}×",
                                      "of early-pattern volume" + (": drying up" if w.volume_ratio < 0.8 else ""), TEXT))
                    st.markdown(
                        f'<div class="meta" style="margin-top:.4rem">Before the break</div>'
                        f'<div class="status" style="color:{lean_w[1]}">{lean_w[0]}</div>'
                        + (f'<p class="small" style="color:{WAIT};font-weight:600">{near_w} A breakout may be close.</p>' if near_w else "")
                        + '<div class="tiles">' + "".join(
                            f'<div class="tile"><div class="small">{a_}</div><div class="tv" style="color:{c_}">{b_}</div>'
                            f'<div class="small">{t_}</div></div>' for a_, b_, t_, c_ in tiles) + "</div>"
                        + "".join(f'<div class="reason"><b style="color:{ {1: BUY, -1: SELL, 0: MUTED}[sg] };flex:0 0 1.1rem">'
                                  f'{ {1: "▲", -1: "▼", 0: "•"}[sg] }</b><span>{txt}</span></div>' for txt, sg in w.clues),
                        unsafe_allow_html=True)
                    st.caption("Clues add up to a lean, not a certainty. Wait for a close beyond the line: many "
                               "patterns fake out intraday. Patterns past about 75% maturity are expected to break soon.")
                    up_line = p.trigger_up if np.isfinite(p.trigger_up) else p.invalid
                    dn_line = p.trigger_down if np.isfinite(p.trigger_down) else p.invalid
                    if np.isfinite(up_line) and np.isfinite(dn_line) and up_line > last.close > dn_line:
                        if st.button(f"Alert me when it breaks ({px(dn_line)} / {px(up_line)})", key=f"palert_{p.name}"):
                            mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key,
                                                 entry=float(last.close), target=float(up_line), stop=float(dn_line),
                                                 kind="pattern", label=f"the {p.name.lower()}"))
                            st.success("Watching for the breakout. Alerts and phone calls are set up in the "
                                       "Day & swing tab.")

        with st.expander("What 'before the break' means"):
            st.markdown('<div class="defs">' + "".join(f"<div><b>{t_}</b><p>{x_}</p></div>" for t_, x_ in [
                ("Forming", "The lines are drawn but price hasn't closed beyond either one yet. This is the early "
                 "stage: you can prepare a plan before the move instead of chasing it."),
                ("Early", "The latest swing isn't fully confirmed yet (price pulled back from it, but not by 1.5 "
                 "daily swings). Recognised sooner, but it can still change shape."),
                ("Needed to break", "How far price must move, from today's close, to close beyond each line."),
                ("How mature", "For narrowing patterns: how far along it is toward the point where the lines meet. "
                 "Breakouts usually come before that point; past about 75% the pattern is ripe."),
                ("Volume lately", "Volume in the last third of the pattern compared with the first third. Volume "
                 "often dries up just before a breakout, then jumps on the break itself."),
                ("Lean", "The clues added together: the pattern's usual direction, where price sits inside it, "
                 "momentum (signal score) and this symbol's own track record."),
            ]) + "</div>", unsafe_allow_html=True)

        st.markdown("#### Support and resistance")
        if sr_levels:
            st.dataframe(pd.DataFrame([dict(kind=L.kind.title(), price=L.price, touches=L.touches,
                                            distance=(L.price / last.close - 1) * 100,
                                            last=d.date.iloc[L.last_i].strftime("%d %b %Y")) for L in sr_levels]),
                         hide_index=True, width="stretch", column_config={
                             "kind": "Level", "price": st.column_config.NumberColumn("Price", format="%.2f"),
                             "touches": "Times price turned here",
                             "distance": st.column_config.NumberColumn("Distance from close", format="%+.1f%%"),
                             "last": "Last turned"})
            st.caption("Support is where buyers stepped in before; resistance is where sellers did. Each touch adds "
                       "strength. When a level breaks it often flips role: old resistance becomes new support.")
        else:
            st.caption("Not enough swing points yet to find repeated levels.")

        st.markdown("#### Every pattern's track record on this symbol")
        if htab.empty:
            st.caption("No completed pattern breakouts in this symbol's history yet.")
        else:
            st.dataframe(htab, hide_index=True, width="stretch", column_config={
                "pattern": "Pattern", "seen": "Breakouts",
                "expected_dir_pct": st.column_config.NumberColumn("Broke the textbook way", format="%.0f%%"),
                "target_first_pct": st.column_config.NumberColumn("Target before 'wrong' level", format="%.0f%%"),
                "avg_move": st.column_config.NumberColumn("Average move after costs", format="%+.2f%%")})
            st.caption("Found the way they'd have been seen at the time (no hindsight) and replayed from the next "
                       "open for up to 40 bars. Down-breaks measure whether exiting or avoiding was right; Mizan "
                       "never suggests short selling. Under 10 breakouts is too few to rely on.")

        st.markdown("#### Pattern guide: what each shape usually does next")
        names = list(patterns.GUIDE)
        for row in range(0, len(names), 4):
            cols = st.columns(4)
            for col, nm in zip(cols, names[row:row + 4]):
                b = patterns.INFO[nm][0]
                with col, st.container(border=True):
                    st.markdown(f"**{nm}**  \n<span class='small' style='color:{ {1: BUY, -1: SELL, 0: WAIT}[b] }'>"
                                f"{ {1: '▲ usually up', -1: '▼ usually down', 0: '◆ either way'}[b] }</span>",
                                unsafe_allow_html=True)
                    st.plotly_chart(guide_fig(nm), width="stretch", config={"displayModeBar": False, "staticPlot": True},
                                    key=f"guide_{nm}")
                    st.caption(patterns.INFO[nm][2])



def repeat_chart(res: cycles.Result, months: int) -> go.Figure:
    n = len(d)
    fig = go.Figure(go.Candlestick(x=d.date, open=d.open, high=d.high, low=d.low, close=d.close, name="Price",
                                   increasing_line_color=BUY, decreasing_line_color=SELL,
                                   increasing_fillcolor=BUY, decreasing_fillcolor=SELL, opacity=0.85))
    line = np.where(res.allowed, res.buy_line, np.nan)
    fig.add_trace(go.Scatter(x=d.date, y=line, mode="lines", name="Buy order (dip level)",
                             line=dict(color=BRASS, width=1.2, dash="dot"),
                             hovertemplate="Buy order at %{y:,.2f}<extra></extra>"))
    col_of = {"target": BUY, "stop": SELL, "time": WAIT, "open": MUTED}
    all_c = res.cycles + ([res.open] if res.open else [])
    for c_ in all_c:                                     # one line per round trip
        fig.add_trace(go.Scatter(x=[d.date.iloc[c_.buy_i], d.date.iloc[c_.sell_i]], y=[c_.buy, c_.sell],
                                 mode="lines", line=dict(color=col_of[c_.reason], width=2), showlegend=False,
                                 hoverinfo="skip"))
    if all_c:
        fig.add_trace(go.Scatter(
            x=[d.date.iloc[c_.buy_i] for c_ in all_c], y=[c_.buy for c_ in all_c], mode="markers", name="Buy",
            marker=dict(symbol="triangle-up", size=12, color=BUY, line=dict(width=1, color=INK)),
            text=[f"Buy {px(c_.buy)}<br>{c_.shares:,.6g} {mkt.unit}" for c_ in all_c],
            hovertemplate="%{text}<extra></extra>"))
        done = res.cycles
        if done:
            fig.add_trace(go.Scatter(
                x=[d.date.iloc[c_.sell_i] for c_ in done], y=[c_.sell for c_ in done], mode="markers+text",
                name="Sell", marker=dict(symbol="triangle-down", size=12, color=[col_of[c_.reason] for c_ in done],
                                         line=dict(width=1, color=INK)),
                text=[f"{c_.pnl:+,.0f}" for c_ in done], textposition="top center",
                textfont=dict(size=10, color=[col_of[c_.reason] for c_ in done]),
                customdata=[[px(c_.sell), {"target": "Profit taken", "stop": "Stop-loss", "time": "Time limit"}[c_.reason],
                             c_.bars] for c_ in done],
                hovertemplate="Sell %{customdata[0]} (%{customdata[1]}, %{customdata[2]} days): %{text}<extra></extra>"))
    end = d.date.iloc[-1]
    future = future_dates(end, 25)[-1]
    if res.open:
        for y, word, cc in ((res.next_sell, "Your sell order", BUY), (res.next_stop, "Stop-loss", SELL),
                            (res.open.buy, "Bought at", TEXT)):
            if np.isfinite(y):
                fig.add_shape(type="line", x0=end, x1=future, y0=y, y1=y,
                              line=dict(color=cc, width=1.5, dash="dash"))
                fig.add_annotation(x=future, y=y, xanchor="right", yanchor="bottom", showarrow=False,
                                   text=f"{word} {px(y)}", font=dict(size=11, color=cc))
    elif np.isfinite(res.next_buy):
        fig.add_shape(type="line", x0=end, x1=future, y0=res.next_buy, y1=res.next_buy,
                      line=dict(color=BRASS, width=2, dash="dash"))
        fig.add_annotation(x=future, y=res.next_buy, xanchor="right", yanchor="top", showarrow=False,
                           text=f"Next buy order {px(res.next_buy)}", font=dict(size=11, color=BRASS))
    base_layout(fig, 560)
    fig.update_layout(hovermode="closest", legend=dict(orientation="h", y=1.04, x=0))
    start_ = d.date.max() - pd.DateOffset(months=months)
    fig.update_xaxes(range=[start_, future], rangeslider=dict(visible=True, thickness=0.06))
    vis = d[d.date >= start_]
    ys = [vis.low.min(), vis.high.max()] + [y for y in (res.next_buy, res.next_sell, res.next_stop) if np.isfinite(y)]
    pad = (max(ys) - min(ys)) * 0.06
    fig.update_yaxes(range=[min(ys) - pad, max(ys) + pad])
    if not is_crypto:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def repeat_section(cost_pct: float, lot: int) -> None:
    st.markdown("#### Repeat: buy the dip, take profit, do it again")
    st.caption("A buy order waits a set % below the recent high. When price dips to it you buy; a sell order "
               "waits at your profit target. After the sale, a new buy order waits for the next dip. The chart "
               "replays exactly that on this symbol's history, then shows where today's orders would sit.")
    r1, r2, r3 = st.columns(3)
    with r1:
        cap = st.number_input(f"Amount per trade ({mkt.currency})", min_value=100.0,
                              value=100_000.0 if not is_crypto else 1_000.0,
                              step=10_000.0 if not is_crypto else 100.0, key="rp_cap")
        how = st.radio("When to buy", ["When it dips from its recent high", "On a Buy signal"], key="rp_entry")
        dip_entry = how.startswith("When it dips")
        dip = st.slider("Buy when it's this % below the recent high", 1.0, 20.0, 4.0, 0.5, key="rp_dip",
                        disabled=not dip_entry)
        look = st.select_slider("Recent high = highest price of the last", [5, 10, 20, 50, 100], 20,
                                format_func=lambda x: f"{x} days", key="rp_look", disabled=not dip_entry)
    with r2:
        tp_by = st.radio("Take profit by", ["Percent", "Amount"], horizontal=True, key="rp_tpby")
        if tp_by == "Percent":
            tp = st.slider("Sell when it's this % above your buy price", 0.5, 30.0, 3.0, 0.5, key="rp_tp")
        else:
            amt = st.number_input(f"Profit per trade, after costs ({mkt.currency})", min_value=1.0,
                                  value=2_000.0 if not is_crypto else 20.0, step=500.0 if not is_crypto else 10.0,
                                  key="rp_amt")
            ref = float(last.close)
            sh_ = planner.shares_for(cap, ref, lot, mkt.fractional, cost_pct)
            sp_ = planner.sell_price_for_profit(sh_, ref, amt, cost_pct, 1e-8)
            tp = max(0.1, (sp_ / ref - 1) * 100) if sh_ > 0 else 3.0
            st.markdown(f"That is about **{tp:+.2f}%** at today's price.")
        sl = st.slider("Stop-loss % below the buy (0 = none)", 0.0, 30.0, 8.0, 0.5, key="rp_sl")
        if sl == 0:
            st.caption(f":orange[Without a stop, one stock that keeps falling can tie up your money for months.]")
    with r3:
        mb = st.slider("Sell anyway after this many days (0 = never)", 0, 120, 20, key="rp_mb")
        trend_f = st.checkbox("Only buy dips in a long-term uptrend (above the 200-day average)", True, key="rp_trend")
        exit_f = st.checkbox("Don't buy on days the signal says Exit", True, key="rp_exit")


    res = cycles.run(d, cap, dip, tp, sl, mb, look, "dip" if dip_entry else "signal", trend_f, exit_f,
                     cost_pct, lot, mkt.fractional)
    z_rp = zoom_control("rp", "1Y")
    fig_r = repeat_chart(res, 12)
    fig_r.update_xaxes(rangeslider=dict(visible=False))
    apply_zoom(fig_r, d, z_rp, future_dates(d.date.iloc[-1], 25)[-1],
               extra=[res.next_buy, res.next_sell, res.next_stop])
    st.plotly_chart(fig_r, width="stretch", config=CHART_CFG)
    st.caption("▲ green = buy. ▼ = sell, labelled with the profit or loss after costs: green = profit taken, "
               "red = stop-loss, amber = time limit. The dotted line is where the buy order waited each day; "
               "gaps mean a filter (downtrend or Exit signal) kept you out. Zoom out or drag the chart to "
               "see earlier trades.")

    n_c = len(res.cycles)
    yrs = max((d.date.iloc[-1] - d.date.iloc[0]).days / 365.25, 0.1)
    tiles = [
        ("Total profit after costs", f"{res.total:+,.0f}", f"over {yrs:.1f} years, {n_c} round trips",
         BUY if res.total > 0 else SELL),
        ("Profit taken / losses", f"{res.wins} / {res.losses}",
         f"win rate {res.win_rate:.0f}%" if n_c else "no completed trades", TEXT),
        ("Average days per trade", f"{res.avg_days:.0f}" if n_c else "–", f"longest {res.max_days} days", TEXT),
        ("Worst single trade", f"{res.worst_cycle:+,.0f}", f"deepest dip while holding {res.worst_dip:.1f}%", SELL),
        ("Last 12 months", f"{res.last_year_total:+,.0f}", f"{res.last_year_cycles} round trips",
         BUY if res.last_year_total > 0 else SELL),
        ("Buy and hold instead", f"{res.buy_hold:+,.0f}", f"in the market {res.in_market_pct:.0f}% of the time with dips",
         BUY if res.buy_hold > 0 else SELL),
    ]
    st.markdown('<div class="tiles">' + "".join(
        f'<div class="tile"><div class="small">{a_}</div><div class="tv" style="color:{c_}">{b_}</div>'
        f'<div class="small">{t_}</div></div>' for a_, b_, t_, c_ in tiles) + "</div>", unsafe_allow_html=True)
    avg_win = np.mean([x.pnl for x in res.cycles if x.pnl > 0]) if res.wins else 0
    avg_loss = np.mean([x.pnl for x in res.cycles if x.pnl <= 0]) if res.losses else 0
    if res.losses and avg_win > 0:
        st.caption(f"An average profit of {avg_win:+,.0f} against an average loss of {avg_loss:+,.0f}: one loss "
                   f"cancels about {abs(avg_loss) / avg_win:.1f} wins. That's why the win rate alone doesn't "
                   "tell you whether this makes money; the total does.")

    # what to do now
    with st.container(border=True):
        st.markdown('<div class="meta">Your next move</div>', unsafe_allow_html=True)
        if res.open:
            o_ = res.open
            st.markdown(
                f'<div class="status" style="color:{BUY}">Holding: sell order at {px(res.next_sell)}</div>'
                f'<p>The replay bought {o_.shares:,.6g} {mkt.unit} at {px(o_.buy)} on '
                f'{d.date.iloc[o_.buy_i]:%d %b %Y} ({o_.bars} days ago); now {o_.pnl:+,.0f} after costs. Keep the '
                f'sell order at <b>{px(res.next_sell)}</b>'
                + (f' and the stop at <b>{px(res.next_stop)}</b>' if np.isfinite(res.next_stop) else "")
                + (f'. Time limit: sell by day {mb} if neither hits.' if mb else ".") + "</p>",
                unsafe_allow_html=True)
            if st.button(f"Call me at the target ({px(res.next_sell)})" +
                         (f" or the stop ({px(res.next_stop)})" if np.isfinite(res.next_stop) else ""), key="rp_al1"):
                mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=float(o_.buy),
                                     target=float(res.next_sell),
                                     stop=float(res.next_stop) if np.isfinite(res.next_stop) else 0.0,
                                     qty=float(o_.shares), kind="swing"))
                st.success("Watching. Alerts and phone calls are set up in the Day & swing tab.")
        elif not res.filter_ok:
            st.markdown(f'<div class="status" style="color:{WAIT}">Wait: no buy order today</div>'
                        f'<p>Not buying because {res.filter_why}. The plan restarts when that clears.</p>',
                        unsafe_allow_html=True)
        elif np.isfinite(res.next_buy):
            sh_n = planner.shares_for(cap, res.next_buy, lot, mkt.fractional, cost_pct)
            sell_n = res.next_buy * (1 + tp / 100)
            prof_n = planner.net_result(sh_n, res.next_buy, sell_n, cost_pct)[0]
            gap = (res.next_buy / last.close - 1) * 100
            st.markdown(
                f'<div class="status" style="color:{BRASS}">Place a buy order at {px(res.next_buy)}</div>'
                f'<p>That is {gap:+.1f}% from today\'s close ({dip:g}% below the {look}-day high). If it fills, '
                f'buy {sh_n:,.6g} {mkt.unit}, then place a sell order at <b>{px(sell_n)}</b> '
                f'(profit about <b>{prof_n:+,.0f}</b> after costs)'
                + (f' with a stop at {px(res.next_buy * (1 - sl / 100))}' if sl > 0 else "") + ".</p>",
                unsafe_allow_html=True)
            if st.button(f"Call me when it dips to {px(res.next_buy)}", key="rp_al2"):
                mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=float(last.close),
                                     target=float(sell_n), stop=float(res.next_buy), qty=float(sh_n), kind="buyzone"))
                st.success("Watching for the dip. You'll get a message (and a call, if set up in the Day & swing "
                           "tab) when price reaches your buy price.")
        else:
            st.markdown(f'<div class="status" style="color:{WAIT}">Waiting for a Buy signal</div>'
                        "<p>This mode buys the morning after a Buy signal. None today.</p>", unsafe_allow_html=True)

    tbl = cycles.table(res, d)
    with st.expander(f"Every trade in the replay ({len(tbl)})"):
        if tbl.empty:
            st.caption("No trades with these settings.")
        else:
            st.dataframe(tbl, hide_index=True, width="stretch", column_config={
                "buy_date": "Bought", "buy": st.column_config.NumberColumn("Buy", format="%.4g"),
                "sell_date": "Sold", "sell": st.column_config.NumberColumn("Sell", format="%.4g"), "days": "Days",
                "result": st.column_config.NumberColumn("Result after costs", format="%+,.0f"),
                "result_pct": st.column_config.NumberColumn("Result %", format="%+.2f%%"),
                "worst_dip": st.column_config.NumberColumn("Deepest dip while holding", format="%.1f%%"),
                "how": "How it ended"})
    with st.expander("Which dip and profit settings worked best here?"):
        g = cycles.grid(d, cap, sl_pct=sl, max_bars=mb, lookback=look, entry="dip", trend_filter=trend_f,
                        avoid_exit=exit_f, cost_pct=cost_pct, lot=lot, fractional=mkt.fractional)
        pv = g.pivot(index="dip", columns="tp", values="total")
        hm = go.Figure(go.Heatmap(z=pv.values, x=[f"+{c_}%" for c_ in pv.columns], y=[f"−{r_}%" for r_ in pv.index],
                                  colorscale=[[0, SELL], [0.5, PANEL], [1, BUY]], zmid=0,
                                  text=[[f"{v:+,.0f}" for v in row] for row in pv.values], texttemplate="%{text}",
                                  hovertemplate="Buy dip %{y}, take profit %{x}: %{text}<extra></extra>"))
        base_layout(hm, 320)
        hm.update_xaxes(title_text="Take profit at", showspikes=False)
        hm.update_yaxes(title_text="Buy when down from the high", showspikes=False)
        st.plotly_chart(hm, width="stretch", config={"displayModeBar": False})
        st.caption("Total profit after costs for each pair of settings, with your stop, time limit and filters. "
                   "Careful: the best cell is partly luck. Settings that are good across a whole patch of "
                   "neighbouring cells are more trustworthy than one bright cell, and past results can change.")
    with st.expander("What these numbers mean"):
        st.markdown('<div class="defs">' + "".join(f"<div><b>{t_}</b><p>{x_}</p></div>" for t_, x_ in [
            ("Buy order (dip level)", "Each day, the buy order sits a set % below the highest price of the last "
             "few days. If price falls to it, you buy at that price (or lower, if it opened below)."),
            ("Round trip", "One buy and the sale that follows it. Only one trade is open at a time, with the "
             "same amount each time (profits aren't added to the next trade)."),
            ("Profit taken", "The sell order at your target filled."),
            ("Stop-loss", "Price fell to your stop and you sold at a loss. Small profits only add up if the "
             "stop-losses are kept rare and not too big."),
            ("Time limit", "Neither the target nor the stop came within the days you allowed; sold at that day's close."),
            ("Deepest dip while holding", "How far below your buy price it went before the trade ended. This "
             "is the drop you need the patience (and the stop-loss) to sit through."),
            ("Buy and hold instead", "What the same amount would have made by buying once at the start and "
             "holding. If it beats the repeat plan, trading in and out added costs without adding profit."),
            ("Filters", "The long-term-uptrend filter stops you buying dips in a falling stock (a 'falling "
             "knife'). The Exit filter skips days when the signal says get out."),
        ]) + "</div>", unsafe_allow_html=True)


if is_open(top_trade, tab_plan):
    with tab_plan:
        st.markdown(f"### Profit planner for {pair}")
        st.caption("Tell it how much you'll invest, where you'll buy and where you want to sell. It works out "
                   "the shares, the profit after costs, a stop-loss, and how often this exact trade worked on "
                   "this symbol before, with and without a Buy signal.")
        style = st.radio("Trade style", ["Quick profit (a few days)", "Long term (months)",
                                         "Repeat: buy dips, take profit"], horizontal=True, key="pl_style")
        quick = style.startswith("Quick")
        repeat = style.startswith("Repeat")
        with st.expander("Costs and lot size"):
            k1, k2 = st.columns(2)
            pl_cost = k1.number_input("Costs per side, % (commission, taxes, slippage)", 0.0, 2.0,
                                      float(mkt.cost_per_side * 100), 0.05, key="pl_cost")
            pl_lot = k2.number_input("Buy in lots of (shares)", 1, 10_000, 1, key="pl_lot", disabled=mkt.fractional,
                                     help="If your broker only accepts round lots (for example 500 shares), set it here.")
            st.caption("Check your broker's actual commission and taxes; very low-priced shares often pay a "
                       "per-share minimum that makes costs higher than a simple percentage.")
        if repeat:
            repeat_section(pl_cost, int(pl_lot))
        else:
            dec = 2 if not is_crypto else max(2, int(-np.floor(np.log10(max(last.close, 1e-12)))) + 3)
            tick = 10.0 ** -dec
            fmt_p = f"%.{dec}f"
            c1, c2, c3 = st.columns(3)
            with c1:
                pl_cap = st.number_input(f"Amount to invest ({mkt.currency})", min_value=100.0, value=100_000.0 if not is_crypto
                                         else 1_000.0, step=10_000.0 if not is_crypto else 100.0, key="pl_cap")
                pl_buy = st.number_input("Buy price", min_value=tick, value=float(round(last.close, dec)), step=tick,
                                         format=fmt_p, key="pl_buy")
            with c2:
                goal = st.radio("Set the goal by", ["Profit amount", "Sell price"], horizontal=True, key="pl_goal")
                shares_ = planner.shares_for(pl_cap, pl_buy, int(pl_lot), mkt.fractional, pl_cost)
                if goal == "Profit amount":
                    pl_profit = st.number_input(f"Profit you want, after costs ({mkt.currency})", min_value=1.0,
                                                value=2_000.0 if quick and not is_crypto else 20.0 if quick else
                                                float(round(pl_cap * 0.2, -2)), step=500.0 if not is_crypto else 10.0,
                                                key=f"pl_profit_{quick}")
                    pl_sell = planner.sell_price_for_profit(shares_, pl_buy, pl_profit, pl_cost, tick)
                    st.markdown(f"Sell price needed: **{px(pl_sell)}** ({(pl_sell / pl_buy - 1) * 100:+.2f}%)")
                else:
                    pl_sell = st.number_input("Sell (take-profit) price", min_value=tick,
                                              value=float(planner.round_tick(pl_buy * (1.03 if quick else 1.2), tick, True)),
                                              step=tick, format=fmt_p, key=f"pl_sell_{quick}")
            with c3:
                if quick:
                    auto_stop = pl_buy * (1 - max((pl_sell / pl_buy - 1), 0.7 * last.atr / last.close))
                else:
                    sma = last.sma200 if pd.notna(last.sma200) and last.sma200 < pl_buy else np.nan
                    auto_stop = max(pl_buy * 0.85, sma * 0.97) if np.isfinite(sma) else pl_buy * 0.85
                auto_stop = planner.round_tick(auto_stop, tick, up=False)
                pl_auto = st.toggle(f"Automatic stop-loss ({px(auto_stop)})", value=True, key=f"pl_auto_{quick}")
                pl_stop = auto_stop if pl_auto else st.number_input("Stop-loss price", min_value=tick,
                                                                    value=float(auto_stop), step=tick, format=fmt_p,
                                                                    key=f"pl_stop_{quick}")
                if quick:
                    pl_hold = st.slider("Most days you'll wait", 1, 20, 5, key="pl_hold_q")
                else:
                    months = st.slider("Most months you'll hold", 1, 12, 6, key="pl_hold_l")
                    pl_hold = int(months * mkt.bars_per_year / 12)
            if not (pl_sell > pl_buy > pl_stop):
                st.warning("The prices must go: stop-loss below the buy price, and sell price above it.")
            else:
                pp = planner.build(d, pl_cap, pl_buy, pl_sell, pl_stop, pl_hold, pl_cost,
                                   "quick" if quick else "long", int(pl_lot), mkt.fractional,
                                   sim.matches.date.tolist() if sim.n else None, ready.verdict)
                mark = {"pass": ("✓", BUY), "warn": ("!", WAIT), "fail": ("✕", SELL)}
                v1, v2 = st.columns([1.05, 1])
                with v1, st.container(border=True):
                    st.markdown(
                        f'<div class="meta">{"Quick trade" if quick else "Long-term trade"} check</div>'
                        f'<div class="sigword" style="color:{TONE[pp.tone]};font-size:1.8rem">{pp.verdict}</div>'
                        + "".join(f'<div class="reason"><b style="color:{mark[a][1]};flex:0 0 1.1rem">{mark[a][0]}</b>'
                                  f'<span>{b}</span></div>' for a, b in pp.reasons)
                        + (f'<p class="small" style="margin-top:.6rem">{pp.realism}</p>' if pp.realism else ""),
                        unsafe_allow_html=True)
                with v2, st.container(border=True):
                    unit = mkt.unit
                    st.markdown(
                        f'<div class="lvl"><span>{unit.title()} to buy</span><span>{pp.shares:,.6g}</span></div>'
                        f'<div class="lvl"><span>Money used</span><span>{pp.invested:,.2f}</span></div>'
                        f'<div class="lvl"><span>Sell at (target)</span><span style="color:{BUY}">{px(pp.sell)} '
                        f'({pp.target_pct:+.2f}%)</span></div>'
                        f'<div class="lvl"><span>Profit after costs, if the target hits</span>'
                        f'<span style="color:{BUY}">{pp.profit:+,.0f}</span></div>'
                        f'<div class="lvl"><span>Stop-loss</span><span style="color:{SELL}">{px(pp.stop)} '
                        f'({-pp.stop_pct:+.2f}%)</span></div>'
                        f'<div class="lvl"><span>Loss after costs, if the stop hits</span>'
                        f'<span style="color:{SELL}">{pp.loss:+,.0f}</span></div>'
                        f'<div class="lvl"><span>Costs (both sides)</span><span>{pp.costs:,.0f}</span></div>'
                        f'<div class="lvl"><span>Reward : risk</span><span>{pp.rr:.2f}</span></div>'
                        f'<div class="lvl"><span>Win rate needed to break even</span><span>{pp.breakeven_wr:.0f}%</span></div>',
                        unsafe_allow_html=True)

                st.markdown("#### If you had made this exact trade in the past")
                st.dataframe(pp.odds, hide_index=True, width="stretch", column_config={
                    "group": "Bought after", "cases": "Cases",
                    "target_pct": st.column_config.NumberColumn("Target hit first", format="%.0f%%"),
                    "stop_pct": st.column_config.NumberColumn("Stop hit first", format="%.0f%%"),
                    "time_pct": st.column_config.NumberColumn(f"Neither within {pl_hold} {'days' if quick else 'bars'}", format="%.0f%%"),
                    "median_days": st.column_config.NumberColumn("Typical days to target", format="%.0f"),
                    "avg_ret": st.column_config.NumberColumn("Average result after costs", format="%+.2f%%")})
                st.caption("Each row replays buying the next morning after those days, with your target, stop and time "
                           "limit (in %). Compare the Buy-signal rows with 'Any day': that gap is what the signal adds. "
                           f"Win rate must beat {pp.breakeven_wr:.0f}% to make money at this target and stop.")

                st.markdown("#### How to place this trade")
                steps = [
                    f"Wait for the right day: today's signal should be a Buy and Trade check should not say Skip. "
                    f"{'Right now it says: ' + ready.verdict + '.'}",
                    f"Buy {pp.shares:,.6g} {mkt.unit} with a limit order at {px(pl_buy)} (don't chase it higher: "
                    "every tick you pay above your plan eats the profit).",
                    f"As soon as you're filled, place a sell (limit) order at {px(pp.sell)} for the full quantity. "
                    f"That locks in the {pp.profit:+,.0f} if price gets there, even when you aren't watching.",
                    f"Decide the exit for the bad case now: if price closes below {px(pp.stop)}, sell. "
                    "Use the alert below so you don't have to stare at the screen.",
                    (f"Time limit: if the target hasn't come within {pl_hold} trading days, sell at the close. "
                     "Money stuck in a trade that isn't moving could be working elsewhere.") if quick else
                    (f"Review once a week. Hold while price stays above its 200-day average and the weekly trend is up; "
                     f"if it closes below {px(pp.stop)}, exit. Re-check after {months} months."),
                    "Keep each trade small enough that a loss doesn't hurt: many small wins are undone by one big "
                    "loss without a stop.",
                ]
                st.markdown("\n".join(f"{k}. {t_}" for k, t_ in enumerate(steps, 1)))
                if st.button("Watch this trade (alert at the target and the stop)", key=f"pl_watch_{quick}"):
                    mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=float(pl_buy),
                                         target=float(pp.sell), stop=float(pp.stop), qty=float(pp.shares),
                                         kind="day" if quick else "swing"))
                    st.success("Watching. Alerts and phone calls are set up in the Day & swing tab.")

                with st.expander("What these numbers mean"):
                    st.markdown('<div class="defs">' + "".join(f"<div><b>{t_}</b><p>{x_}</p></div>" for t_, x_ in [
                        ("Profit after costs", "Shares × (sell − buy), minus commission, taxes and slippage on both the "
                         "buy and the sell. On small targets costs are a big share of the profit, so they're always included."),
                        ("Reward : risk", "Profit if the target hits divided by the loss if the stop hits. Below 1 means "
                         "you risk more than you can make, so you need to be right more often than you're wrong."),
                        ("Win rate needed to break even", "With this target and stop, the share of trades that must "
                         "win just to make zero. Small targets with wide stops need a high win rate."),
                        ("Target hit first", "Of the past cases, how often price reached your sell price before your "
                         "stop-loss, within your time limit."),
                        ("Neither within the time limit", "Cases where price reached neither level in time; you'd have "
                         "sold at that day's close."),
                        ("Typical days to target", "The middle (median) number of trading days it took when the target was reached."),
                        ("Quick vs long term", "Quick: a small target in days, only on a Buy signal, with a tight time "
                         "limit. Long term: a bigger target over months, only while price is above its 200-day average "
                         "and the weekly trend is up, with a wider stop."),
                    ]) + "</div>", unsafe_allow_html=True)

if is_open(top_trade, tab_day):
    with tab_day:
        st.markdown(f"### Day trade or short swing on {pair}")
        st.caption("Plans the NEXT session from the latest completed daily candle, then replays the exact same "
                   "trade on every similar past day to show how often a small target was really hit first."
                   + ("" if is_crypto else " PSX data is end of day, so use this after the close to plan tomorrow."))
        k1, k2, k3, k4 = st.columns(4)
        style = k1.radio("Trade type", ["One-day (sell same day)", "Short swing"], key="dt_style")
        one_day = style.startswith("One-day")
        hold = 1 if one_day else k2.select_slider("Hold for up to", [2, 3, 5, 10], value=3, key="dt_hold",
                                                  format_func=lambda x: f"{x} days")
        if one_day:
            k2.markdown(f'<div class="small" style="margin-top:1.8rem">Sold by the close of the next '
                        f'{"UTC day" if is_crypto else "session"}, win or lose.</div>', unsafe_allow_html=True)
        sl_atr = k3.select_slider("Stop distance (× ATR)", [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
                                  value=0.75 if one_day else 1.25, key=f"dt_sl_{one_day}",
                                  help=f"ATR is the typical daily swing, now {snap['atr_pct'] or 0:.1f}% of price.")
        entry_pick = k4.selectbox("Entry rule", ["Setup's own rule", "Next open", "Buy-stop above today's high"],
                                  key="dt_entry")
        mode = {"Next open": "open", "Buy-stop above today's high": "stop"}.get(entry_pick)
        dp = daytrade.day_plan(dd, mkt.cost_per_side, sl_atr, hold, mode, account, risk_pct, max_pos,
                               mkt.fractional)
        dtone = {"buy": "buy", "avoid": "sell", "wait": "wait"}[dp.tone]
        _, btone = daytrade.bias_word(dp.bias)

        left, right = st.columns([1, 1.15])
        with left, st.container(border=True):
            st.markdown(
                f'<div class="meta">Setup on {snap["date"]}</div>'
                f'<div class="status" style="color:{TONE[dtone]}">{dp.setup}</div><p>{dp.why}</p>'
                f'<div class="lvl"><span>Next-day bias</span><span style="color:{TONE[btone]}">'
                f'{dp.bias_label} ({dp.bias:+.0f} of ±5)</span></div>'
                f'<div class="lvl"><span>Entry rule</span><span>{dp.entry_text}</span></div>'
                f'<div class="lvl"><span>Daily signal</span><span style="color:{TONE[tone]}">{label}</span></div>'
                f'<div class="lvl"><span>Typical daily swing (ATR)</span><span>{px(dp.atr)} '
                f'({snap["atr_pct"] or 0:.1f}%)</span></div>', unsafe_allow_html=True)
            for n_ in dp.notes:
                st.caption("• " + n_)
        with right, st.container(border=True):
            pk = dp.pick
            if pk is None:
                st.markdown(f'<div class="meta">Chance of booking a small profit</div>'
                            f'<div class="status" style="color:{SELL}">No edge found</div>', unsafe_allow_html=True)
                st.markdown("None of the tested targets made money after costs on this symbol with this stop and "
                            "entry rule (or there were too few cases). The honest call is to skip this "
                            "trade, or try a different stop distance or entry rule above.")
            else:
                st.markdown(
                    f'<div class="meta">Chance the target is hit before the stop</div>'
                    f'<div class="sigword" style="color:{BUY if pk.p_target >= 50 else WAIT}">{pk.p_target:.0f}%</div>'
                    f'<div class="meta">Likely range {pk.lo:.0f}–{pk.hi:.0f}% · from {dp.pick_from}</div>',
                    unsafe_allow_html=True)
                st.markdown(
                    f'<div class="lvl"><span>Target touched at some point (ignoring the stop)</span><span>{pk.p_touch:.0f}%</span></div>'
                    f'<div class="lvl"><span>Stopped out first (incl. same-candle ties)</span>'
                    f'<span style="color:{SELL}">{pk.p_stop + pk.p_both:.0f}%</span></div>'
                    f'<div class="lvl"><span>Neither: sold at the {"close" if one_day else f"close of day {hold}"}</span>'
                    f'<span>{pk.p_time:.0f}% (avg {0 if pd.isna(pk.time_avg) else pk.time_avg:+.2f}%)</span></div>'
                    f'<div class="lvl"><span>Average result per trade after costs</span>'
                    f'<span style="color:{BUY if pk.avg > 0 else SELL}">{pk.avg:+.2f}%</span></div>'
                    + (f'<div class="lvl"><span>Buy-stop got filled</span><span>{pk.fill:.0f}% of the time</span></div>'
                       if dp.entry_mode == "stop" else ""), unsafe_allow_html=True)
                st.caption(dp.sample_note + " When a candle touched both the target and the stop, it is counted "
                           "as a loss, because a daily candle can't show which came first.")

        if dp.target is not None:
            def dpct(x):
                return f"{(x / dp.entry - 1) * 100:+.2f}%"
            tiles = [
                ("Entry", px(dp.entry), "Est. fill: today's close" if dp.entry_mode == "open"
                 else "Buy-stop trigger", TEXT),
                ("Stop-loss", px(dp.stop), f"{sl_atr} × ATR, {dpct(dp.stop)}", SELL),
                ("Target (book profit)", px(dp.target), f"{dp.pick.tp_atr} × ATR, {dpct(dp.target)}", BUY),
                ("Stretch target", px(dp.target2), f"{dpct(dp.target2)}, only with a trailing stop", BUY),
                ("If neither hits", "Sell at close" if one_day else f"Sell on day {hold}",
                 "No overnight hope trades" if one_day else "Time stop", BRASS),
            ]
            st.markdown('<div class="tiles">' + "".join(
                f'<div class="tile"><div class="small">{a}</div><div class="tv" style="color:{col}">{b}</div>'
                f'<div class="small">{c}</div></div>' for a, b, c, col in tiles) + "</div>", unsafe_allow_html=True)
            st.caption("If the session opens far from today's close, move every level by the same amount: the "
                       "distances in ATR are what was tested, not the exact prices.")
            if dp.units:
                qty = f"{dp.units:,.6f}".rstrip("0").rstrip(".") if mkt.fractional else f"{dp.units:,.0f}"
                st.markdown(
                    f'<div class="lvl"><span>{mkt.unit.capitalize()} to buy (risking {risk_pct}% at the stop)</span><span>{qty}</span></div>'
                    f'<div class="lvl"><span>Capital used</span><span>{money(dp.capital, mkt)}</span></div>'
                    f'<div class="lvl"><span>Profit at target after costs</span><span style="color:{BUY}">{money(dp.profit_at_target, mkt)}</span></div>'
                    f'<div class="lvl"><span>Loss if stopped</span><span style="color:{SELL}">{money(dp.risk_amount, mkt)}</span></div>',
                    unsafe_allow_html=True)
            if dp.tone != "buy":
                st.warning(f"Today's setup is '{dp.setup}'. Levels are shown for reference; the rules don't call "
                           "this a day to buy.")

        st.markdown("#### Every target tested")
        which = st.radio("Sample", ["Days with the same setup", "Every day (baseline)"], horizontal=True,
                         key="dt_sample", label_visibility="collapsed")
        tbl = (dp.levels if which.startswith("Days") else dp.base_levels).copy()
        tbl["price"] = dp.entry + tbl.tp_atr * dp.atr
        tbl["p_lost"] = tbl.p_stop + tbl.p_both
        tbl["range"] = tbl.apply(lambda r: f"{r.lo:.0f}–{r.hi:.0f}%" if r.n else "", axis=1)
        st.dataframe(
            tbl[["tp_atr", "tp_pct", "price", "p_target", "range", "p_touch", "p_lost", "p_time", "avg", "n"]],
            hide_index=True, width="stretch",
            column_config={
                "tp_atr": st.column_config.NumberColumn("Target (× ATR)", format="%.2f"),
                "tp_pct": st.column_config.NumberColumn("Target size", format="+%.2f%%"),
                "price": st.column_config.NumberColumn("Target price"),
                "p_target": st.column_config.NumberColumn("Hit first", format="%.0f%%",
                                                          help="Target reached before the stop."),
                "range": st.column_config.TextColumn("Likely range", help="95% range for the true rate."),
                "p_touch": st.column_config.NumberColumn("Touched at all", format="%.0f%%"),
                "p_lost": st.column_config.NumberColumn("Stopped", format="%.0f%%"),
                "p_time": st.column_config.NumberColumn("Neither", format="%.0f%%"),
                "avg": st.column_config.NumberColumn("Avg after costs", format="%+.2f%%",
                                                     help="This decides whether it pays, not the hit rate."),
                "n": st.column_config.NumberColumn("Cases"),
            })
        st.caption(f"Smaller targets get hit more often but earn less, and costs ({mkt.cost_per_side * 200:.2f}% "
                   "round trip) eat a bigger share of them. Pick the row with the best 'Avg after costs' that has "
                   "30+ cases, not the one with the highest hit rate.")

        e1, e2 = st.columns([1.3, 1])
        with e1, st.container(border=True):
            st.markdown("**Which setups have worked on this symbol** (target 0.5 × ATR, same stop)")
            sh = daytrade.setup_history(dd, sl_atr, 0.5, hold, mkt.cost_per_side)
            st.dataframe(sh, hide_index=True, width="stretch", column_config={
                "setup": "Setup", "entry": "Entry", "seen": "Seen", "trades": "Trades",
                "p_target": st.column_config.NumberColumn("Target first", format="%.0f%%"),
                "p_stop": st.column_config.NumberColumn("Stopped", format="%.0f%%"),
                "avg": st.column_config.NumberColumn("Avg after costs", format="%+.2f%%")})
        with e2, st.container(border=True):
            st.markdown("**Pivot levels for the next session**")
            piv = daytrade.pivots(d)
            st.markdown("".join(
                f'<div class="lvl"><span style="color:{BUY if k.startswith(("R", "Camarilla H")) else SELL if k.startswith(("S", "Camarilla L")) else TEXT}">'
                f'{k}</span><span>{px(v)}</span></div>' for k, v in piv.items()), unsafe_allow_html=True)
            st.caption("Day traders watch these. Above the pivot = buyers in control; R1/R2 are natural places "
                       "to book profit, S1/S2 places where a stop often sits.")

        st.markdown("### 💼 I already own this: book a small profit and get out")
        st.caption("Enter what you paid. Mizan works out your profit after costs, the sell price for your goal, a "
                   "stop that protects your cash, and how often each sell price was reached in the past.")
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns(4)
            h_buy = h1.number_input("My buy price", min_value=0.0, value=float(last.close), format="%.6g",
                                    key=f"h_buy_{symbol}")
            h_qty = h2.number_input(f"{mkt.unit.capitalize()} I own", min_value=0.0, value=0.0,
                                    key=f"h_qty_{symbol}")
            h_goal = h3.select_slider("Profit I want (after costs)", [0.5, 1.0, 1.5, 2.0, 3.0, 5.0], value=1.0,
                                      format_func=lambda x: f"+{x:g}%", key="h_goal")
            h_hold = h4.select_slider("Get out within", [1, 2, 3, 5, 10], value=3, key="h_hold",
                                      format_func=lambda x: f"{x} day{'s' if x > 1 else ''}")
            if h_buy > 0:
                hp = daytrade.holder_plan(dd, h_buy, h_qty, h_goal, h_hold, mkt.cost_per_side, plan.stop,
                                          sum(bool(x) for _, x in plan.exit_checks), tone)
                htone = {"buy": BUY, "wait": WAIT, "sell": SELL}[hp.tone]
                st.markdown(
                    f'<div class="status" style="color:{htone}">{hp.headline}</div>'
                    f'<div class="lvl"><span>Today\'s close</span><span>{px(hp.close)}</span></div>'
                    f'<div class="lvl"><span>Profit / loss if sold at the close (after costs)</span>'
                    f'<span style="color:{BUY if hp.pnl_pct >= 0 else SELL}">{hp.pnl_pct:+.2f}%'
                    + (f" · {money(hp.pnl_amount, mkt)}" if h_qty else "") + '</span></div>'
                    f'<div class="lvl"><span>Money-back price (breakeven after costs)</span><span>{px(hp.breakeven)}</span></div>'
                    f'<div class="lvl"><span>Sell price for your +{h_goal:g}% goal</span>'
                    f'<span style="color:{BUY}">{px(hp.goal_price)}</span></div>'
                    f'<div class="lvl"><span>Protective stop</span><span style="color:{SELL}">{px(hp.stop)}</span></div>',
                    unsafe_allow_html=True)
                st.markdown("**What to do**")
                st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(hp.steps, 1)))
                st.dataframe(
                    hp.levels[["level", "price", "from_now", "p_target", "p_touch", "p_stop", "note"]],
                    hide_index=True, width="stretch",
                    column_config={
                        "level": "Sell level", "price": st.column_config.NumberColumn("Sell price"),
                        "from_now": st.column_config.NumberColumn("From today's close", format="%+.2f%%"),
                        "p_target": st.column_config.NumberColumn(f"Reached before stop ({h_hold}d)", format="%.0f%%"),
                        "p_touch": st.column_config.NumberColumn("Touched at all", format="%.0f%%"),
                        "p_stop": st.column_config.NumberColumn("Stop hit first", format="%.0f%%"),
                        "note": "Note"})
                st.caption(f"Odds replay every past day on this symbol ({hp.sample} days): from the next open, did "
                           f"price reach that level before the protective stop within {h_hold} "
                           f"day{'s' if h_hold > 1 else ''}? Same-candle ties count against you. A limit SELL order "
                           "at your price fills automatically, so you don't have to watch the screen.")
                sell_at = st.radio("Alert me at", [f"My goal ({px(hp.goal_price)})",
                                                   f"Money back ({px(hp.breakeven)})"],
                                   horizontal=True, key="h_alert_lvl")
                tgt = hp.goal_price if sell_at.startswith("My goal") else hp.breakeven
                if tgt <= hp.close:
                    st.caption("That price is already reached: you can sell now.")
                elif st.button("📞 Watch my position and call me at this price", key="h_watch"):
                    mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=h_buy,
                                         target=float(tgt), stop=float(hp.stop), qty=h_qty,
                                         kind="day" if h_hold == 1 else "swing"))
                    st.success("Watching. You'll be alerted at your sell price or the stop (see the list below).")

        st.markdown("### 📞 Call me when it's time to book profit")
        st.caption("Start watching a trade after you buy. The server checks the live price and alerts you the moment "
                   "the target or stop is touched, nearly reached, or (for a day trade) when square-off time comes.")
        ch = mgr.channels
        active = ch.active()
        with st.expander("Phone alert settings" + (f" ✓ {', '.join(active)}" if active else " (not set up yet)"),
                         expanded=not active):
            st.markdown("""
**Telegram voice call (rings your phone):** open Telegram, message **@CallMeBot_txtbot** and press
Start to allow calls, then enter your Telegram @username below. Free service by CallMeBot.

**Telegram message:** create a bot with **@BotFather** (it gives you a token), send your bot any message,
then get your chat ID from **@userinfobot**.

**WhatsApp message:** follow the WhatsApp steps at callmebot.com to get an API key for your number.

**Phone notification (easiest, no key):** install the free **ntfy** app, subscribe to a private topic name,
and enter the same name below. Alerts then appear in your phone's notification bar.

Save them as Colab Secrets so they load automatically: `CALLMEBOT_USER`, `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID`, `CALLMEBOT_PHONE`, `CALLMEBOT_APIKEY`, `NTFY_TOPIC`, `MIZAN_APP_URL`.""")
            s1, s2 = st.columns(2)
            f_call = s1.text_input("Telegram @username for voice calls", value=ch.call_user, key="ch_call")
            f_tgt = s1.text_input("Telegram bot token", type="password", key="ch_tgt",
                                  placeholder="Saved" if ch.tg_token else "Optional")
            f_tgc = s1.text_input("Telegram chat ID", value=ch.tg_chat, key="ch_tgc")
            f_wap = s2.text_input("WhatsApp number with country code", value=ch.wa_phone, key="ch_wap",
                                  placeholder="+923001234567")
            f_wak = s2.text_input("CallMeBot WhatsApp API key", type="password", key="ch_wak",
                                  placeholder="Saved" if ch.wa_key else "Optional")
            f_nt = s1.text_input("Phone notifications: ntfy topic", value=ch.ntfy_topic, key="ch_nt",
                                 help="Install the free ntfy app, subscribe to this topic, and alerts appear in your "
                                      "notification bar. See Today → Get Mizan on your phone.")
            f_url = s2.text_input("Your online Mizan link (opens when you tap a notification)", value=ch.app_url,
                                  key="ch_url", placeholder="https://your-name-mizan.streamlit.app")
            b1, b2 = st.columns(2)
            if b1.button("Save alert settings", key="ch_save"):
                mgr.channels = alerts.Channels(f_tgt.strip() or ch.tg_token, f_tgc.strip(), f_call.strip(),
                                               f_wap.strip(), f_wak.strip() or ch.wa_key, f_nt.strip(),
                                               ch.ntfy_server, f_url.strip())
                st.success("Saved for as long as this app keeps running.")
            if b2.button("Send a test alert", key="ch_test", disabled=not active):
                with st.spinner("Sending…"):
                    for line in alerts.send(mgr.channels, f"MIZAN test: alerts for {pair} are working."):
                        st.write(line)

        with st.container(border=True):
            w1, w2, w3, w4 = st.columns(4)
            base_entry = float(dp.entry)
            w_entry = w1.number_input("My buy price", value=base_entry, format="%.6g", key=f"w_e_{symbol}_{hold}")
            default_tp = float(dp.target) if dp.target is not None else base_entry + 0.5 * dp.atr
            w_tp = w2.number_input("Target (book profit)", value=default_tp, format="%.6g", key=f"w_t_{symbol}_{hold}")
            w_sl = w3.number_input("Stop-loss", value=float(dp.stop), format="%.6g", key=f"w_s_{symbol}_{hold}")
            w_qty = w4.number_input(f"{mkt.unit.capitalize()} bought", value=float(dp.units), min_value=0.0,
                                    key=f"w_q_{symbol}_{hold}")
            sq = None
            if one_day:
                q1, q2 = st.columns(2)
                sq_time = q1.text_input("Square-off reminder (local time, HH:MM)",
                                        value="23:45" if is_crypto else "15:15", key="w_sq")
                tz = q2.number_input("Your time zone (hours from UTC)", value=0.0 if is_crypto else 5.0,
                                     step=0.5, key="w_tz",
                                     help="Pakistan is +5. Check your market's closing time; PSX hours differ on Fridays.")
                try:
                    sq = alerts.utc_from_local(sq_time, tz)
                except Exception:
                    st.caption("Use HH:MM, for example 15:15.")
            ok_levels = w_sl < w_entry < w_tp
            if not ok_levels:
                st.caption("The stop must be below your buy price and the target above it.")
            if st.button("📞 Start watching this trade", type="primary", disabled=not ok_levels, key="w_start"):
                mgr.add(alerts.Watch(symbol=pair if is_crypto else symbol, market=mkt.key, entry=w_entry,
                                     target=w_tp, stop=w_sl, qty=w_qty, kind="day" if one_day else "swing",
                                     square_off_utc=sq))
                st.success("Watching." + ("" if active else " Set up phone alerts above, or keep this tab open "
                                                          "for on-screen alerts."))
        watch_panel()
        if any(w.status != "watching" for w in mgr.list()):
            if st.button("Clear finished trades", key="w_clear"):
                mgr.clear_finished()
                st.rerun()
        st.caption("Phone alerts need the app to keep running (on Colab: keep the Colab tab open). Prices can "
                   "jump past a level between checks; the watcher uses the high and low since you started "
                   "watching, so a touch is still caught, but your actual fill may differ."
                   + ("" if is_crypto else " Shariah note: some scholars object to selling shares before they "
                      "are settled in your account, which affects same-day trading. Ask a scholar you trust."))


if is_open(top_trade, tab_scalp):
    with tab_scalp:
        st.markdown("### Scalping: very short trades with entry, TP and SL")
        timing_strip(mkt.key, "scalp")
        if is_crypto:
            st.caption("Looks for three long setups on intraday candles (trend pullback, VWAP reclaim, range breakout), then "
                       "replays the same setup on that coin's own last ~1,000 candles with fees paid on both sides. A signal "
                       "is shown only if a target really paid after fees. Spot only: no leverage, no shorting.")
            bs_, _ = briefing.load()
            q1, q2, q3, q4, q5 = st.columns(5)
            itv = q1.selectbox("Candles", list(scalp.INTERVALS), index=list(scalp.INTERVALS).index(
                bs_.scalp_interval if bs_.scalp_interval in scalp.INTERVALS else scalp.DEFAULT_INTERVAL), key="sc_itv",
                help="15m is the best balance. On 5m candles the moves are so small that fees eat most of the profit.")
            amt = q2.number_input("Amount per scalp (USD)", 10.0, 1e7, float(bs_.scalp_amount), 50.0, key="sc_amt")
            rk = q3.number_input("Max loss per scalp (% of amount)", 0.1, 5.0, float(bs_.scalp_risk_pct), 0.1, key="sc_risk",
                                 help="The size is cut so that a stop-out loses no more than this.")
            fee = q4.number_input("Fee per side (%)", 0.0, 1.0, scalp.COST * 100, 0.01, key="sc_fee", format="%.3f",
                                  help="Binance spot is 0.10% (0.075% paid in BNB). Check your exchange.")
            ncoin = q5.slider("Coins to check", 5, max(5, min(60, len(universe))), max(5, min(20, len(universe))), 5,
                              key="sc_n", help="The first coins of the list chosen in the sidebar.")
            g1, g2, g3 = st.columns([1, 1, 2])
            go_ = g1.button("Find scalp signals now", type="primary", key="sc_go")
            go_send = g2.button("Find and send to my phone", key="sc_send", disabled=not mgr.channels.active())
            g3.caption(f"A signal is good for {scalp.FRESH_BARS} candles ({scalp.FRESH_BARS * scalp.INTERVALS[itv]} minutes). "
                       "To get them on your phone automatically, see 'Scalp alerts' in DEPLOY.md.")
            if go_ or go_send:
                bar = st.progress(0.0, text="Starting…")
                prog = lambda i, n_, sym_: bar.progress(i / n_, text=f"Checked {sym_} ({i}/{n_})")
                ss_ = briefing.Settings(**{**briefing.asdict(bs_), "scalp_interval": itv, "scalp_amount": amt,
                                           "scalp_risk_pct": rk})
                df_, text_, sent_ = briefing.run_scalp(ss_, mgr.channels if go_send else alerts.Channels(),
                                                       data.crypto_intraday, list(universe)[:ncoin], prog, cost=fee / 100)
                bar.empty()
                st.session_state["scalp_scan"] = dict(itv=itv, df=df_, text=text_, when=datetime.now().strftime("%H:%M:%S"))
                if go_send:
                    st.success("; ".join(sent_))
            sc_ = st.session_state.get("scalp_scan")
            if sc_ and sc_["itv"] == itv and len(sc_["df"]):
                df_ = sc_["df"]
                live_ = df_[df_.status == "signal"]
                st.markdown(f"**{len(live_)} live scalp signal{'s' if len(live_) != 1 else ''}** of {len(df_)} coins checked "
                            f"at {sc_['when']} ({itv} candles)")
                for row_ in [list(live_.head(6).itertuples())[i:i + 3] for i in range(0, min(6, len(live_)), 3)]:
                    for col_, r in zip(st.columns(3), row_):
                        with col_, st.container(border=True):
                            lv_ = lambda a, b, c_=None: (f'<div class="lvl"><span>{a}</span><span'
                                                         + (f' style="color:{c_}"' if c_ else "") + f'>{b}</span></div>')
                            st.markdown(
                                f'<div class="meta">{html.escape(r.setup)} · {itv}</div>'
                                f'<div class="status" style="color:{BUY}">BUY {html.escape(r.symbol)}</div>'
                                + lv_("Entry (limit buy near)", f"{r.entry:,.6g}")
                                + lv_("Not above", f"{r.buy_max:,.6g}")
                                + lv_("Take profit (TP)", f"{r.tp:,.6g} ({r.tp_pct:+.2f}%)", BUY)
                                + lv_("Stop loss (SL)", f"{r.sl:,.6g} ({r.sl_pct:+.2f}%)", SELL)
                                + lv_("Reward : risk", f"{r.rr:.1f}")
                                + lv_("Tested: target first", f"{r.p:.0f}% of {int(r.n)}")
                                + lv_("Average after fees", f"{r.avg:+.2f}% a trade")
                                + lv_("Size", f"{r.qty:,.6g} (${r.invest:,.0f})")
                                + lv_("At TP / at SL", f"+${r.profit:,.2f} / -${abs(r.loss):,.2f}")
                                + lv_("Valid until", f"{r.valid_until} PKT")
                                + lv_("Out by, if neither", f"{r.exit_by} PKT")
                                + f'<div class="small" style="margin-top:.5rem">{html.escape(r.why)}</div>',
                                unsafe_allow_html=True)
                if live_.empty:
                    st.info("No scalp signal right now. Most candles have no setup, and most setups don't pay after fees. "
                            "Waiting costs nothing; check again after the next candle closes.")
                with st.expander("Every coin checked, and why it has no signal"):
                    st.dataframe(df_[["symbol", "status", "setup", "why"]], hide_index=True, width="stretch", key="sc_all",
                                 column_config={"symbol": "Coin", "status": "Status", "setup": "Setup", "why": "Why"})
                with st.expander("The message as it's sent"):
                    st.code(sc_["text"], language=None)
            st.markdown(f"#### Does scalping {pair} pay?")
            if st.button(f"Test the scalp setups on {pair}", key="sc_one"):
                try:
                    ib_ = data.crypto_intraday(symbol, itv)
                    pd_ = scalp.prepare(ib_)
                    tb_ = scalp.all_setups(pd_, itv, fee / 100 + scalp.SLIPPAGE)
                    st.dataframe(tb_, hide_index=True, width="stretch", key="sc_setups", column_config={
                        "setup": "Setup", "seen": "Times seen", "n": "Trades replayed",
                        "tp_atr": st.column_config.NumberColumn("Best target (× ATR)", format="%.2f"),
                        "p": st.column_config.NumberColumn("Target first", format="%.0f%%"),
                        "p_stop": st.column_config.NumberColumn("Stopped", format="%.0f%%"),
                        "avg": st.column_config.NumberColumn("Average after fees", format="%+.2f%%"),
                        "pays": st.column_config.CheckboxColumn("Pays after fees")})
                    hrs_ = scalp.active_hours(pd_)
                    st.caption(f"From {len(pd_):,} {itv} candles ({pd_.date.iloc[0]:%d %b} to {pd_.date.iloc[-1]:%d %b}). "
                               + ("Busiest hours for this coin (Pakistan time): "
                                  + ", ".join(f"{h_:02d}:00 ({v_:.2f}% a candle)" for h_, v_ in hrs_) + ". " if hrs_ else "")
                               + "A setup 'pays' when its most reliable target hit first at least "
                                 f"{scalp.MIN_HIT:g}% of the time with an average of +{scalp.MIN_AVG:g}% or more after fees, "
                                 f"on {scalp.MIN_N}+ past cases.")
                except Exception as e:
                    st.error(f"Couldn't load {itv} candles for {pair}: {type(e).__name__}: {str(e)[:120]}")
        else:
            st.caption("PSX has no free multi-day intraday history, so a PSX scalp can't be replayed candle by candle. "
                       "Mizan's PSX scalps are the small-profit same-day trades from the latest scan (small target, tight "
                       "stop, tested on each stock's own daily history with real costs). This screen adds a LIVE check from "
                       "today's ticks: is the price above today's VWAP, holding the opening range, and still under your "
                       "buy limit?")
            bs_, _ = briefing.load()
            saved_ = briefing.load_boards().get(f"psx:{uni_name}") or next(
                (v_ for k_, v_ in briefing.load_boards().items() if k_.startswith("psx:")), None)
            cards_ = pd.DataFrame()
            if saved_ and saved_.get("rows"):
                try:
                    cards_ = briefing.signal_cards(pd.DataFrame(saved_["rows"]), bs_, "psx", saved_.get("market_up"),
                                                   saved_.get("model"))
                    cards_ = cards_[cards_.kind == signals.KINDS[3]]
                except Exception:
                    cards_ = pd.DataFrame()
            if cards_.empty:
                st.info("No small-profit plan passed every check in the latest scan"
                        + (f" ({saved_['when']} PKT)." if saved_ else ": run the briefing on the Today screen first.")
                        + " No scalp today is a fine result.")
            else:
                st.markdown(f"**{len(cards_)} scalp plan{'s' if len(cards_) != 1 else ''}** from the {saved_['when']} PKT scan")
                if st.button("Check them live now (today's ticks)", type="primary", key="sc_psx_live"):
                    out_ = []
                    for r in cards_.head(15).itertuples():
                        try:
                            st_ = scalp.session_state(scalp.bars_from_ticks(data.psx_intraday(r.symbol), 5))
                        except Exception:
                            st_ = {}
                        what_, tone_, why_ = scalp.confirm(r.entry_lo, r.entry_hi, r.tp1, r.sl, st_)
                        out_.append(dict(symbol=r.symbol, now=st_.get("last", np.nan), vwap=st_.get("vwap", np.nan),
                                         do=what_, tone=tone_, why=" ".join(why_)))
                    st.session_state["scalp_psx_live"] = (datetime.now().strftime("%H:%M:%S"), pd.DataFrame(out_))
                lv_ = st.session_state.get("scalp_psx_live")
                show_ = cards_[["symbol", "strength", "ta_label", "entry_lo", "entry_hi", "tp1", "sl", "tp1_pct", "sl_pct",
                                "p", "qty", "profit", "loss"]]
                if lv_ is not None and len(lv_[1]):
                    show_ = show_.merge(lv_[1], on="symbol", how="left")
                    order_ = {"buy": 0, "wait": 1, "skip": 2, "tp": 3, "stop": 4}
                    show_ = show_.assign(_o=show_.tone.map(order_).fillna(5)).sort_values("_o").drop(columns=["_o", "tone"])
                    st.caption(f"Live check at {lv_[0]}. ENTER rows first.")
                num = lambda t: st.column_config.NumberColumn(t, format="%.2f")
                st.dataframe(show_, hide_index=True, width="stretch", key="sc_psx_tbl", column_config={
                    "symbol": "Symbol", "strength": st.column_config.ProgressColumn("Strength", min_value=0, max_value=100,
                                                                                    format="%.0f"),
                    "ta_label": "Technical rating", "entry_lo": num("Plan buy"), "entry_hi": num("Buy up to"),
                    "tp1": num("TP"), "sl": num("SL"), "tp1_pct": st.column_config.NumberColumn("TP %", format="%+.1f%%"),
                    "sl_pct": st.column_config.NumberColumn("SL %", format="%+.1f%%"),
                    "p": st.column_config.NumberColumn("Tested: target first", format="%.0f%%"),
                    "qty": st.column_config.NumberColumn("Shares", format="%d"),
                    "profit": st.column_config.NumberColumn("At TP (PKR)", format="%.0f"),
                    "loss": st.column_config.NumberColumn("At SL (PKR)", format="%.0f"),
                    "now": num("Price now"), "vwap": num("Today's VWAP"), "do": "What to do now", "why": "Why"})
                st.caption("Sell every scalp by 15:20 if neither TP nor SL is hit. The order guide for each stock is under "
                           "Today → Order board → Small-profit day trades.")



@st.fragment(run_every=board.LIVE_EVERY)
def live_psx_chart(sym: str, timeframe: str) -> None:
    """Live PSX intraday candlestick chart, refreshed from the tick feed every 15 seconds."""
    st.markdown(f"### Live intraday chart · {sym}")
    st.caption("Built from PSX intraday ticks. The page refreshes every 15 seconds; the chart only advances when the exchange feed supplies new ticks.")
    try:
        ticks = data.psx_intraday(sym)
        if ticks is None or ticks.empty:
            st.info("PSX intraday ticks are not available for this symbol right now. The historical daily chart remains available above.")
            return
        bars = psx_plotly_charts.ticks_to_ohlcv(ticks, timeframe)
        if bars.empty:
            st.info("The feed returned ticks but no OHLC bars could be built yet.")
            return
        psx_plotly_charts.render_psx_chart(candles=bars, symbol=sym, timeframe=timeframe, refresh_seconds=board.LIVE_EVERY, key=f"psx_live_plot_{sym}_{timeframe}")
        tick_time = pd.to_datetime(ticks["time"].max(), unit="s", utc=True).tz_convert("Asia/Karachi")
        st.caption(f"Latest source tick: {tick_time:%d %b %Y, %H:%M:%S} PKT · {len(ticks):,} ticks received · OHLC bars: {len(bars):,}")
    except Exception as exc:
        st.warning(f"Live chart unavailable: {type(exc).__name__}: {str(exc)[:180]}")


if is_open(top_an, tab_cdl):
    with tab_cdl:
        cl, cr = st.columns([1.15, 1])
        with cl, st.container(border=True):
            head = " + ".join(p["name"] for p in cv.patterns) or "No named pattern"
            st.markdown(
                f'<div class="meta">What the latest candle says ({cv.date})</div>'
                f'<div class="status" style="color:{CDL_TONE[int(last.cdl_bias)]}">{head}</div>'
                f"<p>{cv.plain}</p>"
                f'<div class="lvl"><span>Candle colour</span><span>{cv.colour.capitalize()} ({snap["change_pct"] or 0:+.2f}%)</span></div>'
                f'<div class="lvl"><span>Body (open to close)</span><span>{cv.body_pct:.0f}% of the candle</span></div>'
                f'<div class="lvl"><span>Upper wick (rejected highs)</span><span>{cv.upper_pct:.0f}%</span></div>'
                f'<div class="lvl"><span>Lower wick (rejected lows)</span><span>{cv.lower_pct:.0f}%</span></div>'
                f'<div class="lvl"><span>Closed at</span><span>{cv.close_pos:.0f}% of its range (100% = at the high)</span></div>',
                unsafe_allow_html=True)
            for p in cv.patterns:
                word = candles.BIAS_WORD[p["bias"]]
                st.markdown(f'<p style="margin-top:.9rem"><b style="color:{CDL_TONE[p["bias"]]}">{p["name"]} '
                            f'({word})</b><br>{p["meaning"]}</p>', unsafe_allow_html=True)
                if p["next_up_pct"] is not None:
                    few = " That is too few times to trust." if p["seen"] < 10 else ""
                    st.caption(f"On {pair}, seen {p['seen']} times in this history: the next candle closed "
                               f"higher {p['next_up_pct']:.0f}% of the time (average {p['next_avg']:+.2f}%)"
                               + (f", and after 5 candles the average move was {p['five_avg']:+.2f}%." if p["five_avg"] is not None else ".")
                               + few)
        with cr, st.container(border=True):
            st.markdown('<div class="meta">Where the trend is going</div>', unsafe_allow_html=True)
            ups = sum(s == "up" for _, s, _ in ladder)
            downs = sum(s == "down" for _, s, _ in ladder)
            verdict, vtone = (("Mostly up", BUY) if ups >= downs + 2 else
                              ("Mostly down", SELL) if downs >= ups + 2 else ("Mixed", WAIT))
            st.markdown(f'<div class="status" style="color:{vtone}">{verdict}</div>'
                        + "".join(f'<div class="lvl"><span><b style="color:{ARROW[s][1]}">{ARROW[s][0]}</b>'
                                  f'&nbsp; {name}</span><span class="small">{why}</span></div>'
                                  for name, s, why in ladder), unsafe_allow_html=True)
            st.caption("Candles matter most when they agree with these. A bullish candle in a "
                       "falling market is usually just a bounce.")

        with st.container(border=True):
            st.markdown("**If you enter, what to watch on the next candle**")
            for p in cv.patterns:
                st.markdown(f"- **{p['name']}:** {p['watch']}")
            for line in cv.next_candle + cv.context:
                st.markdown(f"- {line}")

        k1, k2 = st.columns([3, 1])
        with k1:
            z_cdl = zoom_control("cdl", "3M")
        show_neutral = k2.checkbox("Show doji and inside bars", value=False)
        st.toggle("Draw chart patterns and support / resistance", value=True, key="pat_cdl")
        fig_c = candle_chart(d, 500, show_neutral)
        apply_zoom(fig_c, d.tail(500), z_cdl, future_dates(d.date.iloc[-1], 8)[-1]
                   if st.session_state.get("pat_cdl", True) else None)
        st.plotly_chart(fig_c, width="stretch", config=CHART_CFG)
        st.caption("Hover a marker to see the pattern's name. ▲ bullish, ▼ bearish.")

        if not is_crypto:
            st.divider()
            st.markdown("### Live PSX candles")
            live_tf = st.selectbox("Live chart timeframe", ["1-minute", "5-minute", "15-minute", "30-minute", "1-hour"], index=1, key=f"psx_live_tf_{symbol}", help="Bars are aggregated from today's PSX intraday ticks. Longer timeframes may have fewer bars.")
            live_psx_chart(symbol, live_tf)
        else:
            st.caption("Live PSX tick charts are shown for PSX stocks.")

        st.markdown(f"### What happened after each pattern on {pair}")
        st.caption("Measured from the pattern candle's close, over the history you loaded. The first row is "
                   "any ordinary candle: a pattern is only useful if it clearly beats that row, and only "
                   "if it has been seen often enough (10+ times) to mean something.")
        st.dataframe(
            candles.pattern_stats(d), hide_index=True, width="stretch",
            column_config={
                "pattern": "Pattern", "bias": "Type",
                "seen": st.column_config.NumberColumn("Times seen"),
                "next_up_pct": st.column_config.NumberColumn("Next candle closed up", format="%.0f%%"),
                "next_avg": st.column_config.NumberColumn("Avg next candle", format="%+.2f%%"),
                "five_up_pct": st.column_config.NumberColumn("Up after 5 candles", format="%.0f%%"),
                "five_avg": st.column_config.NumberColumn("Avg after 5 candles", format="%+.2f%%"),
            })

        st.markdown("### Recent patterns and what the next candle did")
        rp = candles.recent_patterns(d)
        if rp.empty:
            st.info("No named patterns in this history yet.")
        else:
            st.dataframe(
                rp, hide_index=True, width="stretch",
                column_config={
                    "date": "Date", "pattern": "Pattern", "bias": "Type", "result": "What happened",
                    "close": st.column_config.NumberColumn("Close"),
                    "next_candle": st.column_config.NumberColumn("Next candle", format="%+.2f%%"),
                    "after_5": st.column_config.NumberColumn("After 5 candles", format="%+.2f%%"),
                })

if is_open(top_scan, tab_scan):
    with tab_scan:
        st.markdown(f"### Scan {uni_name}")
        st.caption("Runs the same rules on every symbol, ranks them, and backtests the rules on each one "
                   "so you can see whether they have actually worked across the whole list.")
        if not is_crypto and uni_name in ("KMIALLSHR", data.ALL_PSX):
            st.warning(f"{'KMI All Share has 200+' if uni_name == 'KMIALLSHR' else 'All of PSX is 500+'} stocks. "
                       "PSX limits download speed, so the first scan takes several minutes.")
        if is_crypto and crypto_key == "BINANCE_ALL":
            st.warning(f"{len(universe)} coins: the first scan takes a few minutes.")
        if st.button(f"Scan {len(universe)} symbols", type="primary", disabled=not universe):
            run_scan(scan_id)

        if "scan" in st.session_state and st.session_state["scan"][0] == scan_id:
            _, res, failed = st.session_state["scan"]
            if res.empty:
                st.warning("Nothing could be analysed. Check your connection and try again.")
            else:
                rets = [x for lst in res.bt_rets for x in lst]
                wins = [x for x in rets if x > 0]
                losses = [x for x in rets if x <= 0]
                breadth = res.above_200.dropna()
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Strong buys now", int((res.signal == "Strong buy").sum()))
                m2.metric("Above 200-bar average", f"{breadth.mean() * 100:.0f}%" if len(breadth) else "n/a",
                          help="Market breadth. Under 40% means most of the list is in a downtrend.")
                m3.metric(f"Backtest trades ({years} yrs)", len(rets))
                m4.metric("Win rate", f"{len(wins) / len(rets) * 100:.0f}%" if rets else "n/a")
                m5.metric("Average trade", f"{sum(rets) / len(rets):+.1f}%" if rets else "n/a",
                          help="After costs, across every symbol in this scan. If this is negative, "
                               "the rules have not been working in this market lately.")
                if rets and losses and sum(losses) < 0:
                    st.caption(f"Profit factor {sum(wins) / abs(sum(losses)):.2f} "
                               "(total gains ÷ total losses; above 1.3 is decent, below 1 is losing).")

                def watch_table(title: str, rows: pd.DataFrame, col: str, fmt) -> str:
                    body = "".join(
                        f"<tr><td><b>{r.symbol}</b></td><td>{px(r.close)}</td>"
                        f'<td style="color:{tick_class(r.change_pct)[1]}">{(r.change_pct or 0):+.2f}%</td>'
                        f"<td>{fmt(getattr(r, col))}</td></tr>" for r in rows.itertuples())
                    return f'<div class="watch"><h4>{title}</h4><table>{body}</table></div>'

                rw = res.copy()
                for c in ("change_pct", "traded_value", "score", "close"):
                    rw[c] = pd.to_numeric(rw[c], errors="coerce")
                up_n = int((rw.change_pct > 0).sum())
                dn_n = int((rw.change_pct < 0).sum())
                st.markdown(
                    f'<div class="small" style="margin:.6rem 0">Last session: <b style="color:{BUY}">{up_n} advanced</b>, '
                    f'<b style="color:{SELL}">{dn_n} declined</b>, {len(res) - up_n - dn_n} unchanged.</div>',
                    unsafe_allow_html=True)
                w1, w2, w3 = st.columns(3)
                w1.markdown(watch_table("Top gainers", rw.nlargest(6, "change_pct"), "score",
                                        lambda v: f"Score {v:+.1f}"), unsafe_allow_html=True)
                w2.markdown(watch_table("Top losers", rw.nsmallest(6, "change_pct"), "score",
                                        lambda v: f"Score {v:+.1f}"), unsafe_allow_html=True)
                w3.markdown(watch_table("Most active (value)", rw.nlargest(6, "traded_value"), "traded_value",
                                        fmt_big), unsafe_allow_html=True)
                st.write("")

                if "pattern" in rw.columns:
                    pwatch = rw[(rw.pattern != "") & (rw.pat_status == "forming")].copy()
                    st.markdown("#### Pattern watch: forming patterns, closest to breaking first")
                    if pwatch.empty:
                        st.caption("No forming chart patterns in this list right now.")
                    else:
                        pwatch["usually"] = pwatch.pat_bias.map({1: "▲ up", -1: "▼ down", 0: "◆ either"})
                        pwatch["lean"] = pwatch.pat_lean.map({1: "▲ up", -1: "▼ down", 0: "undecided"})
                        pwatch["near"] = pwatch.pat_near.map({"up": "At upper line", "down": "At lower line", "": ""})
                        pwatch["stage"] = np.where(pwatch.pat_early, "Early", "Forming")
                        pwatch = pwatch.sort_values("pat_gap_atr")
                        st.dataframe(pwatch[["symbol", "pattern", "stage", "usually", "lean", "pat_up", "pat_dn", "near",
                                             "score"]], hide_index=True, width="stretch", column_config={
                            "symbol": "Symbol", "pattern": "Pattern", "stage": "Stage", "usually": "Usually breaks",
                            "lean": "Leaning", "pat_up": st.column_config.NumberColumn("To break up", format="%+.1f%%"),
                            "pat_dn": st.column_config.NumberColumn("To break down", format="%+.1f%%"),
                            "near": "Right now", "score": st.column_config.NumberColumn("Score", format="%+.1f")})
                        st.caption("These have not broken yet, so you can plan before the move. Open a symbol and "
                                   "use the Chart patterns tab to set a breakout alert.")
                    hists = [h for h in rw.get("pat_hist", []) if isinstance(h, pd.DataFrame) and len(h)]
                    if hists:
                        allh = pd.concat(hists, ignore_index=True)
                        st.markdown(f"#### Are the patterns accurate? Results across all {len(rw)} symbols")
                        st.dataframe(patterns.history_table(allh), hide_index=True, width="stretch", column_config={
                            "pattern": "Pattern", "seen": "Breakouts",
                            "expected_dir_pct": st.column_config.NumberColumn("Broke the textbook way", format="%.0f%%"),
                            "target_first_pct": st.column_config.NumberColumn("Target before 'wrong' level", format="%.0f%%"),
                            "avg_move": st.column_config.NumberColumn("Average move after costs", format="%+.2f%%")})
                        st.caption("Every pattern breakout in this list's history, found the way it would have been "
                                   "seen at the time. This is the honest answer to 'how accurate are they': trust "
                                   "the patterns with many breakouts, a high 'textbook way' rate and a positive "
                                   "average move; treat the rest as background information.")
                    broke = rw[(rw.pattern != "") & rw.pat_status.isin(["up", "down"])]
                    if len(broke):
                        st.caption("Just broke out: " + ", ".join(
                            f"{r.symbol} ({r.pattern.lower()}, {'up' if r.pat_status == 'up' else 'down'})"
                            for r in broke.itertuples()) + ".")
                    st.write("")

                view = st.radio("Show", ["All", "Strong buys", "Buy signals", "Day-trade setups", "Breakouts",
                                         "Exit / avoid"], horizontal=True)
                r = res.sort_values(["score", "rel_strength"], ascending=False)
                if view == "Strong buys":
                    r = r[r.signal == "Strong buy"]
                elif view == "Buy signals":
                    r = r[r.tone == "buy"]
                elif view == "Day-trade setups":
                    r = r[(r.day_tone == "buy") & r.day_avg.notna()].sort_values("day_avg", ascending=False)
                elif view == "Breakouts":
                    r = r[r.breakout.isin(["Breakout confirmed", "Testing resistance", "Breakout without volume"])]
                elif view == "Exit / avoid":
                    r = r[r.tone == "sell"].sort_values("score")
                if r.empty:
                    st.info("Nothing matches this filter right now. No trade is also a position.")
                else:
                    st.dataframe(
                        r[["symbol"] + (["shariah"] if "shariah" in r else []) +
                          ["signal", "grade", "score", "fresh_trigger", "day_setup", "day_odds",
                           "day_tp_pct", "day_avg", "breakout", "close", "change_pct",
                           "rsi", "adx", "weekly_trend", "rel_strength", "rel_volume",
                           "candle", "dist_to_resistance_pct", "bt_trades", "bt_avg", "data_mode"]],
                        hide_index=True, width="stretch",
                        column_config={
                            "symbol": "Symbol", "signal": "Signal", "breakout": "Breakout", "shariah": "Shariah?",
                            "grade": st.column_config.TextColumn("Grade", help="Swing setup quality: A best."),
                            "day_setup": st.column_config.TextColumn("Day setup"),
                            "day_odds": st.column_config.NumberColumn("Day TP odds", format="%.0f%%",
                                help="How often the suggested one-day target was hit before the stop in the past."),
                            "day_tp_pct": st.column_config.NumberColumn("Day TP", format="+%.2f%%"),
                            "day_avg": st.column_config.NumberColumn("Day avg", format="%+.2f%%",
                                help="Average one-day result after costs at that target. Negative = no edge."),
                            "score": st.column_config.ProgressColumn("Score", min_value=-10, max_value=10, format="%+.1f"),
                            "fresh_trigger": st.column_config.CheckboxColumn("Trigger"),
                            "close": st.column_config.NumberColumn("Close"),
                            "change_pct": st.column_config.NumberColumn("Change", format="%+.2f%%"),
                            "rsi": st.column_config.NumberColumn("RSI", format="%.0f"),
                            "adx": st.column_config.NumberColumn("ADX", format="%.0f", help="Trend strength. Above 20 = trending."),
                            "weekly_trend": "Weekly",
                            "candle": st.column_config.TextColumn("Latest candle", help="Named candlestick pattern on the latest bar, if any."),
                            "rel_strength": st.column_config.NumberColumn("Vs market", format="%+.0f", help="Return over 63 bars minus the market's."),
                            "rel_volume": st.column_config.NumberColumn("Volume ×", format="%.2f"),
                            "dist_to_resistance_pct": st.column_config.NumberColumn("To resistance", format="%.1f%%"),
                            "bt_trades": st.column_config.NumberColumn("Past trades", help="Backtest trades on this symbol."),
                            "bt_avg": st.column_config.NumberColumn("Avg past trade", format="%+.1f%%"),
                            "data_mode": st.column_config.TextColumn("History", help="full = 200+ bars; partial = 50–199; new = under 50 (lower confidence)"),
                        })
                st.caption(f"{len(res)} analysed. Type a symbol in the sidebar to open its full view."
                           + (f" Skipped (too little history or download error): {', '.join(failed)}." if failed else ""))


if is_open(top_scan, tab_calls):
    with tab_calls:
        st.markdown("### Call tracker: are the group's signals really that good?")
        st.caption("Paste the calls you receive (WhatsApp, Telegram, anywhere). Mizan works out what each call needs to "
                   "pay, keeps every one of them, including the ones nobody mentions again, and checks them against the "
                   "real prices. Judge a source on at least 20 finished calls, never on screenshots of winners.")
        cl1, cl2 = st.columns([1.4, 1])
        with cl1:
            txt_ = st.text_area("Paste the message here", height=230, key="ct_text",
                                placeholder="MLCF\nBuy, 104- 106\nSL, 100\nT, 108- 110- 113\n\nMARI\nBuy, 714- 725\nSL, 705\nT, 735, 747")
        with cl2:
            known_ = sorted({c_["source"] for c_ in calls.load()})
            src_ = st.text_input("Who sent it (a name for this source)", value=known_[0] if known_ else "", key="ct_src",
                                 placeholder="e.g. WhatsApp group A")
            day_ = st.date_input("The day the call was sent", value=datetime.now(briefing.PKT).date(), key="ct_day",
                                 help="Use the real day, and paste the call BEFORE you know how it ended. Calls added "
                                      "afterwards, once they have worked, make any source look good.")
            st.caption("One symbol per block. 'Buy' = the buy range, 'SL' = the stop, 'T' / 'TP' / 'Target' = the targets.")
        found_ = calls.parse(txt_) if txt_ else []
        if txt_ and not found_:
            st.warning("No complete call found. Each one needs a symbol on its own line, a Buy line, an SL line and a "
                       "T line, with the stop under the buy range and a target above it.")
        if found_:
            ft_ = calls.table(found_)
            st.markdown(f"**{len(found_)} call{'s' if len(found_) != 1 else ''} read.** Check the numbers, then save.")
            pc1 = lambda t, h=None: st.column_config.NumberColumn(t, format="%.1f%%", help=h)
            st.dataframe(ft_, hide_index=True, width="stretch", key="ct_found", column_config={
                "symbol": "Symbol", "buy_lo": st.column_config.NumberColumn("Buy from", format="%.4g"),
                "buy_hi": st.column_config.NumberColumn("Buy up to", format="%.4g"),
                "sl": st.column_config.NumberColumn("SL", format="%.4g"), "targets": "Targets",
                "risk_pct": pc1("Loss to SL", "From the top of the buy range."),
                "t1_pct": pc1("Gain to target 1", "From the top of the buy range."),
                "rr": st.column_config.NumberColumn("Reward:risk", format="%.2f"),
                "breakeven": st.column_config.NumberColumn("Needs to break even", format="%.0f%% wins",
                                                           help="After costs, selling everything at target 1."),
                "range_pct": pc1("Buy range width"), "last_pct": pc1("Gain to last target"),
                "n_targets": "Targets listed"})
            hard_ = ft_[ft_.breakeven >= 66]
            if len(hard_):
                st.warning(f"{len(hard_)} of {len(ft_)} need the first target to come before the stop at least two times "
                           f"in three just to break even ({', '.join(hard_.symbol)}). A close target and a far stop win "
                           "often and still lose money.")
            if st.button("Save these calls", type="primary", key="ct_save", disabled=not src_.strip()):
                n_new = calls.add(found_, src_, str(day_), mkt.key)
                st.success(f"Saved {n_new} new call{'s' if n_new != 1 else ''}"
                           + (f" ({len(found_) - n_new} were already saved for that day)." if n_new < len(found_) else "."))
            if not src_.strip():
                st.caption("Give the source a name to save.")
        saved_ = calls.load()
        if saved_:
            st.markdown("#### The scoreboard")
            s1, s2, s3 = st.columns([1.2, 1.2, 1.6])
            srcs_ = sorted({c_["source"] for c_ in saved_})
            who_ = s1.selectbox("Source", ["All sources"] + srcs_, key="ct_who")
            if s2.button("Check the calls against real prices", type="primary", key="ct_check"):
                bar = st.progress(0.0, text="Checking…")
                fetch_c = lambda mk_, sym_: fetch(engine.CRYPTO if mk_ == "crypto" else engine.PSX, sym_, 1)
                saved_ = calls.check(fetch_c, lambda i, n_, sym_: bar.progress(i / n_, text=f"{sym_} ({i}/{n_})"))
                bar.empty()
            s3.caption("Filled only if the price traded at or under the top of the buy range within "
                       f"{calls.FILL_DAYS} sessions. Then target 1 or the stop, whichever comes first, within "
                       f"{calls.MAX_DAYS} sessions. Both on one day counts as a stop.")
            mine_ = [c_ for c_ in saved_ if who_ == "All sources" or c_["source"] == who_]
            sm_ = calls.summary(mine_)
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Calls saved", sm_["calls"], help=f"{sm_['filled']} filled, {sm_['not_filled']} never filled, "
                                                        f"{sm_['open']} still open, {sm_['waiting']} waiting for prices.")
            k2.metric("Target 1 first", f"{sm_['hit_rate']:.0f}%" if sm_["closed"] else "n/a",
                      help=f"{sm_['wins']} target, {sm_['stops']} stop, of {sm_['closed']} finished calls.")
            k3.metric("Needed to break even", f"{sm_['needed']:.0f}%" if sm_["calls"] else "n/a",
                      help="The average win rate these calls need, from their own targets and stops, after costs.")
            k4.metric("Average per call", f"{sm_['avg']:+.2f}%" if sm_["closed"] else "n/a", help="After costs.")
            k5.metric("Reward:risk (average)", f"{sm_['avg_rr']:.2f}" if sm_["calls"] else "n/a")
            vt_, vtone_ = calls.verdict(sm_)
            {"buy": st.success, "sell": st.error, "wait": st.info}[vtone_](vt_)
            tb_ = pd.DataFrame(mine_)
            tb_["targets"] = [", ".join(f"{x:g}" for x in t_) for t_ in tb_.targets]
            tb_["needs"] = [calls.measure(c_)["breakeven"] for c_ in mine_]
            st.dataframe(tb_.sort_values("date", ascending=False)[
                ["date", "source", "symbol", "buy_lo", "buy_hi", "sl", "targets", "needs", "result", "fill", "ret", "days",
                 "best"]], hide_index=True, width="stretch", key="ct_table", column_config={
                    "date": "Sent", "source": "Source", "symbol": "Symbol",
                    "buy_lo": st.column_config.NumberColumn("Buy from", format="%.4g"),
                    "buy_hi": st.column_config.NumberColumn("Buy up to", format="%.4g"),
                    "sl": st.column_config.NumberColumn("SL", format="%.4g"), "targets": "Targets",
                    "needs": st.column_config.NumberColumn("Needs", format="%.0f%% wins"), "result": "What happened",
                    "fill": st.column_config.NumberColumn("Filled at", format="%.4g"),
                    "ret": st.column_config.NumberColumn("Result", format="%+.2f%%", help="After costs, sold at target 1."),
                    "days": "Sessions", "best": st.column_config.NumberColumn("Targets reached", help="Before the stop.")})
            with st.expander("Delete saved calls"):
                del_ = st.selectbox("Delete every call from", srcs_, key="ct_del_who")
                if st.button("Delete", key="ct_del"):
                    st.success(f"Deleted {calls.remove(del_)} calls from {del_}. They disappear on the next refresh.")
        else:
            st.info("No calls saved yet. Paste today's message above, save it, and come back after a few sessions.")

if is_open(tab_ai):
    with tab_ai:
        st.markdown(f"### Ask about {pair}")
        chat_key = f"chat_{mkt.key}_{symbol}"
        history = st.session_state.setdefault(chat_key, [])
        if not api_key:
            st.info(f"Add your {provider} API key in the sidebar to chat with the AI analyst. "
                    "Here's the rule-based read in the meantime.")
            st.markdown(rule_summary())
        else:
            if not history and st.button("Get a full AI analysis", type="primary"):
                history.append({"role": "user", "content": f"Give me a full trading analysis of {pair}."})
            for m in history:
                with st.chat_message(m["role"], avatar="⚖️" if m["role"] == "assistant" else None):
                    st.markdown(m["content"])
            if history and history[-1]["role"] == "user":
                with st.chat_message("assistant", avatar="⚖️"):
                    with st.spinner("Analysing…"):
                        try:
                            answer = ask_ai(history)
                        except Exception as e:
                            answer = None
                            history.pop()
                            st.error(f"The AI request failed: {e}. Check your API key and model name.")
                    if answer:
                        st.markdown(answer)
                        history.append({"role": "assistant", "content": answer})
            q = st.chat_input(f"Ask anything, e.g. “Is {pair} a good breakout buy this week?”")
            if q:
                history.append({"role": "user", "content": q})
                st.rerun()
            if history and st.button("Clear chat"):
                st.session_state[chat_key] = []
                st.rerun()

if is_open(top_trade, tab_bt):
    with tab_bt:
        st.markdown(f"### How these signals did on {pair}")
        st.caption(f"Buys at the next bar's open after the score turns Strong buy; exits on the stop, the "
                   f"trailing stop, or at the next open after the score drops to Exit (≤ −2). Includes "
                   f"{mkt.cost_per_side * 100:.2f}% costs per side. Past results don't guarantee future returns.")
        b = st.columns(5)
        b[0].metric("Strategy total", f"{bt['total']:+.1f}%")
        b[1].metric("Buy and hold", f"{bt['buy_hold']:+.1f}%")
        b[2].metric("Worst drop (strategy)", f"{bt['max_dd']:.1f}%")
        b[3].metric("Worst drop (buy and hold)", f"{bt['buy_hold_dd']:.1f}%")
        b[4].metric("Time in the market", f"{bt['exposure']:.0f}%")
        b = st.columns(5)
        b[0].metric("Trades", bt["trades"])
        b[1].metric("Win rate", f"{bt['win_rate']:.0f}%")
        b[2].metric("Average win", f"{bt['avg_win']:+.1f}%")
        b[3].metric("Average loss", f"{bt['avg_loss']:+.1f}%")
        b[4].metric("Profit factor", f"{bt['profit_factor']:.2f}" if bt["profit_factor"] else "n/a")
        if snap["data_mode"] != "full":
            st.warning(f"Only {snap['trading_days']} bars of history, so these results say very little.")
        elif bt["trades"] < 8:
            st.info(f"Only {bt['trades']} trades: far too few to judge the rules on this symbol alone. "
                    "Run the Scanner to see how they did across the whole list.")
        if len(equity):
            st.plotly_chart(equity_chart(equity), width="stretch", config={"displaylogo": False})
        if trades.empty:
            st.info("No Strong buy signals in this period.")
        else:
            t = trades.copy()
            t["entry_date"] = pd.to_datetime(t.entry_date).dt.date
            t["exit_date"] = pd.to_datetime(t.exit_date).dt.date
            st.dataframe(
                t.sort_values("entry_date", ascending=False), hide_index=True, width="stretch",
                column_config={
                    "entry_date": "Bought", "exit_date": "Sold", "reason": "Exit reason",
                    "bars": "Bars held", "entry": st.column_config.NumberColumn("Buy price"),
                    "exit": st.column_config.NumberColumn("Sell price"),
                    "ret_pct": st.column_config.NumberColumn("Return", format="%+.2f%%"),
                })

if is_open(top_scan, tab_acc):
    with tab_acc:
        st.markdown("### How accurate are these signals?")
        st.caption("There is no single fixed win rate: it changes with the market, the symbol and the period. "
                   "This page measures it on real history, using only what was known at the time, buying at "
                   f"the next bar's open and paying {mkt.cost_per_side * 100:.2f}% costs per side.")

        have_scan = "scan" in st.session_state and st.session_state["scan"][0] == scan_id \
            and not st.session_state["scan"][1].empty
        st.markdown(f"#### Across the whole list ({uni_name}, {years} years)")
        if not have_scan:
            st.info("This is the number to trust, because one symbol never has enough trades. "
                    "It downloads every symbol, so the first run takes a while.")
            if st.button(f"Measure accuracy on all {len(universe)} symbols", type="primary", disabled=not universe):
                run_scan(scan_id)
                st.rerun()
        else:
            res = st.session_state["scan"][1]
            all_rets = [x for lst in res.bt_rets for x in lst]
            all_years = [y for lst in res.bt_years for y in lst]
            with st.container(border=True):
                trade_report(engine.trade_summary(all_rets))
            traded = res[res.bt_trades > 0]
            c = st.columns(3)
            c[0].metric("Symbols where the rules made money",
                        f"{(traded.bt_total > 0).mean() * 100:.0f}%" if len(traded) else "n/a",
                        help="Of the symbols that had at least one trade.")
            c[1].metric("Median strategy return", f"{res.bt_total.median():+.1f}%")
            c[2].metric("Median buy and hold", f"{res.bt_hold.median():+.1f}%",
                        help="Trend rules usually earn less than buy and hold in a strong bull market, "
                             "but with far smaller drops. Compare both.")
            if all_rets:
                by = pd.DataFrame({"year": all_years, "ret": all_rets}).groupby("year").ret.agg(
                    trades="count", win_rate=lambda x: (x > 0).mean() * 100, avg="mean").reset_index()
                st.markdown("**Year by year** (an edge should not depend on one lucky year)")
                st.dataframe(by, hide_index=True, width="stretch", column_config={
                    "year": st.column_config.NumberColumn("Year", format="%d"), "trades": "Trades",
                    "win_rate": st.column_config.NumberColumn("Win rate", format="%.0f%%"),
                    "avg": st.column_config.NumberColumn("Average trade", format="%+.2f%%")})
            st.markdown("**Was each signal right?** (every fresh signal on every symbol)")
            accuracy_view(engine.accuracy_table(pd.concat(res.events.tolist(), ignore_index=True),
                                                pd.concat(res.base.tolist(), ignore_index=True)))
            st.caption("Compare each row with the baseline. A Strong buy is only useful if it is right "
                       "clearly more often than 'any day', and an exit signal if price really did fall more "
                       "often afterwards.")

        st.markdown(f"#### On {pair} alone")
        with st.container(border=True):
            trade_report(engine.trade_summary(trades.ret_pct.tolist() if len(trades) else []))
        accuracy_view(engine.accuracy_table(engine.signal_events(d), engine.baseline_events(d)))

        with st.expander("How to read these numbers"):
            st.markdown("""
- **Win rate is not the goal.** Trend-following rules like these typically win well under half
  their trades and still make money, because they cut losers early and let winners run. A method
  that wins 40% with wins twice the size of losses beats one that wins 70% with tiny wins and
  large losses.
- **Average trade and profit factor decide it.** If the average trade after costs is negative,
  no win rate can save the method.
- **Few trades prove nothing.** Ten trades with eight winners can easily be luck. The "likely true
  range" shows how wide the uncertainty still is.
- **The past is not the future.** These rules were not tuned to this data, which helps, but a
  backtest still can't include your own slippage, missed fills at circuit limits, or a market
  that changes character. Paper trade first, then start small.
- **Anyone promising 80-90% accuracy is selling something.** Real, tested methods don't look
  like that.
""")

if is_open(top_learn, tab_learn):
    with tab_learn:
        section = st.radio("Section", ["Candle patterns", "Technical analysis", "Fundamentals",
                                       "Top investors", "Pattern quiz"],
                           horizontal=True, label_visibility="collapsed", key="learn_section")

        if section == "Candle patterns":
            st.markdown("### Learn the candle patterns")
            with st.expander("Start here: how to read a single candle"):
                st.markdown(learn.CANDLE_BASICS)
            g1, g2 = st.columns(2)
            group = g1.selectbox("Type", list(learn.GROUPS))
            key = g2.selectbox("Pattern", learn.GROUPS[group], format_func=lambda k: candles.PATTERNS[k][0])
            name, bias, n_c, meaning = candles.PATTERNS[key]
            spot, use, mistake = learn.LESSONS[key]
            dl, dr = st.columns([1, 1.25])
            with dl, st.container(border=True):
                st.plotly_chart(pattern_diagram(key), width="stretch", config={"displayModeBar": False})
                st.caption(f"Textbook example. The shaded part is the pattern ({n_c} candle"
                           f"{'s' if n_c > 1 else ''}); the faded candles show what came before.")
            with dr, st.container(border=True):
                st.markdown(
                    f'<div class="status" style="color:{CDL_TONE[bias]}">{name}</div>'
                    f'<div class="meta">{candles.BIAS_WORD[bias].capitalize()} · {n_c}-candle pattern</div>'
                    f"<p><b>What it says.</b> {meaning}</p>"
                    f"<p><b>How to spot it.</b> {spot}</p>"
                    f"<p><b>How to use it.</b> {use}</p>"
                    f'<p><b style="color:{SELL}">Common mistake.</b> {mistake}</p>', unsafe_allow_html=True)
            hits = d[d[f"cdl_{key}"]]
            if hits.empty:
                st.info(f"{name} has not appeared on {pair} in the history you loaded.")
            else:
                row = candles.pattern_stats(d).set_index("pattern").loc[name]
                st.info(f"**On {pair}:** seen {int(row.seen)} times, most recently on "
                        f"{hits.date.iloc[-1].date()}. The next candle closed higher "
                        f"{row.next_up_pct:.0f}% of the time (average {row.next_avg:+.2f}%). "
                        "Open the Candles tab and hover the markers to find them on the chart.")

        elif section == "Technical analysis":
            st.markdown("### Technical analysis: reading price and volume")
            st.caption("Eight short lessons, in the order worth learning them.")
            for i, (title, body, where) in enumerate(learn.TECHNICAL):
                with st.expander(title, expanded=i == 0):
                    st.markdown(body)
                    st.caption(f"See it in Mizan: {where}")

        elif section == "Fundamentals":
            st.markdown("### Fundamentals: judging the business behind the price")
            st.caption("Mizan's signals are technical. These lessons cover the half you must check yourself.")
            for i, (title, body) in enumerate(learn.FUNDAMENTALS):
                with st.expander(title, expanded=i == 0):
                    st.markdown(body)

        elif section == "Top investors":
            st.markdown("### How well-known investors and traders work")
            st.caption("Short study notes on their published methods, in plain words. They are summaries, "
                       "not quotations: read the books before relying on any detail.")
            school = st.radio("Show", ["All", "Fundamental", "Technical", "Both"], horizontal=True)
            for inv in learn.INVESTORS:
                if school != "All" and inv["school"] != school:
                    continue
                with st.expander(f"{inv['name']}: {inv['style']}"):
                    st.markdown("\n".join(f"- {x}" for x in inv["ideas"]))
                    st.markdown(f"**In Mizan:** {inv['mizan']}")
                    if inv["shariah"]:
                        st.markdown(f"**Shariah note:** {inv['shariah']}")
                    st.caption(f"Approach: {inv['school'].lower() if inv['school'] != 'Both' else 'fundamental and technical'}"
                               f" · Read: {inv['book']}")
            with st.container(border=True):
                st.markdown(learn.COMMON_GROUND)

            st.markdown(f"### Apply it to {pair}")
            a1, a2 = st.columns(2)
            with a1, st.container(border=True):
                st.markdown("**Uptrend checklist (Minervini-style trend template)**")
                tt = learn.trend_template(d, mkt.bars_per_year)
                for text, ok in tt:
                    mark = (f'<span style="color:{MUTED}">– Not enough history</span>' if ok is None else
                            f'<span style="color:{BUY}">✓ Yes</span>' if ok else f'<span style="color:{SELL}">✕ No</span>')
                    st.markdown(f'<div class="lvl"><span>{text}</span><span>{mark}</span></div>', unsafe_allow_html=True)
                known = [ok for _, ok in tt if ok is not None]
                if len(known) >= 7:
                    st.caption(f"{sum(known)} of {len(known)} passed. The method only considers buying when all pass.")
            with a2, st.container(border=True):
                st.markdown("**Stage (Weinstein-style, weekly)**")
                stg, stone, swhy = learn.stage(d, mkt.week_rule)
                st.markdown(f'<div class="status" style="color:{TONE[stone]}">{stg}</div><p>{swhy}</p>',
                            unsafe_allow_html=True)
                st.markdown("**Breakout levels (Turtle-style)**")
                for n, (level, dist) in learn.breakout_levels(d).items():
                    st.markdown(f'<div class="lvl"><span>{n}-bar high</span><span>{px(level)} '
                                f'({"broken, " if dist > 0 else ""}{dist:+.1f}%)</span></div>', unsafe_allow_html=True)
                st.caption("A close above these levels is the classic trend-following entry; the stop "
                           "goes about 2 ATR below.")
            st.caption("These checks are technical only. None of these investors would buy on a chart "
                       "check alone, and neither should you.")

        else:
            st.markdown("### Pattern quiz")
            st.caption("Look at the shaded candles and what came before them, then name the pattern.")
            if "quiz" not in st.session_state:
                new_quiz()
            qz = st.session_state["quiz"]
            ql, qr = st.columns([1, 1.1])
            with ql, st.container(border=True):
                st.plotly_chart(pattern_diagram(qz["key"]), width="stretch", config={"displayModeBar": False})
            with qr:
                pick = st.radio("Which pattern is this?", qz["opts"], index=None, key=f"quiz_pick_{qz['n']}",
                                format_func=lambda k: candles.PATTERNS[k][0], disabled=qz["picked"] is not None)
                if qz["picked"] is None:
                    if st.button("Check answer", type="primary", disabled=pick is None):
                        qz["picked"] = pick
                        score = st.session_state.setdefault("quiz_score", [0, 0])
                        score[0] += pick == qz["key"]
                        score[1] += 1
                        st.rerun()
                else:
                    right_name = candles.PATTERNS[qz["key"]][0]
                    if qz["picked"] == qz["key"]:
                        st.success(f"Correct: {right_name}.")
                    else:
                        st.error(f"Not quite. This is a {right_name}, not a {candles.PATTERNS[qz['picked']][0]}.")
                    st.markdown(f"**How to spot it.** {learn.LESSONS[qz['key']][0]}")
                    if st.button("Next pattern", type="primary"):
                        new_quiz()
                        st.rerun()
                got, total = st.session_state.get("quiz_score", [0, 0])
                if total:
                    st.caption(f"Score: {got} of {total}")

if is_open(top_learn, tab_how):
    with tab_how:
        st.markdown(f"""
### Today's signals, the technical rating and scalping

**Today's signals** (Today screen, and the top of every briefing) is one ranked list made from plans that already
passed Mizan's checks: *Swing* (rated Ready to buy), *Day trade* (validated quick trade), *Momentum* (high risk, half
size) and *Scalp* (small-profit same-day trade). Each shows the entry, take profit (TP), stop loss (SL), reward:risk,
the tested hit rate, the size and when to act. **Strength (0-100)** only ranks them: {signals.W_CHECKS:.0%} checks
passed, {signals.W_HIT:.0%} edge margin, {signals.W_TA:.0%} technical rating, {signals.W_MARKET:.0%} market trend.
It is not the chance of winning.

**Break-even and edge margin.** Risking 6 to make 2 needs 75% wins just to break even. Every signal shows the win
rate its own TP and SL *need* (from the highest price you'd pay, after costs) next to the rate it was *tested* at.
The gap is the edge margin; a negative one is flagged on the card.

**Risk budget.** Signals are marked *take today* strongest first, until the money lost if every stop were hit
reaches your daily limit (default {signals.MAX_RISK_PCT:g}% of the account) or the trade limit (default
{signals.MAX_TRADES}). The rest are marked *skip today*.

**Call tracker** (Scanner → Call tracker). Paste the calls a WhatsApp or Telegram group sends. Mizan reads the buy
range, stop and targets, shows what win rate each call needs, saves them, and later checks every one against the
real daily candles: filled or not, first target or stop first (both on one day counts as a stop), result after costs
when everything is sold at the first target. It needs {calls.MAX_DAYS} sessions at most per call and 20 finished
calls before it gives a verdict.

**Technical rating** is an automatic second opinion: 12 moving averages (SMA and EMA 10, 20, 30, 50, 100, 200; price
above = buy) and 8 oscillators (RSI, Stochastic, CCI, ADX, Awesome oscillator, Momentum, MACD, Williams %R) each vote.
The average vote gives Strong buy (above +{signals.TA_STRONG:g}), Buy (above +{signals.TA_WEAK:g}), Neutral, Sell or
Strong sell.

**Scalping** (Plan & trade → Scalping). Crypto: three long setups on 5m / 15m / 1h candles, each replayed on the
coin's own last ~1,000 candles with fees on both sides; a signal appears only if a target paid after fees (target
first at least {scalp.MIN_HIT:g}%, average +{scalp.MIN_AVG:g}% or more, {scalp.MIN_N}+ cases). Stop 1 ATR below the
entry; the size is cut so a stop-out loses no more than your chosen % of the amount. PSX: the small-profit plans from
the latest scan, with a live check against today's VWAP and opening range.

**Market timing** shows where the trading day stands in Pakistan time and what that part of the day is good for.

### How a signal is built

**1. Twelve rules vote.** Points are added up and scaled to a score from −10 to +10.

| Group | Rule | Points |
|---|---|---|
| Trend | Close above / below the 200-bar average | ±2 |
| Trend | 50-bar average above / below the 200-bar | ±1 |
| Trend | Close above / below the 20-bar EMA | ±1 |
| Trend | Weekly: last week closed above a rising (below a falling) 10-week EMA | ±1 |
| Trend | ADX ≥ 20 with +DI above −DI (or the reverse) | ±1 |
| Momentum | MACD above / below signal, plus a fresh crossover | up to ±2 |
| Momentum | RSI turning up from a pullback / overextended or weak | ±1 |
| Momentum | RSI divergence at a swing low / swing high | ±1 |
| Volume | Volume ≥ 1.5× average on an up / down bar | ±1 |
| Volume | Chaikin Money Flow above +0.05 / below −0.05 | ±1 |
| Breakout | Close above the 20-bar high (with volume = 2) / below the 20-bar low | up to ±2 |
| Vs market | Beating / lagging the market by 3+ points over {engine.RS_BARS} bars | ±1 |

**2. Quality gates hold good scores back.**
- No **Buy** at all if price is below its long-term average, or the symbol is too thinly traded.
- No **Strong buy** unless there is a fresh trigger in the last {engine.TRIGGER_BARS} bars
  (breakout, MACD cross, RSI turn, bullish divergence or supertrend flip), the weekly trend isn't
  down, the wider market isn't in a downtrend, and price isn't stretched more than
  {engine.EXTENDED_ATR} ATRs above its 20-bar EMA.

**Candlestick patterns** (Candles tab) are shown as context and do **not** change the score.
The app reads 18 patterns: hammer, inverted hammer, shooting star, hanging man, doji, marubozu,
inside bar, bullish/bearish engulfing, harami, piercing line, dark cloud cover, morning/evening
star, three white soldiers and three black crows. Each is shown with what the next candle did
after it in the past on that same symbol, because a pattern that hasn't worked there before
isn't worth acting on. A bearish pattern on the latest bar is added to the exit checklist.

**3. Labels.** Strong buy ≥ 5, Buy ≥ 2, Exit / avoid ≤ −2, Strong exit ≤ −5. Long-only:
"exit" never means short selling.

**4. Day trades and short swings** (Day & swing trade tab). Each day is given a setup:
breakout continuation, pullback bounce (RSI-2 under 10 in an uptrend), squeeze (narrowest range
of 7 bars or an inside bar, bought only on a break of the high), momentum, weak, or no clear edge.
The tab then replays the same trade (same entry rule, same target and stop measured in ATRs) on
every past day with that setup, and reports how often the target was hit before the stop. If one
candle touched both, it counts as a loss, because a daily candle can't show which came first.
Costs are paid both ways. The suggested target is the one with the best average result after
costs among levels with 30+ cases; if none is positive, the tab says there is no edge.

**5. Trade watcher.** After you buy, the watcher checks the live price every 15–30 seconds and
alerts you (Telegram call or message, WhatsApp, on-screen beep) when your target or stop is
touched, when price is 75% of the way to target, and at your square-off time for day trades.

**6. Honest testing.** The backtest buys at the *next* bar's open, pays costs both ways, and
lets gaps hurt. It is the only fair judge of these rules, so check it (and the Scanner's
list-wide numbers) before trusting any signal with money.

No indicator predicts the future. What protects you is the stop-loss, small position size,
and skipping trades when the checks don't line up.
""")

st.markdown(
    f'<p class="small" style="margin-top:2rem">Educational tool, not financial advice. Data: {source}'
    + (", daily candles (UTC); today's unfinished candle is ignored so signals don't change intraday. "
       "Scholars differ on the Shariah status of crypto; confirm each coin yourself and avoid "
       "futures, margin and interest-bearing products.</p>" if is_crypto else
       ". KMI index membership is reviewed periodically, so confirm a stock's current Shariah status "
       "and purify any non-compliant income portion of dividends.</p>"),
    unsafe_allow_html=True,
)


if is_open(top_trade, tab_spot):
    with tab_spot:
        # The order ticket moved to Dashboard → Execution desk (LIMIT + MARKET, sizing, test orders,
        # open orders, cancel, fills). The old ticket here called env() with two arguments and crashed.
        st.markdown("### Binance spot orders")
        st.info("The Binance Spot order desk is now in **⚖ Dashboard → Execution desk**: LIMIT and MARKET "
                "orders, risk-based sizing, exchange-filter validation, a Binance test order before any real "
                "order, open orders with cancel, order status and fill history. Testnet is the default; live "
                "needs BINANCE_LIVE_TRADING=true plus your confirmation on every order.")

