# Mizan Trading Intelligence v4.6: PSX Shariah + every Binance Spot market

## New in v4.6: fake breakouts (the ANL case) and win rate (read BACKTEST.md)

**🔍 Breakout check** (Pro signals tab): type any symbol, see whether its latest breakout is HOLDING, RETEST
HELD, FAILED (closed back below the level within 3 days = the fake-out sign) or LOST, with the breakout close,
margin, volume, stretch, and PSX warnings (price under Rs 20, low free float). On 572 real breakouts, those that
closed back inside won only 16% of the time (−0.32R) vs 55% (+1.03R) when the level held.

**Live warning:** open trades (Portfolio tab, filled signals, `briefing.py --manage`) now get a fake-breakout
warning when the breakout they bought closes back below its level. Signal cards for breakout setups show what to
watch.

**Tested, and NOT adopted** (they didn't beat v4.5 on real data): breakout quality filter, wait-for-confirmation
entry, sell on a failed close, don't chase stretched breakouts, sell 1/3 at +2R. Each is a switch in
`backtest.py` (`--quality --confirm --fail-exit 3 --no-chase 3 --partial 2`) so you can test them on PSX, where
results may differ. A regression test now guards each setup's stop rule (a draft bug was caught by it).

## New in v4.5: realistic back-test on real data, and a better crypto strategy (read BACKTEST.md)

**Re-checked:** six things made earlier back-tests look better than reality, all fixed: the v4.4 realistic T1
used future trades (look-ahead), no slippage, targets filled on a touch, a 1-day vs 3-day entry-window mismatch,
same-day stop/target always guessed, and no account-level test (all coins signal on the same day).

**`backtest.py`:** a walk-forward test of the WHOLE signal system with a real account (fees, slippage, 2-day
entries, hourly stop/target order, 1% risk, max 5 positions), train 2018-2023 / test 2024-2026. Results on real
Binance data for the 10 biggest coins (2024-2026, never used to choose anything):

| | Per year | Worst drop |
|---|---|---|
| **v4.5 PRO BUY (trend system)** | **+3.1%** | −21% |
| v4.4 PRO BUY (7 gates, protect-profit exit) | −1.8% | −14% |
| v4.3 PRO BUY (7 gates, fixed target) | −1.7% | −19% |
| Buy & hold the same 10 coins | −14.8% | −75% |

**Crypto now uses the TREND SYSTEM** (`edge.SYSTEM`): PRO BUY = a trend setup fired (new: 50-day-high
breakout; mean reversion removed, it lost money) + BTC RISK-ON + liquid. Exit = **trend ride**: no fixed target,
stop to break-even after +1.5R, then 3 ATR under the highest close, 60 days max. Take the top 5 by conviction.
The other checks are shown as ⓘ information. Expect ~35-45% winners, profits from a few big trends, and far less
than buy & hold in boom years (2024: +8% vs +100%) but much smaller losses in bad ones (2022: −4% vs −70%).

**PSX keeps the 7-gate system** (not back-tested here: no PSX data reachable). Run
`python backtest.py --market psx --list KMI30` on your computer; if the trend system wins there too, set
`SYSTEM["psx"] = "trend"` in edge.py.

New in the 🎯 Pro signals tab: **📊 Back-test on real data** (results and account curves). Open-trade advice,
the journal and phone alerts follow each market's exit. Tests: `tests/test_backtest.py` (no look-ahead proof,
hourly order, trend exit, slippage, account rules).

## New in v4.4: the trade manager (so a pump can't turn back into a loss)

**What went wrong before (the PORTAL case).** A signal's target 1 was always entry + 1.5 × risk, and the stop
could be up to 3 daily ATRs away. On a volatile coin that put T1 30-45% above the entry, so a +24% spike could
miss it. Nothing protected the open profit either, so the price could fall all the way back to the stop.

**Now (`manage.py`), in back-tests, signals, the journal and live alerts alike:**
1. **Realistic T1**: the gain that at least 60% of this setup's past trades really reached (0.8R-1.5R; 1R if
   under 10 past trades). Cards show T1 in % and the managed vs old fixed back-test result side by side.
2. **Sell half at T1.**
3. **Break-even**: after T1 or +1R, the stop moves to entry + fees.
4. **Profit lock**: once +1R, never give back more than half the best gain.
5. **Trail** the rest 2.5 ATR under the highest price; T2 is a stretch goal.
6. **Pump rule** (live): +15% or 2 daily ATRs within a day → sell half now, even below T1.

On simulated pump-and-fade coins, trades that were up 1R+ and still ended as a loss fell from 10% to 0%, and
the T1 hit rate rose from 30% to 41%. The cost: profits are banked earlier, so big runners earn less. That's why
a PRO BUY still needs the MANAGED exit to have tested profitable (gate 6 is now **Payoff**: past winners at
least as big as past losers, and the realistic T1 still pays 0.6R after costs).

**Manage my open trades** (in the 🎯 Pro signals tab): every open trade from the Portfolio tab and every filled
Pro signal, with what to do now (HOLD / RAISE STOP / ACT NOW) and the new stop. A form checks any trade you're in
(symbol, entry, stop, date). Crypto uses 1-hour candles + the live price.

**Phone alerts**: `python briefing.py --manage --send` (every 15 minutes on your computer is best for crypto), or
the hourly GitHub workflow `manage.yml` (variable `MIZAN_MANAGE` = `on`) for filled Pro signals.
The journal now records each trade's **best gain**, so "it pumped but I still lost" shows up in the track record.

Fixed in v4.4: `--pro` alerts were marked "already sent" even when no message channel was set up.

**Most important habit:** put the stop (and the raised stops) on Binance as a real stop-limit or OCO order. A
pump at 3 am won't wait for you to open the app.

## New in v4.3: 🎯 Pro signals, every Binance market (US stocks, gold, high movers), PSX pro tools

### 1. Pro signals: fewer, better-tested BUYs (`edge.py`, new tab "🎯 Pro signals")
A symbol is a **PRO BUY** only when **all 7 gates** pass:

| Gate | What it checks |
|---|---|
| Setup active | one of the 7 Pro setups fired on the last completed candle (or within 3) |
| Tested edge | the setup made money after costs on this symbol, **blended with the same setup on every other symbol of its class** (few own cases = trust the group more; empirical-Bayes shrinkage) |
| Holds out of sample | still positive on the **last 30% of history** (walk-forward). Setups that only worked long ago are cut |
| Market not risk-off | regime of the class benchmark: BTC (crypto), SPYB/QQQB (US stocks), PAXG (gold), KMI-30 basket (PSX) |
| Trends agree | 2 of 3 timeframes up (4h or monthly, daily, weekly) and none down |
| Reward:risk | ≥ 1.3 to target 1 after costs |
| Liquid | enough daily turnover to get in and out |

Each signal has a **conviction 0-100 / grade A+…D** (edge 25, regime 15, trend agreement 15, relative-strength
rank 15, volume 10, reward 10, timing 10, minus penalties for overbought, stretched, thin, wide stop, leveraged
ETF tokens, or losing in this kind of market before) and the **tested T1-first hit rate with its 95% range**.
WATCH = close (5+ gates). Cards show every gate ✓/✗, entry/stop/T1/T2, position size from your risk %.
Random price data produces **zero** PRO BUYs in the tests: the gates don't invent edges.

### 2. Live track record (`journal.py`)
Every PRO BUY / WATCH is written to `mizan_data/signals.json` and later graded like a real order (filled if the
entry trades within 3 candles; then stop or T1, whichever first; both in one candle = loss; time exit after the
hold period). The tab shows hit %, average R, profit factor by market, class, verdict and grade. **This is the
only accuracy number that can't be fooled by hindsight**: after 20+ closed signals you will see whether A/A+
really beat C/D on your markets.

### 3. Every Binance spot market (`markets.py`, sidebar "Coin list")
- **US stocks on Binance (bStocks)**: tokenized US shares/ETFs on Binance spot, ticker + B (NVDAB = NVIDIA,
  TSLAB, SPYB, QQQB, ...), 24/7 against USDT; not available to US residents. Curated list + live detection from
  Binance's product tags. A **US-session clock** (open / pre-market / after-hours / closed, with daylight saving)
  warns that weekend moves happen with no real-share price behind them. If Binance has no candles, the real US
  share from Yahoo is used and labelled. Leveraged ETF tokens (SOXLB, SKUUB, SKDDB) are flagged.
- **Gold**: PAXG and XAUT (1 token = 1 oz). Before v4.3 PAXG sat in the stablecoin list and was never scanned.
- **High movers**: ranked by *usable move* = half the day's range minus fees and one price tick. Pairs where one
  tick is more than 0.3% of the price, or under USD 5M a day, are left out. Optional max price.
  **About cheap coins:** a low price alone does not give more profit. 100 USDT in a 0.001 coin that rises 5%
  earns the same 5 USDT as 100 USDT in BTC rising 5%. Only a bigger % move helps, and cheap coins often lose
  part of it to a coarse price tick. The tab shows this calculation.
- **Everything on Binance**: crypto + US stocks + gold in one scan, each judged against its own benchmark.
- The old "All Binance spot" list is now coins only (stocks and gold no longer mix in).

### 4. PSX pro tools (`psx_pro.py`, in the Pro signals tab when PSX is selected)
- **Sector rotation** (relative-rotation chart): LEADING / IMPROVING / WEAKENING / LAGGING sectors from the
  histories already downloaded; each PSX signal card shows its sector's quadrant.
- **Volume shockers**: today's volume vs the 30-day average from the PSX screener, adjusted for how much of the
  session has passed (≥ 2.5×, at least PKR 2M traded).
- **Price locks**: at / near the upper or lower lock, using the larger of 10% or Rs 1 (so a Rs 6 stock can move
  16.7% before locking). Plain notes on what a lock means for an order.
- **Fundamental guard rails** from the screener on every PSX card: free float under 15% (easy to push around),
  negative or very high P/E. The scan takes the biggest companies first when you cap the number of symbols.

### 5. Phone alerts
`python briefing.py --pro EVERYTHING --send` (or `BINANCE_ALL`, `BSTOCKS`, `GOLD`, `MOVERS`, `PSX`; `--watch`
adds WATCH signals). GitHub workflow `pro.yml` (off until variable `MIZAN_PRO` = `on`; DEPLOY.md section 7).

### Tests
`python -m pytest tests/test_v43.py` (23 tests: market classes, US hours, movers and tick filter, catalog lists
and offline fallbacks, regime, walk-forward split, random walks give no PRO BUY, each gate blocks on its own,
journal fill/stop/target/expiry rules, PSX locks with the Rs 1 rule, shockers, sector rotation, CLI) and
`python tests/test_prodesk_app.py` (the full app: PSX tab, then crypto + US stocks + gold). All earlier tests pass.

**What this can and can't do.** Stricter gates remove many bad trades, and out-of-sample testing removes setups
that only looked good in hindsight. Nothing makes signals certain: a 60% tested hit rate still means 4 losers in
10. The journal will tell you honestly how the signals do on your markets; trust it over any single number.

## New in v4.2: Pre-move watchlist (crypto): coins loading up BEFORE they move

Why: every other list in Mizan plans entries from completed daily candles and drops coins that have already run
(EXTENDED / AT TARGET 1). That is right for tested plans, but a quiet coin that is about to break out never showed
up until it was +12% or more (for example AT/USDT's +250% day: not in the 20-coin list, no plan the day before, and
removed as AT TARGET 1 once it ran). The new watchlist looks for what usually comes first.

- **Every Binance spot USDT coin** (stablecoins, leveraged tokens and `CRYPTO_EXCLUDE` left out, at least USD 1M a
  day), on **1-hour candles**, rescanned every 15 minutes in the background (`premove.py`).
- **Loading score 0-100** from four checks: *coil* 30 (TTM squeeze ON and not yet released, band width near its
  tightest of ~3 weeks), *quiet accumulation* 25 (OBV and Chaikin Money Flow rising while price is flat),
  *volume waking up* 25 (last 3 hours at 2-3× the normal hourly volume while price has barely moved), *tight base*
  20 (2-day range under 15%, higher lows, price in the upper half).
- **Sentiment and catalysts, up to +20** (`sentiment.py`): Binance announcements from the last 72 h (Futures
  perpetual launch, HODLer Airdrops, Launchpool / Megadrop, Binance Alpha, new spot pair, Margin / Earn) and
  CoinGecko's trending list (search-attention spike). A **delisting or Monitoring Tag notice removes the coin**.
- **Rejected on purpose**: coins already up more than 8% in 24 h, more than 3% above their breakout level, or in a
  1-hour downtrend. This list is for *before* the move.
- **Statuses**: LOADING → READY (3+ checks, within 3% of the breakout level) → BREAKING OUT (crossed in the last 2
  candles); FAILED (below the "wrong below" level). Each card shows the breakout level, the invalidation level
  (your stop), the checks met, 1h volume ×, squeeze hours and the reasons.
- **Where**: Command center → *Pre-move watchlist* card (crypto), under Top setups. Expand it for the full list,
  the minimum score and the sentiment source status.
- **Phone alerts**: the card's *Phone alerts* toggle (while the app runs), `python briefing.py --premove --send`
  (on your computer, every 15 minutes), or the GitHub workflow `premove.yml` (hourly, off until you set the
  variable `MIZAN_PREMOVE` to `on`; DEPLOY.md section 6). Each coin/status/level is sent once.
- **Coin list cache** cut from 6 hours to 15 minutes (`COIN_LIST_TTL` in `data.py`) so a coin that wakes up joins
  the scan the same session.
- Settings are at the top of `premove.py` and `sentiment.py`. Tests: `python -m pytest tests/test_premove.py`
  (simulated candles: coiling coins score 54-80 and are listed; 20 random coins scored 3-36 and none were listed;
  pumped and downtrend coins are rejected; announcement and trending parsing).

**Be clear about what this is.** It is an *early watch, not a backtested signal*. Nothing can predict a +250% day;
most coins on this list will move a little or not at all. What it does is narrow ~300 coins to the handful that are
coiled, with the level that confirms the move and the level that says you were wrong. Wait for the breakout, size
small, and exit below "Wrong below". The Binance announcement list it reads is public but not part of Binance's
official trading API: if Binance changes it, the card says "announcements unavailable" and the price/volume checks
keep working.

## v4.1.1 fix: live prices in "Top setups now"

The Top setups panel read prices from ONE bulk request (PSX trading board / Binance ticker list), while the
cockpit used a per-symbol chain with fallbacks. When the bulk request failed (blocked host, PSX change),
every setup card showed "No live price"; when it failed after one success, the cache kept serving the old
board, so prices froze under a LIVE badge.

- Setup symbols that the bulk feed misses, or only has as a frozen copy (older than 45 s), are now fetched
  one by one through the cockpit's chain (PSX intraday ticks → trading board → screener; Binance → Coinbase),
  strongest first, at most 15, never holding the page more than 4 s (`SETUP_LIVE_MAX` in `dashboard.py`,
  `LIVE_STALE_S` in `data.py`).
- The header badge is honest: `LIVE · source · 12:41:05 (4s ago)`, `STALE`, or `NO LIVE PRICES`, and each
  card shows the time of its quote. The radar's 🏆 tab shows the same line.
- Fixed a crash in the last PSX fallback (screener) when it returned nothing.
- Tests: `python tests/test_live_setups.py` (new); all earlier tests pass.

## New in v4.1: advanced live "Top setups" (PSX + crypto)

`setups.py` (new) turns the old Top-setups list (engine BUY rows sorted by score) into a ranked, live setup board:

- **Every planner counts**: swing plans (engine), the Pro desk's best setup (with its replay on the symbol's own
  history) and next-session day-trade plans. Plans the engine marks "No clean setup" are never listed.
- **Quality 0-100 and grade A+/A/B/C/D**, from 7 parts you can see per setup: edge (tested T1-first % minus the
  % the plan needs to break even after costs, shrunk toward neutral with few cases, and never a bonus for an
  untested plan), trend (engine score, Pro rating, weekly trend), reward:risk, volume, live timing, room to the
  next resistance, and agreement (how many of the 3 planners say BUY). It is a ranking, not a win chance.
- **Penalties shown on the card**: thin trading, near PSX's +10% upper lock, RSI ≥ 75, index downtrend, Pro desk
  AVOID/SELL, a tested hit rate below break-even.
- **Live layer** (PSX trading board every 10 s in session; Binance every 5 s): ENTRY TRIGGERED / IN BUY ZONE /
  NEAR ENTRY (within 1.5%) / WAITING / EXTENDED, % still to the trigger, open R once triggered, position in
  today's range, and **volume pace** (today's volume vs the 20-day average, scaled to how much of the PSX session
  has passed). Setups whose stop or T1 has already been hit drop off.
- **Sector cap** (PSX sector names from psxdata): at most 2 per sector by default, so the list isn't four cement
  stocks that move together. **Market breadth** line: advancers/decliners, % above the 50/200-day averages, mood.
- Command center: top 5 cards with a stop → entry → T1 → T2 track and the live price marker; filter All /
  Ready now / Swing / Pro / Day. Opportunity radar → **🏆 Top setups** tab: planner filter, minimum quality,
  max per sector, ready-only, full table, detail cards with the score breakdown, **🔔 Watch T1 / stop** button,
  your position size, and CSV export.
- Settings at the top of `setups.py` (WEIGHTS, NEAR_PCT, MIN_LIQUID, LOCK_WARN, FEW_CASES, GRADES).
- Tests: `python tests/test_setups.py` (new). All earlier tests still pass.

---


## New in v4: a fully live, faster dashboard and a Pro analysis desk

### Why v3 felt slow and "not fully live", and what was fixed
| Problem in v3 | Cause | v4 fix |
|---|---|---|
| Dashboard appeared last, analysis "not loaded" | Every tab (backtests, scanners, pattern charts, live boards…) ran on **every** click, and the Dashboard was drawn at the very end of the script | **Lazy tabs**: only the tab you're looking at runs; the Dashboard is drawn right under the tab bar. Tab settings are kept when you switch (`ui_state.py`) |
| Radar results never updated on their own | The 15 s fragment re-scanned, but the results tables were outside it, so they only changed when you clicked something; the scan also ran inside the page, so the page waited on downloads | Radar scans in a **background thread**; the whole radar (tables included) redraws itself every 5-15 s |
| Prices weren't live in the tables | Live price fetched per symbol (PSX downloaded the whole trading board once per symbol) | **Bulk live prices**: one request for every symbol (PSX board / Binance tickers), refreshed every 5-15 s, with a *Live state* per row (IN BUY ZONE, ENTRY TRIGGERED, AT TARGET 1, STOP HIT…) |
| Clicks took seconds | Backtest and history checks recomputed on every click | Memoised per download (recomputed only when new data arrives) |
| A blocked source froze the page | Failed downloads were retried on every rerun with 15-20 s timeouts | Failures remembered for 45 s, faster timeouts, bad hosts skipped, last good data served and labelled **STALE**; parallel callers share one download |
| News held up the page | Headlines downloaded before anything was drawn | Headlines load in the background |

Measured offline (same made-up data, Python 3.13): first page load 3.7 s → 1.5 s; each click 1.5 s → about 0.9 s.
With real network the gain is larger, because v3 also waited for downloads in tabs you weren't viewing.

### Live command center
- Status bar refreshes every 5 s: market clock, live price of your symbol, data age (STALE badge if a refresh failed),
  radar progress, keys, alerts. Target/stop events from the trade watcher pop up as toasts on any view.
- **Live cockpit**: price vs your plan every 5 s (crypto) / 10 s (PSX in session), a stop → entry → T1 → T2 track,
  and a live state pill. PSX plans get a *Watch: alert at T1 / stop* button.
- Chart: **today's forming candle** drawn in gold (from PSX ticks / Binance 1h + live price), Supertrend overlay,
  confluence zones and volume profile overlays. Signals still use completed bars only.
- KPIs (30 s), heatmap and top setups refresh by themselves.

### ✦ Pro analysis (new view, `pro.py`)
- **30+ indicators**: EMA 9/21/50/100/200, SMA 10-200, Hull MA, VWMA, Ichimoku, Supertrend, Parabolic SAR, ADX/DMI,
  MACD, RSI 14 & RSI 2, Stochastic, Stoch RSI, Williams %R, CCI, MFI, Awesome & Ultimate oscillators, momentum,
  Bull/Bear power, ATR, Bollinger, Keltner, TTM squeeze, Donchian, OBV, CMF, Heikin Ashi.
- **Technical rating** (moving averages + oscillators vote BUY / NEUTRAL / SELL) with three gauges.
- **Multi-timeframe trend**: daily, weekly, monthly (+ 1h / 15m for crypto).
- **7 trade setups** — trend pullback to EMA 21, 20-bar breakout on volume, volatility squeeze, RSI-2 dip in an
  uptrend, Supertrend + MACD momentum, Ichimoku cloud breakout, oversold reversal candle. Each gives the exact
  **entry** (buy stop / at close), **stop-loss** (structure-based, kept between 1 and 3 ATR), **T1 / T2 / T3**,
  reward:risk after costs, position size from your risk budget, time stop and exit rule — and a **replay on this
  symbol's own history**: cases, % T1 before stop, the win % needed to break even, average R, profit factor.
  Under 15 past cases = "too few to judge", never "validated".
- **Best setup now** with Log / Alert / To-desk buttons, and a live tracker against its levels.
- **Entry menu** (confirmation, pullback zone, aggressive, POC retest), **stop-loss menu** (ATR, swing low,
  chandelier, supertrend, Kijun, SAR, EMA 50, pivot S1, value-area low) with one recommended stop, and an
  **exit checklist** for holders with trailing-stop levels.
- **Key levels**: confluence zones (where pivots, Fibonacci, volume profile, EMAs, swing points agree),
  classic / Fibonacci / Camarilla daily and weekly pivots, Fibonacci retracements and extensions, POC / VAH / VAL.
- Verdict: STRONG BUY / BUY / WAIT / HOLD / AVOID / SELL (long only: never a short).

### Radar additions
New **⚡ Live triggers** and **✦ Pro setups** tabs; columns for live price, live %, live state, Pro verdict, rating,
best setup and its replay stats; scanner controls (batch size, rescan interval, live refresh rate, rescan now).

### Settings / switches
- `MIZAN_EAGER_TABS=1` draws every tab on every run, like v3 (for tests and debugging only; slower).
- Radar: after a full sweep it rests (default 3 min) because daily bars only change when new ones are published;
  live prices keep updating meanwhile. A radar nobody is looking at stops after 3 minutes.

### Tests
`python tests/test_pro.py` (new), `python tests/test_dashboard.py`, `python tests/test_app.py`,
`python -m pytest tests/test_engine.py tests/test_signals.py`. All pass offline.

---

## Earlier: v3

## New: the ⚖ Dashboard (advanced command center)

The first tab is now a trading-terminal dashboard with a dark "Mizan Terminal" theme (light theme still
available from ⋮ → Settings). It has four views:

| View | What it does |
|---|---|
| **Command center** | Live status bar (PSX session clock, data source + age, radar coverage, Binance mode, AI, alerts); portfolio KPIs; a 4-panel Plotly chart (candles, EMA 9/20/50/200, Bollinger, VWAP, S/R zones, entry/stop/T1/T2 lines, buy/exit markers, volume, RSI, MACD) on Daily, crypto 1h/15m/5m or PSX intraday ticks; a signal cockpit with a BUY / SELL / HOLD / WAIT verdict, score gauge, entry zone, stop, targets, reward:risk after costs, quantity and money at risk; crypto heatmap (Binance 24h) or PSX heatmap; top setups; headline pulse. |
| **Opportunity radar** | Honest auto-rescan: every 15 s it analyses the **next batch** of symbols and shows real coverage, last batch time, sweep count and the real time a full sweep takes. Categories: Swing, Intraday, Breakouts, Unusual volume, Next session / watchlist, Bearish, plus an opportunity map (score vs relative volume). Shariah filter (All / compliant / non-compliant / unverified), search, min R:R, CSV export. |
| **Portfolio & risk** | PSX holdings (manual or Meezan statement import, labelled *not broker-confirmed*), Binance balances (broker-confirmed, session only, never saved), live valuation, exposure charts, trade journal (open/close, fees, R-multiples), win rate, profit factor, expectancy, equity curve, daily P&L, max drawdown, daily loss limit. PKR and USDT are only combined at a USDT→PKR rate you enter. |
| **Execution desk** | Binance Spot LIMIT and MARKET orders, risk-based sizing, exchange-filter validation (tick, step, min/max qty, min notional), balance check, **Binance test order** (validated, nothing placed), confirmation tick (+ typing the pair for live), open orders with cancel, order status lookup, fill history, live-key permission check (warns if withdrawals/margin/futures are enabled). |

Position size = risk budget ÷ (entry − stop + round-trip costs), rounded down to the lot/step, capped by
max position %, cash and (on PSX) **PKR 500 per trade**.

Honesty rules: every figure is labelled LIVE / EOD / CACHED / MANUAL / BROKER / UNAVAILABLE; nothing is
filled in when a source fails; no order is ever sent without your confirmation; spot only.

### Meezan
Meezan Bank / Al Meezan / Meezan-linked brokerage do not publish a verified public trading or portfolio
API, so Mizan does not log in to Meezan or place orders there. Track holdings by importing a statement
export (CSV/XLSX: symbol, quantity, average cost; column names are matched loosely) or by manual entry.

### Data files
The journal and holdings are saved to `mizan_data/portfolio.json` (override with
`MIZAN_PORTFOLIO_FILE`). On Colab this folder is wiped when the runtime resets: use **Export journal
(JSON)** and re-import it next time.

## Earlier notes

Buy, exit and breakout signals with entry/stop/target plans for Shariah-compliant
PSX shares (KMI-30, KMI All Share, or all of PSX with a Shariah label) and Binance spot crypto.

## Binance spot order entry (new)

The app already analyses Binance spot markets. The **⚖ Dashboard → Execution desk** adds
a manual order ticket for Binance Spot:

- LIMIT / GTC BUY and SELL orders only; no futures, margin, leverage, borrowing, shorting or withdrawals.
- Testnet is the default. Add `BINANCE_TESTNET_API_KEY` and `BINANCE_TESTNET_API_SECRET` to Streamlit
  secrets to connect to Binance Spot Testnet.
- Live trading is locked unless you deliberately set `BINANCE_LIVE_TRADING = "true"` and provide
  `BINANCE_API_KEY` / `BINANCE_API_SECRET`.
- Every order requires a preview and a separate confirmation click. The connector checks the pair's
  exchange filters, rounds price/quantity down to allowed increments, checks minimum notional and
  available free balance, then submits the order.
- Use a dedicated API key with **Spot Trading only**, withdrawals disabled, and IP restrictions enabled.
  Never paste keys into chat or commit a populated secrets file.
- Orders are not automatically protected by the stop-loss in a Mizan signal. Monitor open orders and
  manage exits separately. A limit order can remain unfilled.

Testnet setup: create Spot Testnet API credentials through Binance's Spot Test Network, place a small
test order, and verify the order status before enabling live mode. Availability and API access can vary
by region and account. Live trading is optional and remains off by default.

## New in v7: fewer "wait" days (best available trades, watch list, two fixes)

Before, a day's answer was often "wait" even with many stocks in an uptrend, because a plan had to pass
every check of its type (11 for a day trade, 12 for a small-profit trade, and no more than one caution
for a swing). Now there are two tiers:

- **Passed every check**: the strict list, unchanged.
- **Best available (half size)**: plans that missed up to three *quality* checks but none of the *hard*
  ones. Hard checks are never relaxed: a positive average after costs, a tested hit rate at or above the
  plan's own break-even rate, enough past cases, still working on recent cases, liquidity, a reachable
  target, Shariah. Each card names the checks it missed and is sized at half. These lose more often than
  the strict signals; that is what the half size is for. Switch the tier off in Today → Automatic
  briefings → *Also show best available trades*.
  - Swing: a Buy signal with no failed check but two or more cautions (*Tradable, with cautions*). The
    Today screen now says **BUY, HALF SIZE** for these instead of WAIT. Entry is not allowed above the
    last close.
  - Day trade: an edge that failed up to 3 of the 11 validation checks (for example the market trend,
    the 200-day average, RSI-2, a pivot before TP).
  - Small-profit day trade: up to 2 soft misses (hit rate 45-55%, stop rate 35-45%, stop wider than 4%,
    below the 50-day average, or an ordinary day without a buy setup). Small-profit plans are now also
    worked out on ordinary days, not only on the four buy setups.
- **Closest to a signal**: when fewer signals than the message has room for, a watch list of uptrend
  stocks with the price that would trigger each one (a trade above today's high, a pattern break).
  It is a list of alerts to set, not of buys.
- **Fix, circuit breaker**: it used to count every small-profit *signal* as a trade when you had marked
  none as taken, so two losing signals in a row hid all small-profit signals for a day. It now counts
  only trades you marked as taken (Track record → Trades I actually took).
- **Tip**: the default list is KMI-30 (30 stocks). Choose **KMI All Share** in the sidebar and in
  Automatic briefings (or set the GitHub variable `MIZAN_UNIVERSE` to `KMIALLSHR`) to scan every
  Shariah stock; most stocks moving on a given day are outside the KMI-30.
- Signals are still built from DAILY candles after the close. A stock that starts moving during today's
  session shows up in the evening scan, as a plan for the next session.

**Live check**: `python live_check.py` runs one real PSX scan and writes `live_check_report.txt`: whether the data
loaded, how many stocks reached each stage, which checks removed the rest, and the message the bot would send.

Limits and thresholds: `NEAR_*` at the top of `board.py`, `NEAR_MAX_FAILS` and `DAY_HARD` in `signals.py`.
New tests: `test_near_miss` in `tests/test_signals.py`.

## Earlier: call tracker, break-even check, daily risk budget

- **Call tracker** (Scanner → Call tracker, `calls.py`): paste the calls a WhatsApp or Telegram group
  sends, exactly as they arrive:

      MLCF
      Buy, 104- 106
      SL, 100
      T, 108- 110- 113- 120- 134

  Mizan reads the buy range, stop and targets and shows each call's own arithmetic from the top of the
  buy range: loss to the stop, gain to the first target, reward:risk and the **win rate it needs to
  break even** (risking 6 to make 2 needs 75%, more after costs). Saved calls are then checked against
  the real daily candles: filled or not (the price must come back to the buy range within 3 sessions),
  first target or stop first within 20 sessions (both on one day counts as a stop), and the result
  after costs when everything is sold at the first target. The scoreboard compares *target 1 first %*
  with *needed %* and gives a verdict once 20 calls have finished. Save calls on the day they arrive,
  before you know how they ended: adding them afterwards makes any source look good.
- **Break-even on every Mizan signal**: next to *Tested: target first 55%* each signal now shows
  *needs 48% to break even*, worked from its own TP and SL after costs. The gap (the edge margin)
  replaces the raw hit rate in the strength ranking, so a close target with a far stop no longer ranks
  high just because it is hit often. A signal whose tested rate is below what it needs carries a warning.
- **Daily risk budget**: signals are marked **TAKE** strongest first, until the money lost if every
  stop were hit reaches your daily limit (default 2% of the account) or the trade limit (default 3 new
  trades). The rest say **SKIP TODAY** with the reason. One line sums it up: *RISK BUDGET: take LUCK,
  MARI. If every stop is hit you lose PKR 4,500 = 0.9% of your account.* Set the account size and both
  limits in Today → Automatic briefings.
- **'At the open' plans** now say to move TP and SL up by the same amount if you are filled above the
  plan price (that is how they were tested), and their numbers are worked from the plan price. Zone and
  buy-stop plans are still worked from the highest price you would pay.
- **Real costs on low-priced PSX shares** in every signal's money figures (the broker's per-share minimum).

## Earlier: ready-made signals, market timing, technical rating, scalping

- **Today's signals** at the top of the Today screen and of every morning and evening message: one
  ranked list of BUY signals, each with **entry, take profit (TP), stop loss (SL)**, reward:risk, the
  tested hit rate, the size, the money at TP and at SL, and **when to act**. Nothing new is invented:
  a signal is only made from a plan that already passed Mizan's checks. Example (made-up numbers):

      1) LUCK: BUY, day trade | strength 83/100 (Strong) | TA: Strong buy | TAKE
         Entry: limit buy at the open, up to 512.50 (plan 510.00)
         TP 525.30 (+3.0%) | SL 499.80 (-2.0%) | reward:risk 1.5
         Tested: target first 55% of 80 past cases (needs 48% to break even) | 195 shares: +PKR 2,589 at TP / -PKR 2,391 at SL
         When: order in before 09:30, fills 09:30-09:45; if it opens above your limit, skip it.

  Four types: *Swing* (rated Ready to buy; TP1, TP2 and a trailing stop), *Day trade* (validated quick
  trade), *Momentum* (high risk, half size) and *Scalp* (small-profit same-day trade, PSX).
  **Strength (0-100) is a ranking, not the chance of winning**: 35% checks passed, 30% edge margin
  (tested hit rate minus the break-even rate), 25% technical rating, 10% market trend (weights at the
  top of `signals.py`).
- **Technical rating (automatic)**: for every symbol, 12 moving averages (SMA and EMA 10 to 200) and
  8 oscillators (RSI, Stochastic, CCI, ADX, Awesome oscillator, Momentum, MACD, Williams %R) each vote
  Buy / Neutral / Sell, folded into Strong buy / Buy / Neutral / Sell / Strong sell. Shown as a card
  on the Today screen (with every indicator's vote) and next to each signal. It is a second opinion
  beside Mizan's own 12-rule score: a signal the rating disagrees with ranks lower and carries a warning.
- **Market timing**: the trading day in Pakistan time (pre-open, opening 15 minutes, morning session,
  midday lull, afternoon, last hour, closing), what each part is good for, and what to do right now.
  In the app and in the morning message. Crypto shows the Asia / London / New York windows.
  PSX hours are set in `PSX_HOURS` in `signals.py` (default Monday to Friday 09:30 to 15:30):
  **confirm Friday and Ramadan hours with your broker and edit them there.**
- **Scalping** (Plan & trade → Scalping, `scalp.py`):
  - *Crypto*: three long setups on 5m / 15m / 1h Binance candles (trend pullback, VWAP reclaim, range
    breakout). Each is replayed on that coin's own last ~1,000 candles with fees and slippage on both
    sides; if a candle touched both TP and SL it counts as a loss. A signal appears only if a target
    paid after fees (target first 40%+, average +0.03%+, 30+ cases). It gives the limit-buy price, a
    do-not-pay-above price, TP, SL (1 ATR), the size (a stop-out loses at most your chosen % of the
    amount), a valid-until time and an out-by time. *Does scalping this coin pay?* tests all three
    setups on one coin and lists its busiest hours. Spot only, no leverage.
  - *PSX*: there is no free multi-day intraday history, so PSX scalps are the small-profit same-day
    plans from the latest scan, plus a **live check** from today's ticks: ENTER (above VWAP, holding
    the opening range, under the buy limit), wait, or skip.
  - On a schedule: `python briefing.py --scalp --interval 15m --only-new --send`, or the optional
    GitHub workflow `scalp.yml` (off until you set the variable `MIZAN_SCALP` to `on`; see DEPLOY.md).
- **Long Telegram messages are now split** into parts under Telegram's 4,096-character limit instead
  of being refused.
- New briefing settings (Today → Automatic briefings): *Start with today's signals*, *Add the market
  timing clock*, *Signals in the message*.
- New tests: `python tests/test_signals.py`.

Honest limits: a signal is a tested plan, not a promise. On many days nothing passes and the message
says so. On 300 test runs with made-up random prices the scalper gave no signal at all, which is the point: it only
speaks when the past record, after fees, says the setup paid.

## Earlier updates

- **Live price at the top of the screen**, refreshed every 15 seconds: price, change since the last
  close, today's low and high, and where it sits against the buy zone, stop and Target 1.
- **Live board** on the order board (every 15 seconds): live price, today's low/high, buy at, TP,
  stop, profit and loss in money, and *what to do now* for every plan.
- **Profit goal** (e.g. PKR 500 or 1,000): on the order board, the live board and the briefings, TP
  becomes the exact sell price for that profit after costs, with a *Realistic?* check against the
  plan's tested move.
- **Evening briefing** (default 16:30 PKT): today's result for the plans (TP hit, stop hit, still
  open, with money), the day's movers, then a fresh scan with the plan for the next session.
- **Validated signals**: a quick trade is only "validated" if it passes all 11 checks: an edge, TP
  inside PSX's ±10% daily price limit (targets beyond it can't hit in one session, so they are no
  longer picked), target hit first in 40%+ of past cases, average +0.15%+ after costs, 40+ past
  cases, still working on the most recent third of cases, above its 200-day average, liquid (PKR 5M+
  a day), no pivot resistance before TP, not overbought (RSI-2 ≤ 90), market not in a downtrend.
  The board shows validated signals by default; the briefings send only those. Edit the limits at
  the top of `board.py` (PRICE_LIMIT, VALID_HIT, VALID_AVG, VALID_N).
- **Momentum (high risk)** signals: strong movers (Momentum, Breakout continuation, Pullback bounce)
  with an average of +0.30% or more after costs that still works on recent cases, even if the target
  is hit less often. Shown as their own *Signal type*, never mixed with validated ones; the briefing
  sends them in a separate section. A stock that opens locked at the upper limit (+10%) counts as
  "no fill" in the track record, and the live board says "Locked at the upper limit: don't chase".
- **Small-profit day trades (Shariah, same day)**, any price (or *Penny only*): for every Shariah
  stock, the small target hit first most often in its own history and a tight stop, tested with real
  costs (incl. the broker's per-share minimum, PKR 0.03 by default: check yours). Shares sized so a stop
  loses at most 1% of the amount. Checks: target first 55%+, stop 35% or less, positive average after
  costs, expected profit per trade > 0, stop within 4%, liquid, order 5% or less of a day's volume,
  above the 50-day average, and didn't close at the upper limit (it could open locked). Each passing
  stock gets an order guide (limit buy max price, limit sell TP, stop, sell-by time: 12:00 half day,
  13:30 or 15:20) and a watch button.
  **Take-profit target**: a fixed **+1.5%** by default (or +1%, +2%, +3%, or *Most reliable (auto)*).
  The fixed target is tested on each stock's own history, so a stock is only listed if that exact
  small target was reached first often enough, with a positive result after costs. Set the default in
  Today → Automatic briefings.
- **Analog day-trade engine** (`analog.py`): every stock-day gets a 12-number fingerprint (1/5/20-day
  return, close location, range vs ATR, volume surge, distance from the 20-day high and 50/200-day
  averages, RSI-2, ATR %, gap). For today's fingerprint, the 150 most similar past days across EVERY
  scanned stock (up to 200,000 stock-days) are found, and their next session is replayed for each
  small target: bought at the open, target or stop first (both = stop), else the close, after costs;
  locked-open days excluded. Shown as *Similar days: TP first / stopped / avg*.
  **Engine check**: the last 60 sessions are predicted from older days only, and the top-ranked fifth
  is compared with all days (lift). Shown in the app and the briefing; below 1.10x it says the edge is
  weak right now.
  **Grades**: A+ = every safety check + similar days agree + momentum burst + engine lift ≥ 1.10;
  A = every safety check + similar days agree; B = safety checks only. *Only grade A+ and A* filter;
  the Track record shows results by grade.
- **Methods from tradermonty/claude-trading-skills** (MIT, see THIRD_PARTY_NOTICES.md), rewritten for
  PSX and applied to the small-profit day trades:
  - **Momentum Burst score** (`burst.py`, from *stockbee-momentum-burst-screener*): 0-100 and A / A- /
    B rating for a 4% breakout or range expansion on rising volume after a quiet base, closing near the
    high, with the trigger-day low as risk. Shown as a column; *Only stocks that made a momentum burst*
    filters to A/A-/B. Briefing lines are tagged `[burst A]`.
  - **Market health** (from *market-breadth-analyzer* / *exposure-coach*): 0-100 from the scanned stocks
    (above 50-day and 200-day averages, how many rose, index trend). Healthy = full amount, Neutral =
    50%, Weak = 25%, Critical = no new trades.
  - **Drawdown circuit breaker** (from *drawdown-circuit-breaker*): no new trades after 2 losses in a
    row (sit out 1 day), or after losing 2% of the account in a day, 5% in a week or 8% in a month.
    Uses the small-profit trades you mark as taken (Track record → Trades I actually took).
  - **Pre-trade checklist** (from *pre-trade-discipline-gate*): 4 questions in each order guide; the
    Watch button unlocks only on GO.
- **Track record** (Today tab): every quick-trade signal is saved; *Check results with real prices*
  checks each one against the real next-session candle (target hit, stop hit, closed at the close,
  not triggered) and shows the hit rate, average and total in PKR, validated vs all. The evening
  briefing adds the same numbers.
- **All PSX stocks** list, every stock labelled *Shariah* or *Non-Shariah* (from KMI All Share);
  non-Shariah ones are tagged `[NON-SHARIAH]` in messages.
- **All Binance spot coins** list: every USDT spot pair with at least USD 1M a day, most traded
  first, without stablecoins, leveraged tokens, meme coins and lending/interest tokens
  (edit `CRYPTO_EXCLUDE` in `data.py`).

## Put it online (no installing, always available)

See **DEPLOY.md**: free hosting on Streamlit Community Cloud, plus the morning briefing sent
automatically every weekday by GitHub Actions.

## Run on Google Colab (easiest)

1. Open a new notebook at colab.research.google.com.
2. Paste everything from `colab_setup.py` into one cell and press Run.
3. Upload `mizan-v3.zip` when asked, then open the link it prints.

Optional Colab Secrets (key icon, left bar): `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`
for the AI analyst, and `MIZAN_PASSWORD` for your own access PIN. If an AI key or phone
alert setting is loaded, the cell creates a PIN automatically so strangers can't use them.

Phone alerts (all optional, all free):
- `CALLMEBOT_USER`: your Telegram @username. Your phone RINGS when a target or stop is hit.
  First message @CallMeBot_txtbot in Telegram and press Start to allow calls.
- `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID`: Telegram text alerts from your own bot (@BotFather).
- `CALLMEBOT_PHONE` + `CALLMEBOT_APIKEY`: WhatsApp text alerts (setup steps at callmebot.com).

## Run on your own computer

    pip install -r requirements.txt
    streamlit run app.py

## Look and layout

Light market-portal design: a navy top bar, a market-watch ticker (filled after you run the
Scanner), a quote header for the chosen symbol (price, change, open/high/low, previous close,
volume, value traded, day range and 52-week range), tab navigation, and Top gainers, Top losers
and Most active panels in the Scanner.

Two themes: white and black. The app follows the device's light/dark setting; switch any time
from the ⋮ menu (top right) → Settings → Choose app theme. Colours for both live in `_THEMES`
at the top of `app.py` and in `.streamlit/config.toml`.

## Today screen and tabs

The app opens on **Today**: the decision for the chosen symbol (BUY TODAY, WAIT or AVOID / EXIT),
exactly what to do, four summary tiles (signal, trade check, chart pattern, news), a chart with the
key levels, and the latest morning briefing for the whole list.

Every candlestick chart has a zoom bar made for phones: **− 1W 1M 3M 6M 1Y 2Y All +**. The price
scale refits to the candles in view; pinch or drag the chart itself, and tap the ⛶ icon on a chart
for full screen.

Everything else sits in five groups, one click away:
Analysis (Signal, Trade check, Chart patterns, Candles, News) · Plan & trade (Profit planner,
Day & swing trade, Backtest) · Scanner (Scanner, Accuracy) · AI analyst · Learn (Learn, How it works).

## Morning and evening briefing

Evening briefing: switch it on in Today → Automatic briefings (default 16:30 PKT), press
*Evening review + plan for tomorrow*, or run `python briefing.py --evening --send`. It checks the
plans of the last scan against today's live high and low, then scans again for the next session.
Command-line options: `--universe ALL`, `--crypto-list BINANCE_ALL`, `--profit-goal 500`,
`--capital 50000`.


One short message before the market opens: the market's mood, stocks rated Ready to buy (entry,
stop, target), chart patterns within 5% of breaking, dip-buy orders worth placing, and what to
avoid or exit. Run it any time from the Today screen, or let it run by itself:

1. **While the app is running:** Today → Automatic morning briefing → switch on, pick the time
   (Pakistan time), Save. PSX sends Monday to Friday; crypto every day.
2. **Even when the app is closed:** schedule this command for the same time.

       python briefing.py --send                 # PSX, KMI-30
       python briefing.py --market crypto --send

   Windows: Task Scheduler → Create Basic Task → Daily (tick Mon–Fri under Weekly if you prefer)
   → Start a program: `python`, arguments `briefing.py --send`, start in: this folder.
   Mac / Linux: `crontab -e` and add `0 4 * * 1-5 cd /path/to/mizan-v3 && python briefing.py --send`
   (04:00 UTC = 09:00 PKT).

It also includes today's news (market and economy headlines, rated good or bad, and a news check
on every stock rated Ready).

Messages go to the channels in the environment: `NTFY_TOPIC` (phone notifications through the free
ntfy app; `MIZAN_APP_URL` makes a tap open Mizan), `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` for
Telegram, `CALLMEBOT_PHONE` and `CALLMEBOT_APIKEY` for WhatsApp. Settings (time, list, amount,
dip-buy %) are saved in `briefing.json` next to the app and shared by both ways of running it.

## Order board (new in v3)

On the Today screen, under the morning briefing: one small plan per symbol for the next session,
built from the latest briefing scan (run the briefing with **KMI All Share** chosen in the sidebar
to cover every Shariah stock). One tab per market and list you've scanned.

- **Plan type**: *Dip orders* (limit buy a set % under the 20-day high, limit sell at your profit,
  stop) or *Quick trades (next session)* (today's setup, bought at the open or above today's high).
- **Board shows**: *Best right now* (top 10; for dips only those within the "close" % of the price),
  *Every symbol with an edge*, or *Everything* (with the reason each one has no edge).
- **Amount per trade**: share counts, profit if the target is hit and loss if stopped, after costs.
- **Check today's live prices**: today's high, low and price next to each plan, and whether it has
  filled, touched the target or the stop.
- Download the board as CSV, or send it to your phone.

### Live board (refreshes every 15 seconds)

Sits on top of the order board. For each plan it shows the **live price**, change since the last
close, **today's low and high**, the **buy price**, **TP (sell at)**, **stop**, shares, profit at TP
and loss at stop, and **what to do now**: *BUY ZONE* (price at the buy or up to 0.5% above it),
*Above buy: don't chase*, *Wait: x% to the buy*, *TP hit: book profit* or *Stop hit*. Rows are
sorted with TP hits and buy-zone stocks first, and a pop-up appears when a stock enters the buy
zone or touches its TP or stop.

- **Profit goal per trade** (above the board, 0 = tested target): e.g. PKR 500 or 1,000 after costs.
  TP becomes the exact sell price for that profit on the share count, and **Realistic?** says
  whether that move is within the plan's tested target (*Only where the goal is realistic* hides
  the rest). The goal applies to the full board, the live board and "Send this board to my phone".
- Choose how many stocks to keep live (5–60). Auto-refresh can be switched off; *Refresh now* works
  any time. When PSX is closed (outside Mon–Fri 09:30–15:30 PKT) it checks every 5 minutes instead.
- **Price range**: *All prices*, *Penny stocks* (last close under the price you set, PKR 10 by
  default) or *Custom range* (any min and max price; max 0 = no limit). Penny mode adds a
  **Penny stocks list**: every penny stock with its signal, trade check, setup, whether a quick
  trade or dip order has an edge, average traded value per day and a liquidity rating.
- **Hide thinly traded**: drops symbols trading under PKR 2M a day (20-day average). Every plan
  also shows a Liquidity column (Thin / Fair / Good).
- The morning briefing adds a PENNY STOCKS section (on/off and the price in Automatic morning
  briefing settings).

What changed from the earlier board: a quick trade's target is now the **most reliable** one that
still keeps at least half of the best average result (instead of the biggest average, which picked
+15–20% targets hit only 6–18% of the time). "Edge" now needs an average of at least +0.10% after
costs and the target hit first at least 25% of the time, so a +0.00% average is no longer an edge.
The morning briefing message includes a QUICK TRADES section and PKR profit / loss on dip orders.

## What's inside

- `engine.py`: indicators, the 12-rule score, quality gates, trade plan, backtest.
- `candles.py`: 18 candlestick patterns, what each says, what to watch on the next
  candle, and what happened after each one in the past (context only, not scored).
- `learn.py`: the Learn tab. Candle pattern lessons with diagrams and a quiz, technical
  and fundamental lessons, and study notes on well-known investors' methods.
- `daytrade.py`: one-day trades and short swings. Setup of the day, next-session plan,
  pivots, and the replayed odds that a target is hit before the stop.
- `deepcheck.py`: the Trade check tab. Trade readiness (every check folded into Ready /
  Tradable with cautions / Skip), the past days most like today and what followed, volume zones
  (volume-by-price support and resistance, and whether your stop is protected), whether the plan
  still works in the last 12 months, and a simulation of the next 50 trades (losing streaks,
  capital drops) at your risk setting.
- `patterns.py`: the Chart patterns tab. Swing points, support and resistance levels (with how
  many times price turned there), and chart patterns drawn on the chart: rising and falling
  wedges, ascending, descending and symmetrical triangles, channels, rectangles, broadening,
  double tops and bottoms, head and shoulders (and inverse). Each shows its confirm level,
  target (arrow) and the level where it's wrong, plus its track record on this symbol (found
  without hindsight). Includes a picture guide of what each shape usually does next.
  Patterns are recognised while still FORMING (the latest swing counts early, before it is fully
  confirmed) and drawn on the Signal and Candles charts too. Forming patterns show the % move
  needed to break each way, maturity, volume drying up, a lean from several clues, and a
  one-click breakout alert. The Scanner's Pattern watch lists forming patterns closest to breaking.
- `planner.py`: the Profit planner tab. Enter the amount, buy price and either a sell price or a
  profit amount (for example PKR 2,000). It works out the shares, profit and loss after costs,
  a stop-loss, the win rate needed to break even, and replays this exact trade on past days:
  any day vs Buy-signal days vs Strong-buy days vs days most like today. Two styles: Quick
  profit (days, Buy signals only, time limit) and Long term (months, only above the 200-day
  average with the weekly trend up).
- `cycles.py`: the Profit planner's "Repeat: buy dips, take profit" mode. A buy order waits a set %
  below the recent high (or buys on a Buy signal); a sell order waits at your profit target; then
  it repeats. Replayed on the symbol's history and drawn on the chart (every buy and sell with
  its profit), with totals vs buy-and-hold, the next order to place, a "call me when it dips to
  my buy price" alert, and a grid of which dip / profit settings worked best.
- `board.py`: the order board (dip orders and quick trades for every symbol, money per trade,
  edge rules, live status).
- `signals.py`: today's ready-made signals (entry, TP, SL, strength), the automatic technical
  rating, and the market timing clock.
- `calls.py`: the call tracker. Reads pasted calls, works out what each needs to break even, and
  scores them against the real daily candles.
- `premove.py`: the pre-move watchlist (v4.2). Loading score, statuses, breakout / invalidation levels,
  the scan over every Binance coin and the background watcher.
- `sentiment.py`: Binance announcements and CoinGecko trending, turned into catalyst points per coin.
- `scalp.py`: the scalper. Intraday setups, the replay with fees, the signal with entry / TP / SL,
  and the PSX live confirmation from today's ticks.
- `briefing.py`: the morning briefing: scans the list, writes the message, sends it on schedule
  inside the app, or runs on its own (`python briefing.py --send`).
- `news.py`: the News tab. Recent company, market and economy headlines (Google News, with
  Bing News as a fallback; no key needed), each rated positive / negative / neutral and high /
  medium / low impact, with big events tagged (results, dividends, SBP policy rate, IMF, budget,
  Fed decisions, hacks). Shows how price moved since each headline. Fresh high-impact bad news
  or a big event feeds into Trade readiness. Optional: rate the headlines with the AI provider.
  Switch it off in the sidebar under News.
- `alerts.py`: the trade watcher. Checks live prices in the background and calls or messages
  you when it's time to book profit, when the stop is hit, or at square-off time.
- `data.py`: PSX prices (psxdata) and crypto prices (Binance, then Coinbase, then Yahoo),
  plus live prices for the watcher.
- `app.py`: the Streamlit interface. The "How it works" tab lists every rule.
- Accuracy tab: win rate with its uncertainty range, average trade, profit factor, a
  year-by-year table, and how often each signal label was right, for one symbol and for
  the whole list.
- `tests/`: offline checks. `python tests/test_engine.py`, `python tests/test_signals.py` and
  `python tests/test_app.py`.

## How a signal is built

1. Twelve rules vote across Trend (200/50/20 averages, weekly trend, ADX),
   Momentum (MACD, RSI, RSI divergence), Volume (relative volume, Chaikin Money
   Flow), Breakout (20-bar range) and relative strength vs the market. The total
   is scaled to -10..+10.
2. Quality gates hold a good score back. No Buy below the long-term average or
   in illiquid names. No Strong buy without a fresh trigger in the last 3 bars,
   or while the weekly trend or the wider market is down, or when price is
   stretched far above its 20-bar EMA.
3. Strong buy >= 5, Buy >= 2, Exit/avoid <= -2, Strong exit <= -5. Long-only.

The backtest buys at the next bar's open, pays costs both ways and lets gaps
hurt, so it does not flatter the rules. Tune thresholds and settings at the top
of `engine.py`, then re-check the Backtest tab and the Scanner's list-wide numbers.

## Swing plan (Signal tab)

Entry zone, a "buy above" confirmation trigger, a "don't chase above" line, stop, two targets,
trailing stop, the nearest overhead resistance, a setup grade (A/B/C/No trade), the replayed
odds that Target 1 comes before the stop, and step-by-step management: sell half at Target 1,
move the stop to entry, trail the rest, and exit on a time stop.

## Day & swing trade tab

Each day gets a setup (breakout continuation, pullback bounce, squeeze, momentum, weak, no clear
edge). The tab replays the same trade on every past day with that setup and shows, for several
target sizes, how often the target was hit before the stop, how often it was stopped, how often
neither happened (sold at the close), and the average result after costs. When one daily candle
touched both levels it counts as a loss, because the order inside the day isn't known. The
suggested target is the one with the best average after costs and 30+ cases; if none is
positive, the tab says so.

## Notes

- "The market" is Bitcoin for crypto. For PSX it is an equal-weight basket of
  the largest KMI-30 shares, because index price history isn't available
  through psxdata.
- Crypto uses daily candles in UTC and ignores today's unfinished candle.
- Crypto is spot only. Scholars differ on its Shariah status; confirm each coin
  with a source you trust. Futures, margin and leverage are deliberately absent.

Educational tool, not financial advice.

## Mizan update: all-PSX universe (Option B)

The PSX sidebar now defaults to **All PSX stocks (Shariah + non-Shariah)**. Use the
Shariah filter to show all listed stocks, KMI All Share constituents, or stocks not
listed in KMI All Share (which should be checked separately rather than assumed to
have a definitive Shariah ruling). The stock selector is searchable by ticker.

The default PSX account settings are PKR 100,000 capital and 0.5% planned risk per
trade (PKR 500 at the default capital). Crypto settings remain separate.

Run with:

```bash
pip install -r requirements.txt
streamlit run app.py
```
