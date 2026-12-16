# Mizan Trading Intelligence v4.19: PSX Shariah + every Binance Spot market

## New in v4.19: one answer per coin (the dashboard and the Smart money desk can no longer disagree)

**The complaints:** "sometimes SMC asks me to buy but the dashboard asks me to avoid", "almost all the signals are
in a downtrend", and "give me the exact figures".

**Why the two screens disagreed.** They are two different methods. The dashboard buys strength: its score rises when
price is above its averages with momentum. The Smart money desk buys pull-backs: its entry is a limit order under the
price, reached while price is falling, which is exactly when the dashboard's momentum score is weak. Measured day by
day on the bundled real daily candles (1,008 days of PORTAL, XAI, PIXEL):

| | v4.17 | v4.18 | v4.19 |
|---|---|---|---|
| Days the SMC desk showed a buy plan | 10 | 7 | 0 while the daily trend is down |
| ...and the dashboard said Buy the same day | 0 | 0 | |
| ...and the dashboard said Wait | 8 | 5 | explained on screen (see below) |
| ...and the dashboard said Exit / avoid | 2 | 2 | **0** |

**Where the downtrend signals came from.** Not mainly from the dashboard score. Share of each planner's buy days
that fell in a daily downtrend (50-day trend down or swing structure down), same candles:

| Planner | Buy days | In a downtrend |
|---|---|---|
| Dashboard swing (score) | 57 | 4 (7%) |
| Pro desk verdict BUY | 100 | 28 (28%) |
| Pro best setup ACTIVE | 58 | 21 (36%) |
| Day-trade plan | 120 | 36 (30%) |

**What changed (`verdict.py`, new):**

1. **Direction is read once**, from completed daily candles, and every screen uses it:
   swing structure (higher highs and higher lows, with the last two swing highs and lows printed), 50-day trend,
   the dashboard's trend line, the dashboard score. **Any one of them down = AVOID** on every desk and timeframe.
2. **The entry comes from whichever desk has one**, with exact figures: order type, entry, zone, stop, target 1,
   target 2, each distance in %, reward in R, the win rate the trade needs to break even after costs, the size for
   your account and the loss if stopped.
   * `BUY`: the dashboard's locked signal. `BUY PULL-BACK`: the SMC limit order (the dashboard shows Wait meanwhile,
     and the box says why that is not a conflict). `MANAGE`: a filled SMC trade. `WAIT`: trend fine, no entry, the
     two levels to watch. `AVOID`: trend down, and exactly what must happen for that to end.
   * Direction mixed (not down, not a clean uptrend): the plan is shown at half size.
3. **The same box** is on the dashboard cockpit, in the Entry and exit plan, and on the Smart money desk.
4. **The SMC desk is overruled by the daily trend on every timeframe** (`smc.overrule`): a 15-minute or 1-hour buy
   plan inside a daily downtrend becomes NO TRADE with the reason. A trade that is already filled stays visible as
   MANAGE. Scans get a `daily_trend` column.
5. **Radar and Top setups:** a symbol whose daily trend is down gives no plan from any planner (Swing, Pro, Day,
   Quick), and its radar action is no longer BUY (`setups.TREND_GATE`).
6. **Buy zone fix:** after a spike the dashboard's buy zone could reach below its own stop (PORTAL, 31 May 2026:
   zone 0.0138 – 0.0324 with the stop at 0.0306). The zone now ends half a risk above the stop.

**Checked** (`tests/test_verdict.py` walks every day of the three coins): never a buy answer while the daily trend is
down; whenever the dashboard says Exit / avoid, the SMC desk shows no buy; every buy answer has
stop < entry < target 1 < target 2 and a zone above the stop.

**Read it honestly, this matters more than the feature:**
* **This makes the screens agree. It is not evidence that the signals make money.** On the same 1,008 days the
  answer was AVOID on 868, WAIT on 121, BUY on 14, MANAGE on 5 and BUY PULL-BACK on none. The 14 BUY days were
  followed by an average 5-day move of −15.9% (3 of 14 up); AVOID days by +1.4%. On these three coins, buying when
  everything agreed "up" was buying the top of a pump.
* Those three coins fell 60-90% in the year, and 14 days in a few clusters is a tiny sample. It does not show the
  rule fails on Bitcoin or large coins. It does show the app has **no tested evidence of an edge** on small coins.
* The bearish-candle reading is reported, not used as a filter: there is no data here to justify one.
* No rule produces perfect signals. Use AVOID as the reliable part (staying out of downtrends), treat every BUY as
  a plan with a defined loss, and paper-trade before using money.


## v4.18: signals that stay where they were given, and an SMC read that agrees with the trend

**The complaints:** "the entry was 0.23, the coin dropped, and the signal changed to 0.12", and "the daily SMC chart
says wait for a sweep and a fair value gap while the coin is going up; sometimes it buys in a downtrend".

**What was wrong (all three were in the code, not in the data):**

1. **The swing plan's entry was simply the latest price.** `engine.trade_plan` set `entry = close`, and the toggle
   "Levels follow the live price" (on by default) re-made the plan from the live price on every refresh. So a buy
   "at 0.23" slid down with the market and became a buy "at 0.12"; the first plan was never marked as a loss. Even
   with no buy signal at all the screen showed an entry, a stop and targets around the current price.
2. **The SMC trend flipped on every small swing.** A close under the latest small swing low turned the whole read to
   "Bearish structure: no buy" inside an uptrend, and a close over a small swing high turned it "bullish" inside a
   downtrend, which is where the long setups came from.
3. **The daily SMC chart had no trend filter at all.** The strict filter needs a bigger-picture reading, and daily
   candles were given none, so daily setups were offered against falling markets.

**What changed:**

| Area | Before | Now |
|---|---|---|
| Swing plan (cockpit, entry/exit plan, radar, briefing) | entry = latest price, re-made every refresh | **locked to the candle the BUY started on**; later candles are replayed against it: NEW, OPEN, PAUSED, T1 HIT, STOPPED, EXPIRED |
| A falling coin | entry slides down with it | the signal is **STOPPED OUT** (a loss, closed). A lower entry needs a new BUY signal, shown with its own date |
| No buy signal | entry / stop / targets still shown | status **NO SIGNAL**, levels marked as a reference only, plus what became of the last signal |
| Score dips under Buy for 1-2 candles | plan restarts at a new price | the same signal, on hold (`engine.LOCK_GAP = 2`) |
| Live price | moved entry, stop, targets and the score | never moves the plan. The toggle is now "Preview today's unfinished candle", **off** by default |
| SMC structure | one reading from the latest small swing | adds the **swing structure** (`smc.major_trend`): an uptrend ends only on a close under the low of the leg that made the last break up |
| SMC wording | "Bearish structure" during a pull-back | "Pull-back inside an uptrend", "Bounce inside a downtrend", with the exact level that would turn the trend |
| SMC, price running up without a pull-back | "wait for the FVG or a sweep" | says plainly: this desk only buys pull-backs, there is no entry, it is a missed move and not a sell signal |
| SMC strict filter | bigger picture not down, entry not in premium | also: bigger picture must be **up** on intraday, and this timeframe's swing structure must be up |
| SMC daily | no bigger picture | 50-day trend (`smc.daily_bias`): a daily long is refused when it is down |
| SMC plan after a stopped one | new entry shown with no word about the old | a note names the earlier plan, what happened to it, and that this is a new trade |
| SMC with a filled trade and a newer pending plan | showed the newer plan, hiding the open trade | the filled trade comes first |

**Measured** (`python smc.py --research FOLDER`, the same 12 pairs of real 5-minute candles as v4.16, same 60/40 split):

| Rules | Part | Trades | Won % | Avg R | Profit factor |
|---|---|---|---|---|---|
| v4.15 (every setup) | first 60% | 215 | 30.7 | −0.38 | 0.51 |
| v4.15 (every setup) | later 40% | 141 | 32.6 | −0.33 | 0.55 |
| v4.16 strict filter | first 60% | 55 | 34.5 | −0.27 | 0.61 |
| v4.16 strict filter | later 40% | 16 | 37.5 | −0.21 | 0.68 |
| **v4.18 trend agreement** | first 60% | 17 | 41.2 | −0.01 | 0.99 |
| **v4.18 trend agreement** | later 40% | 9 | 44.4 | −0.07 | 0.86 |

Trend reading on the same candles (15m / 1h / 4h): the old structure changed direction 467 / 111 / 32 times, the swing
structure 246 / 65 / 19 times. On the bundled daily candles the old plan showed a different entry on every later
day of every signal (PORTAL 42 of 42 days, PIXEL 17 of 17, XAI 8 of 8, JVDC 1 of 1); now 0
(`tests/test_engine.py::test_plan_is_locked_to_the_signal_candle`).

**Read it honestly:**
* **No version of the SMC rules made money in this test.** v4.18 is about break-even (−0.03R per trade over 26
  trades). 26 trades is far too few to call it an edge, and most of the gain comes from trading 14 times less often.
* The filter refuses the textbook reversal (sweep at the bottom of a downtrend, then a change of character). On the
  bundled daily candles (`python smc.py --study`) that cost one winner: 4 closed trades with the filter off (3 won,
  +1.40R average), 3 with it on (2 won, +0.97R). Four trades prove nothing either way; switch the filter off on the
  desk if you want to see every setup.
* The swing structure is slower to turn bearish than the old reading (it called a clear downtrend "up" on 11% of
  15-minute candles against 3% before). That is why a setup needs both readings, not the swing structure alone.
* The daily rule (50-day trend) could not be tested: there is no daily history bundled that is large enough.
* Locking the plan does not make a signal better. It makes it **honest**: a signal that fails is shown as a loss
  instead of quietly turning into a new entry lower down.
* Other desks (Pro setups, Day trades, Tickets) plan from each completed candle by design and were not changed.
* **There is no such thing as a perfect signal.** Paper-trade any rule here before risking money.


## New in v4.17: the PSX stock list survives a PSX outage

**The problem:** one failed download of the list left the sidebar empty with "Couldn't load the KMIALLSHR list from
PSX: PSX unreachable after 3 attempts", even when the PSX page opened fine in a browser.

**Now `data.psx_universe` tries three routes** (`tests/test_psx_list.py`):
1. the `psxdata` library, as before;
2. a second, direct download of the same PSX page with browser-style headers and a longer wait;
3. the last list that downloaded successfully, saved in `mizan_data/psx_lists.json`. The sidebar says it is a saved
   copy, from which date, and why PSX could not be reached; it is re-checked every 5 minutes.

When all three fail (a first run with PSX unreachable), the message gives the real reason (no answer / secure
connection refused / proxy / DNS / refused with 403) and what to do.

**What this cannot fix:** if the machine running the app cannot reach `dps.psx.com.pk` at all (typical for Colab
and other servers outside Pakistan, or with a VPN), prices and history cannot download either. A saved list keeps
the symbol picker working, but the real fix is to run the app where PSX answers: your own computer in Pakistan.


## v4.16: the SMC rules measured on 356 real trades, and a strict filter

**The question:** what is the winning rate of the SMC setups, and can it be improved?

**The test** (`python smc.py --research FOLDER`): 12 pairs of real 5-minute exchange candles (ADA, DASH, ETC, ETH,
LTC, NXT, TRX, XLM, XMR, ZEC against BTC, 10-30 Jan 2018; BTC/USDT and XRP/USDT, 24 Nov-4 Dec 2025; the open test
data of the freqtrade project, not bundled here), also resampled to 15-minute and 1-hour candles. Fees 0.1% per
side, 0.2% slippage on stops. The higher-timeframe bias is taken as it was known at each candle. Each series is cut
in time: rules were chosen on the first 60% only, the later 40% is the check.

| Rules | Part | Trades | Won % | Avg R | Profit factor |
|---|---|---|---|---|---|
| v4.15 (every setup) | first 60% | 215 | 30.7 | −0.38 | 0.51 |
| v4.15 (every setup) | later 40% | 141 | 32.6 | −0.33 | 0.55 |
| **v4.16 strict filter** | first 60% | 55 | 34.5 | −0.27 | 0.61 |
| **v4.16 strict filter** | later 40% | 16 | 37.5 | −0.21 | 0.68 |

By timeframe (whole history): v4.15 5m 34.4% / −0.35R (224), 15m 25.7% / −0.39R (109), 1h 30.4% / −0.32R (23);
strict 5m 45.2% / −0.04R (31), 15m 28.6% / −0.43R (35), 1h 20.0% / −0.34R (5).

**Read it honestly:**
* **Both versions lost money in this test.** The "75% won" of v4.15 came from 4 daily trades and meant nothing.
* The strict filter (higher-timeframe structure not down on intraday candles; entry not in the top 38% of the
  50-candle range) raised the win rate by about 4-5 points and cut the loss per trade by about a third, mostly by
  trading four times less often. 16 trades in the check period is a small number.
* Ten other changes were tried on the first 60% and none made the rules profitable: entry at the middle of the gap,
  sweep required, grade A only, grade A/B only, fixed 1R target, 1R/2R targets, wider stop, and combinations.
  **The 0-100 score did not separate winners from losers** (grade A did no better than grade C).
* Costs are not the whole story: with zero fees and zero slippage the v4.15 rules still averaged −0.16R and −0.05R.
* A win rate can be pushed up by moving the target closer; that was tried (fixed 1R: 35.5% won, same −0.38R) and
  is not an improvement, so it was not adopted.
* The sample is narrow: one 20-day window of a falling alt-coin market plus 11 recent days. It does not prove the
  method fails everywhere, and it certainly does not show that it works.

**What changed in the app:** the strict filter is on by default (toggle at the top of the SMC desk; `--all-setups`
on the command line; `smc.STRICT = False`), filtered setups are listed with the reason, the past is now scored with
the higher-timeframe bias as it was at the time (`smc.bias_series`), and the tested figures are shown in the desk
header and in the Back-test view. Use the desk to read structure and plan levels; paper-trade it before risking money.


## v4.15: ◈ Smart money (SMC) desk: change of character, fair value gaps, liquidity sweeps

**Where:** Dashboard → **◈ Smart money (SMC)**, or `python smc.py PORTAL ETH SOL` (`--tf 4h`, `--tf 15m`,
`--list MAJOR`, `--market psx LUCK`, `--csv file`, `--account 1000`, `--trades`, `--study`).
New modules: `smc.py` (engine, no Streamlit), `smcdesk.py` (the view). Tests: `tests/test_smc.py`,
`tests/test_smcdesk_app.py`.

**What it reads from completed candles** (a swing only counts once the candles on its right have closed, so
nothing repaints and nothing looks ahead; `test_no_look_ahead_on_real_candles` checks this on the bundled coins):

| Mark | Rule |
|---|---|
| Swing high / low | a high (low) with 3 lower highs (higher lows) on each side; labelled HH / HL / LH / LL |
| BOS | a CLOSE beyond the last swing in the direction of the trend |
| **CHoCH** | a CLOSE beyond the last swing against the trend (change of character) |
| Liquidity | resting swing highs (buy-side) and swing lows (sell-side); equal highs / lows are flagged |
| **Liquidity sweep** | a candle trades through a swing low and closes back above it, or closes under it and is reclaimed within 2 candles (mirror for highs) |
| **Fair value gap** | candle 3's low above candle 1's high (bullish) or the mirror; tracked until touched / filled / broken |
| Order block | the last down candle before the move that broke structure (entry zone when there is no gap) |
| Premium / discount | position inside the 50-candle range |

**The setup (spot, long only):** sweep of sell-side liquidity → CHoCH (or BOS) up → the move leaves a bullish FVG.
Entry = LIMIT at the top of the gap. Stop = under the swept low minus 0.25 ATR. T1 = the nearest buy-side liquidity
1R-3R away (else 1.5R): sell half, stop to break-even. T2 = the next liquidity 2R-8R away (else 3R). The limit is
cancelled after 10 candles or when price reaches T1 without it. No trade when the stop is wider than 15% (daily),
10% (4h), 6% (1h), 4% (15m), or when T1 pays less than 3× the round-trip cost.

**Score 0-100, shown part by part:** liquidity sweep 30, change of character 20, displacement 10, entry zone 15,
discount 10, bigger picture 10 (higher-timeframe structure), reward 5. A = 75+, B = 60-74, C = under 60.

**The seven views:** *This coin* (verdict, the four steps, the chart with every mark drawn, the order ladder, size,
score) · *Every coin* (background scan of a list on 1D / 4H / 1H / 15m) · *Small trades* (15m / 1h / 5m with the
4-hour structure as bias) · ***Profit calculator*** (type your capital: every open setup is sized for it on each timeframe after fees, with
the loss at the stop and the profit at target 1 and target 2; it names the timeframe to prefer by setup score, and by
past results only when a timeframe has 20+ past trades; it also ranks every open setup from the scans you have run)
· *Breakouts & targets* (holding / fake-out / about to break, liquidity target and
measured move) · *Back-test* (the replay of these exact rules) · *Guide*.

**Live price:** a strip above the verdict shows the live price (every 5 s on crypto, 10 s on PSX in session) with
its distance to the entry, stop and targets (or to the next break level and the nearest liquidity when there is no
setup), where it comes from and how old it is. The same price is drawn on the chart, on each scan card and in the
calculator. The live price never changes the structure: marks and setups move only when a candle closes.

**Back-test on the bundled real daily candles** (`python smc.py --study`):

| Symbol | Candles | Setups | Not tradable (stop too wide) | Ran away | Filled |
|---|---|---|---|---|---|
| PORTAL | 445 | 5 | 5 | 0 | 0 |
| XAI | 400 | 6 | 1 | 2 | 3 |
| PIXEL | 400 | 4 | 3 | 0 | 1 |

4 closed trades: 3 won, 1 lost, +1.40R average.

**Read it honestly:**
* **4 trades prove nothing.** Not that it works, not that it doesn't. These three coins pump hard, so on daily
  candles most setups had a stop 20-58% away and were refused. SMC setups are mostly a 4-hour and lower game.
* **Intraday was not back-tested here:** no intraday history is bundled and Binance could not be reached where this
  was built. Open *Every coin* on 4-hour, let the scan finish, then open *Back-test*: it adds the replay across
  the whole scanned list, with each symbol's latest 40% of trades shown separately.
* The engine reads price candles with fixed rules. It does not see orders or who is trading. "Smart money" is the
  name of the method, not a claim about what the engine knows.
* Bearish reads (bearish CHoCH, buy-side sweep) are warnings to stand aside or protect a trade. Spot only.


## New in v4.14: the ANL case (PSX trap guards) and the 🪙 Low-price desk

### What went wrong with ANL (replayed on the real PSX candles, `tests/data/ANL_1d.csv`)

| Date | ANL | What v4.13 showed |
|---|---|---|
| normal day | about 190,000 shares (about Rs 1.8 million) | |
| 19 Oct | 8.60 → 9.60 (+Rs 1.00 = upper lock), 3.9 million shares | next day closed 8.98 |
| 23 Nov | high 9.88, close 9.48, 3.9 million shares | back to 9.34 in two days |
| **9 Dec** | **9.05 → 10.05 (+Rs 1.00 = +11.05% = upper lock), 6.4 million shares** | **Swing: "Strong buy". Pro: "20-day breakout ACTIVE, entry 10.05, stop 9.45, T1 10.95"** |
| 10 Dec | open 10.25, high 10.40, close 9.74 | still "Strong buy"; the app's own breakout check already said FAILED |
| 11 Dec | low 9.42, close 9.52 | stop 9.45 hit |
| 15 Dec | 9.39 | still "Buy" |

**Root causes (each one is now a guard in `psxguard.py`, tested in `tests/test_psxguard.py`):**
1. **The lock was not seen.** The app assumed the PSX limit is 10%. It is **max(10%, Rs 1)**: under Rs 10 a share
   moves more than 10% (ANL +11.05%, a Rs 2 share up to 50%). A close AT the lock has buyers queued and no sellers,
   so the candle looks like a perfect breakout and the next open gaps. → **No buy on a lock close.**
2. **33x volume counted as "confirmation".** One buyer pushing a thin share is not demand. → **Spike hangover:** after
   a spike (lock close, or a +6% high that closes +4% on 4x the median volume) no new buy that day or for 10 days
   after it, unless a close is above the spike's high.
3. **No memory.** The same spike had been given back on 19 Oct and 23 Nov. → **Spike-and-fade share:** 2 faded
   spikes in 120 days = no breakout buys.
4. **"Liquid" because of the pump itself.** The gate used the 20-day AVERAGE traded value; the pump day lifted it
   over Rs 5 million. → The gate now also needs the 20-day **MEDIAN of the days before today** ≥ Rs 3 million.
5. **The modules did not talk.** The breakout check said FAILED on 10 Dec while the Swing list said "Strong buy".
   → **Failed breakout** (closed back under the level within 3 days, still under it) = no new buy.

Now, on the same candles: 9, 10, 11, 14 and 15 Dec are all **Wait / No trade** in the Swing engine, the Pro desk,
Top setups, the day planner and the tickets, each with the reasons in plain words. JVDC (the older PSX case) is not
touched (0 trap days). After a spike only dip-buy tools may fire (RSI-2 dip, Bollinger re-entry, RSI divergence;
Pro: mean reversion, reversal); nothing fires on a lock close or a thin share.

Switches: `engine.PSX_TRAPS = "block"` (default) / `"warn"` (reasons only) / `"off"` (v4.13), `pro.PSX_TRAPS`.
Top setups also warns near the REAL lock now ("+10.6% on a Rs 9 share: near the +11.0% upper lock").

### 🪙 Low-price desk (`penny.py`; 🎯 Pro signals → 🪙 Low-price desk; `python penny.py --market psx --min 1 --max 2`)

**A low price is not more profit:** Rs 10,000 in a Rs 2 share that rises 5% earns Rs 500, exactly like Rs 10,000 in
a Rs 200 share. What a low price changes is the risk: one Rs 0.01 step is 0.67% of a Rs 1.50 share (round trip with
fees about 1.7%, vs 0.4% at Rs 150), the daily limit is Rs 1 (50% of a Rs 2 share), and on a lower-lock day a
stop order cannot fill.

The desk gives the SAME tested ticket as 🎫 Trade tickets, but only when all of this holds:
1. the price is inside your band (PSX default Rs 1-20, crypto up to $1; type your own, for example 1 to 2);
2. a NORMAL day trades enough (median; PSX Rs 1 million, crypto $2 million; you can change it);
3. no trap today (PSX: the five guards above; crypto: the pump guard of `guards.py` or a failed breakout).
   After a spike only dip-buys are allowed, at half size;
4. the normal daily move is at least 3x the round-trip cost, and the first target pays at least 3x that cost;
5. the stop is at least 3 price steps away; the order is at most 2% of a normal day's traded value.

Everything else is WAIT or AVOID with the reasons. PSX prices are on the Rs 0.01 grid, whole shares, LIMIT orders
only, never a buy at the lock, and tomorrow's lock prices are printed on every card.

**What the filter did on the 3 bundled coins** (PORTAL, XAI, PIXEL, all under $1; `python penny.py --study`):

| Tickets | Trades | Won % | Avg R | Coins positive |
|---|---|---|---|---|
| All v4.13 tickets | 38 | 61 | +0.09 | 2/3 |
| Blocked by the desk (trend / breakout tool at a trap) | 24 | 46 | −0.16 | 1/3 |
| Kept by the desk | 14 | 86 | +0.53 | 3/3 |
| Desk rule re-simulated candle by candle | 15 | 87 | +0.51 | 3/3 |

**Read it honestly:**
* 15 trades on 3 coins is a small sample, and "dip-buys only after a spike" was chosen after looking at these
  same coins (it matches v4.7.1 / v4.8, but it is not an out-of-sample result). Record the tickets and grade them.
* **PSX was not back-tested**: PSX history could not be downloaded where this was built. The PSX guards are
  verified on ANL (3 spikes, 3 fades) and checked not to disturb JVDC, nothing more. Run
  `python penny.py --market psx --all` and `python backtest.py --market psx --list KMI30` on your computer.
* No rule gives "the best signals". The desk removes the known traps; a penny share can still gap through a stop,
  lock down for days, or be suspended. Size for that.
* Very few PSX shares at Rs 1-2 trade Rs 1 million on a normal day. Expect most scans of that band to say
  "No BUY today". That is the desk working, not a bug.

## New in v4.13: 🎫 Trade tickets, the exact orders for every signal and every open trade

**Where:** 🎯 Pro signals → **🎫 Trade tickets** (opens first), or `python tickets.py PORTAL ETH SOL`
(`--list MAJOR`, `--market psx LUCK`, `--send`, `--record`, `--grade`, `--manage`, `--history`). New module:
`tickets.py`, built on the v4.12 Strategy Lab, so **the ticket you trade is the rule that was back-tested**.

**One ticket per symbol, from its last completed daily candle:**
* **Action:** BUY (score ≥ 65), BUY SMALL (50-64, half size) or WAIT, with the strategy and regime behind it.
* **The orders, in the order you place them:** (1) buy at the next daily open (00:00 UTC = 05:00 PKT on Binance,
  09:30 on PSX) or a limit at the **chase cap** (close + 1 ATR; opens above it = skip); (2) the **stop-loss** price,
  as a real stop order right after the fill, with the money you lose if it's hit; (3) **T1** = +1R: sell 50%, then
  the stop goes to break-even (price given); (4) **T2** for the rest, or the **trail** rule; (5) the **exit level
  for the next close** (for example "if the next daily close is above 0.0165, sell at the following open"); (6) the
  **time-exit date**.
* **Size:** units and money for your account: quarter-Kelly from this strategy's past trades on this symbol (only
  trades already closed), probe size (¼ of your max risk) with under 3 past trades, half for BUY SMALL and again
  on grade B days, never more than your max risk or 25% of the account.
* **Score 0-100, shown part by part:** regime fit 20, BTC grade 20, weekly trend 15, past edge of this strategy on
  this symbol 25, confluence 10, volume 10. A strategy that lost on this symbol before (5+ trades) is never a BUY.
* **Live check:** with a live price, the card says "still inside the entry zone", "MISSED, don't chase" or "under
  the stop, skip".

**🛟 My open trade:** enter symbol, strategy, entry, first stop and date. The SAME rules (`strategylab.walk`)
replay the trade candle by candle and say exactly what to do now: HOLD / RAISE STOP / SELL HALF / SELL AT NEXT OPEN
/ EXIT NOW, the stop price that should be live, whether T1 was already reached, the trail level, the next close
level and the candles left. If you bought mid-candle (away from the open), that candle's earlier high or low is not
counted for you.

**📒 Ticket record:** BUY tickets can be recorded (`mizan_data/tickets.json`) and graded later against the real
candles (MISSED if it opened above the chase cap, OPEN, or CLOSED with its R).

**📱 Daily tickets on your phone:** GitHub workflow `tickets.yml` at 00:07 UTC (off until the variable
`MIZAN_TICKETS` = `on`; DEPLOY.md section 9), or `python tickets.py --list MAJOR --send` on your computer.

**Back-test of the ticket rule itself** (PORTAL, XAI, PIXEL; the score only uses what was known at each signal;
thresholds 65 / 50 were fixed before the test):

| Tickets | Trades | Won % | Avg R | Profit factor | After split: trades / R | Coins positive |
|---|---|---|---|---|---|---|
| All tickets (BUY + BUY SMALL) | 38 | 61 | +0.09 | 1.24 | 18 / +0.22R | 2/3 |
| BUY only (score ≥ 65) | 15 | 60 | +0.27 | 1.64 | 7 / +0.02R | 3/3 |
| BUY SMALL only (50-64) | 23 | 61 | -0.03 | 0.93 | 11 / +0.34R | 2/3 |
| Grade A tickets | 28 | 61 | +0.09 | 1.26 | 10 / +0.10R | 1/3 |
| Grade B tickets | 10 | 60 | +0.08 | 1.19 | 8 / +0.36R | 1/2 |

**Read it honestly:**
* **BUY tickets (score ≥ 65) did best:** +0.27R per trade and positive on all 3 coins. But that is only 15 trades,
  and after the walk-forward split only 7 trades at +0.02R. BUY SMALL tickets about broke even: treat them as
  optional, or paper-trade them.
* Overall the tickets (+0.09R over 38) did **not** beat the plain "regime router on grade A days" from v4.12 (+0.16R
  over 40). The tickets add exact orders, sizing and management, not a proven extra edge. Record your tickets
  and grade them: after 20-30 real tickets you'll know whether the score helps on your coins.
* "Exact" means exact orders from tested rules, not certain outcomes: about 4 in 10 tickets lost in the test.
  Always place the stop.

## New in v4.12: 🧪 Strategy Lab (9 pro strategies + a market-regime router, one honest simulator)

**Where:** 🎯 Pro signals → **🧪 Strategy Lab** (crypto and PSX), or `python strategylab.py PORTAL`
(`--market psx`, `--csv file --bench btc.csv`, `--study`). New module: `strategylab.py`.

Type a symbol and the lab runs **nine well-known strategies** on its daily candles through the **same** simulator
(signal at a close, buy at the next open + slippage, fees both sides, no chasing a gap of more than 1 ATR, stop
first when stop and target touch in one candle, a gap through the stop fills at the open, half at 1R then stop to
break-even, strategy exits taken at the NEXT open, spike-proof ATR stops clamped to 20% crypto / 10% PSX):

| Trend tools (uptrend) | Mean-reversion tools (range) |
|---|---|
| Turtle 20-day breakout (exit under the 10-day low) | Connors RSI-2 dip (the quick-profit rule) |
| TTM squeeze release (Bollinger inside Keltner) | Bollinger re-entry from −2σ (exit at the mean) |
| EMA-20 pullback in a 20 > 50 trend | Bullish RSI divergence, confirmed |
| NR7 contraction breakout (Crabel) | |
| Supertrend flip up | |
| Relative-strength leader (coin/BTC at a 30-day high, BTC rising) | |

**The regime router ("Adaptive")** classes every day as 🟢 TREND UP (above a rising EMA-50, ADX ≥ 18),
🟡 RANGE or 🔴 TREND DOWN, and only lets the right tools fire: trend tools in an uptrend, mean-reversion tools in a
range, and only the RSI-2 dip in a downtrend.

For each strategy you get: trades, won %, average R, profit factor, the account curve at 1% risk, the **walk-forward
check** (first 60% of the candles vs the last 40%, which the first part never saw) and the grade-A result. Verdict:
**EDGE (holds out of sample)**, faded recently, no edge here, or too few trades. Plus:
* **Today**: which strategies fire now (BUY next open / STILL VALID / MOVED: don't chase), with entry, stop, T1/T2,
  the exit rule, and whether it is the right tool for today's regime. A **consensus** line counts how many say BUY
  and how many of those have a tested edge on this symbol.
* **Auto-pick**: the strategy that was best BEFORE the split, judged only AFTER it (if none made money before, it
  says stand aside).
* **Position size**: quarter-Kelly from this symbol's own tested trades, shrunk when there are few
  (n / (n + 15)), halved on grade B days, never above your max risk. A losing record gives size 0.

**Result on the bundled real data** (PORTAL, XAI, PIXEL: 14 months, all three fell 49-80%):

| Strategy | Trades | Won % | Avg R | PF | After split: trades / R | Grade A: trades / R | Grade B: trades / R | Coins positive |
|---|---|---|---|---|---|---|---|---|
| Turtle breakout (20-day high) | 13 | 54 | +0.32 | 1.66 | 5 / -0.21 | 9 / +0.05 | 4 / +0.91 | 2/3 |
| TTM squeeze release | 8 | 75 | +0.45 | 2.68 | 4 / +0.12 | 6 / +0.71 | 2 / -0.31 | 2/3 |
| EMA-20 pullback in an uptrend | 22 | 50 | -0.18 | 0.66 | 12 / +0.20 | 15 / +0.03 | 7 / -0.61 | 0/3 |
| NR7 contraction breakout | 11 | 36 | -0.27 | 0.60 | 7 / -0.44 | 10 / -0.19 | 1 / -1.05 | 0/3 |
| Supertrend flip up | 13 | 54 | -0.14 | 0.70 | 6 / -0.05 | 8 / -0.46 | 5 / +0.37 | 1/3 |
| Relative strength leader | 6 | 33 | -0.21 | 0.70 | 2 / -0.28 | 6 / -0.21 | 0 / – | 1/2 |
| Connors RSI-2 dip | 78 | 56 | +0.01 | 1.06 | 30 / +0.18 | 21 / +0.12 | 57 / -0.03 | 1/3 |
| Bollinger re-entry (-2 sigma) | 30 | 37 | -0.21 | 0.54 | 13 / +0.07 | 3 / -0.19 | 27 / -0.21 | 0/3 |
| Bullish RSI divergence | 11 | 64 | +0.44 | 2.35 | 4 / +0.61 | 6 / +0.48 | 5 / +0.39 | 2/3 |
| Adaptive (regime router) | 106 | 56 | -0.01 | 0.97 | 43 / +0.15 | 40 / +0.16 | 66 / -0.11 | 1/3 |
| **Adaptive, grade A days only** | 40 | 68 | +0.16 | 1.61 | 12 / +0.32 | 40 / +0.16 | 0 / – | 3/3 |

* Alone, almost nothing beats costs in falling coins. **The regime router on grade A days** (BTC above its 20-day
  average, the v4.9 / v4.11 filter) is the one result that is positive on all 3 coins and after the split:
  **40 trades, won 68%, +0.16R (+2.6%) per trade**. The same router on grade B days lost (−0.11R over 66).
* This is the third time the BTC filter separates winners from losers (quick-profit dips v4.9, swing BUYs v4.11,
  now the lab). Treat grade B as "half size or skip".
* Limits: 3 coins, mostly falling markets, small samples (the squeeze and divergence numbers rest on 8-11 trades).
  The strategy settings are textbook defaults, not tuned, but the "grade A router" conclusion was read off the
  same three coins, so confirm it in the signal journal before trusting it with size. PSX: JVDC has only 61 candles
  in the bundled data (the lab needs 75); run it on your own PSX history.

Also in v4.12: `Timestamp.utcnow()` (removed in pandas 4) replaced; Plotly `use_container_width` (deprecated in
Streamlit) replaced; unused imports removed; `tests/test_live_setups.py` no longer fails when run after
`test_dashboard.py` under pytest (it reloads `data` first). New tests: `tests/test_strategylab.py` (no look-ahead,
stop-first, gap fills, next-open exits, random walks have no edge, Kelly sizing, the study result above, CLI) and
the Strategy Lab is now part of `tests/test_prodesk_app.py` (PSX and crypto).

## New in v4.11: full re-check (nothing missing) and a back-test of every BUY signal

**Nothing is missing.** Day by day on PORTAL, XAI, PIXEL (crypto, 14 months) and JVDC (PSX, 3 months), every BUY
of the original v4.6 is also a BUY in v4.11, on the same days (81 of 81, 0 missing, 0 extra). Only the stops are
tighter (PORTAL average −40% → −21%, worst −70% → −36%).

**Back-test of all those BUY signals** (buy at the next open, half at T1, stop to entry, rest at T2, time stop,
costs; % of the trade):

| | Signals | Won | Avg per trade |
|---|---|---|---|
| Original v4.6 plans | 66 | 36% | −7.7% |
| v4.10 (tighter stop) | 71 | 38% | −4.0% |
| **v4.11: T1 at 1R, T2 at 2R** (was 1.5R / 3R) | 77 | **52%** | −1.4% |
| **v4.11 grade A** (crypto: BTC above its 20-day average; PSX all) | 43 | **65%** | **+0.8%** |
| v4.11 grade B (BTC below it) | 34 | 35% | −4.1% |
| Only brand-new signals (first day) | 21 | 29% | −6.8% |

So crypto BUYs now carry **Grade A** (ranked first in its group) or **Grade B** ("half size" warning). New signals
stay first as asked, but the test found first-day signals did NOT win more: treat NEW as information, not quality.
Limits: 4 coins, mostly falling markets, JVDC only 3 months of data; XAI lost on every signal whatever the rule.
`engine.SWING_T1_R, SWING_T2_R = 1.5, 3.0` gives back the v4.6 targets.


## New in v4.10: no signal is removed; new ones first, older ones next, "already moved" last

"Top setups now" shows three groups, up to 5 cards each, so nothing the bot rates as a BUY is pushed out:
1. **🆕 New signals** (started on the last 1-2 daily candles)
2. **Older signals, still valid** (for example JVDC on PSX, a BUY in its buy zone since late November)
3. **Already moved** (up 2+ daily ATRs since the signal started): still shown, at the bottom, with "late entry:
   use a smaller size or wait for a pullback". The bot's own quality score is kept (no penalty).
Inside each group the order is the same as v4.6 (live status, then quality). The radar's full list uses the same
order; the **New** button and the "Show 'already moved'" switch still filter.

## New in v4.9.2: new signals first, late ones out of the main list

A Swing BUY stays "BUY" for as long as the score stays high, often days or weeks, so coins that had already run
(top performers) kept filling Top setups. Now every plan shows its **age** and **how far price moved since the
signal started**:
* **NEW** (started on the last completed candle or the one before) is labelled; a **New** button shows only these.
* **ALREADY MOVED** (up 2+ daily ATRs since the signal started) leaves the main list and goes to an
  "Already moved, don't chase" list. Toggle "Show 'already moved'" in the radar's full list to see them anyway.
* Cards say "NEW today" or "BUY for 6 days, +18% since".
For coins BEFORE they move, use the Pre-move watchlist (premove.py) and the Quick tab (dips).
Note: BACKTEST.md found that skipping stretched breakouts did not raise the trend system's profit (v4.6, V7), so
this is about a better entry price for you, not a proven profit filter.


## New in v4.9.1: no coin is hidden any more; Quick plans only in the Quick tab

v4.7-v4.9 hid many coins (for example SHELL, JOE, INIT, EDEN): while BTC was below its trend every crypto BUY was
blocked, pump coins were blocked, and swing stops over 15% became NO TRADE. Now (default `GUARD_MODE = "warn"` in
engine.py and setups.py, `pro.PUMP_GUARD = False`) every coin is listed as in v4.6, with warnings instead:
"BTC is falling: use half size", "Pump coin: sell into strength", "stop X% away: use a small size". The
spike-proof stop (no more −65% stops) stays. Set `GUARD_MODE = "block"` to get the strict v4.7 behaviour back.
Top setups "All" and "Ready now" show Swing, Pro and Day plans; Quick-profit plans appear only under **Quick**.
Note: a PRO BUY on the Pro signals desk still needs BTC RISK-ON, as it always has since v4.5.


## New in v4.9: A / B grades for quick-profit dips (the BTC market filter), after testing 15 pro techniques

Tested on 3 coins ($40 trades, fees, slippage, $5 stop): PORTAL, XAI and PIXEL (PIXEL never used to choose
anything). All three fell 49-80% over the test, which is the hardest case for dip-buying.

| Technique | Trades | Won | Total $ | Kept? |
|---|---|---|---|---|
| Old v4.7.1: buy any day | 317 | 42% | −33 | no |
| v4.8 RSI-2 dip (Connors) | 102 | 55% | +26 (lost −13 on PIXEL) | yes, base rule |
| **Dip + BTC above its 20-day average (grade A)** | 23 | **70%** | **+30, positive on all 3 coins** | **yes: full size** |
| Dip + BTC below it (grade B) | 79 | ~50% | −5, lost on 2 of 3 coins | half size / skip |
| Targets sized to each coin's daily move (ATR) | 102 | 56% | +32 | no (too small a gain) |
| IBS (close near the day's low) | 184 | 55% | +29 (lost on XAI) | no |
| Bollinger lower band | 30 | 57% | −11 | no |
| Connors classic 5-day exit | 87 | 55% | −5 | no |
| Hammer / engulfing on the dip day | 10 | 60% | −4 | no (too rare) |
| Bullish candle after the dip | 63 | 44% | −37 | no |
| Wait for a close above the dip day's high | 41 | 56% | +9 | no (fewer, smaller wins) |
| Stop under the dip day's low | 120 | 33% | −9 | no |
| Coin above its 100-day average | 16 | 56% | +16 | too few trades to judge |

The Quick-profit card and Top setups now say **BUY NOW (grade A, full size)** or **BUY SMALL (grade B, half size,
skipping is fine)**, with this coin's own A and B history. 23 grade-A trades is still a small sample: watch the journal.


## New in v4.8: Quick profit buys only after a SHARP DIP (why v4.7.1 only broke even, and the fix)

**What was wrong:** v4.7.1 bought on ANY day. In 100 PORTAL trades, 54 reached no target in 3 days and drifted out
at a small loss, and buys the day after a +10% candle won only 14%.
**The pro fix (Larry Connors' RSI-2 method, adapted):** buy only after a sharp dip (a daily close with RSI-2 under 10,
not after a +10% day), and also sell when a daily close is back above the 5-day average while in profit (the bounce).
Your $ targets (+$5 half / +$10 rest), the −$5 stop and the 3-day limit stay. The card shows the **dip level**: the
close that would trigger the next buy.

| $40 trades, fees + slippage | PORTAL (444 days) | XAI (400 days, never used to choose) | both |
|---|---|---|---|
| v4.7.1 buy any day | 120 trades, won 46%, +$19 | 98 trades, won 41%, −$22 | 218, won 44%, −$3 |
| **v4.8 dip rule** | 34 trades, **won 65%, +$38** | 33 trades, **won 55%, +$1** | 67, **won 60%, +$38** |

Over the same days, holding the coin lost 49% (PORTAL) and 77% (XAI). Fewer trades (about 1 every 2 weeks per coin),
so scan many pump coins. RSI-2 levels 5-20 all tested fine (20 = more trades: 110 trades, won 56%); 30 was worse.
Trend filters (above the 20/50-day average) and "after a red day" were tested and made it WORSE on these coins.


## New in v4.7.1: QUICK-PROFIT MODE for pump coins (instead of blocking them)

Pump coins (PORTAL and the like) are no longer dropped. They get a quick-profit plan (`quickprofit.py`) in place of
the swing plan: buy on a dip, **sell half at +$5, the rest at +$10 on a $40 trade** (or +$15 / +$20, or your own
numbers), stop at −$5, out after 3 days, then **buy again** on the next dip. The plan is replayed on the coin's own
last year (TP1 / TP2 / stop rates, average $ per trade) so you see if it paid. Where:
* **Top setups now**: pump coins show as planner **Quick**, with the buy-the-dip price, TP1, TP2 and stop.
* **🎯 Pro signals → 💰 Quick profit**: type a coin, pick the goal, tick "I'm in this trade": it says
  BUY NOW / WAIT FOR DIP / HOLD / SELL HALF / SELL ALL / EXIT / TIME EXIT / WAIT (breaking down), and can set an alert.
* **Phone alerts**: `python quickprofit.py PORTAL --size 40 --goal 5 10 --max-loss 5 --send --every 300`
  (add `--entry 0.0171` once you bought, `--half` after selling half).
On PORTAL this plan bought on 9 Dec and banked +$7.50 on $40 before the 13 Dec drop; over the whole last year the
$5/$10 plan about broke even on PORTAL (+$13 for the $15/$20 dip plan): the exits protect you, they don't print money.


## New in v4.7: risk guards after the PORTAL/USDT loss (read GUARDS.md)

Replayed on the real PORTAL candles: on 8-12 Dec 2026 the Swing planner said BUY with a −65% stop and a +97% T1,
in a BTC risk-off market, right after a +231% pump-and-dump. T1 could never be reached; on 13 Dec the score fell
and the card silently vanished. Now (`guards.py`, `lifecycle.py`):

* **Pump guard**: no new buys for 20 days after a +40% pump day (unless the pump high is reclaimed), while the ATR
  is still inflated by a spike, or on coins that pump and dump repeatedly. Calm coins: blocked < 0.2% of days.
* **Stop cap**: Swing stops sized on a spike-proof ATR; more than 15% (crypto) / 10% (PSX) away = NO TRADE.
* **Crypto risk-off**: BTC below its trend now blocks Swing and Day BUYs too (the Pro desk already did).
* **Signals don't vanish silently**: Top setups now lists what left the list in the last 7 days and why
  (STOP HIT / TARGET 1 HIT / PLAN CANCELLED / OUT-RANKED) with what to do.
* Switches to compare with v4.6: `engine.GUARDS`, `pro.PUMP_GUARD`, `setups.GUARDS`, `backtest.py --no-guards`.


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
