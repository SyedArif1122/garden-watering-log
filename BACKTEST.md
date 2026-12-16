# v4.19: one answer per coin (`verdict.py`), measured on the bundled daily candles

Walk-forward over every day from candle 80 of PORTAL, XAI, PIXEL (1,008 days; ANL and JVDC are too short). Each day
uses only candles completed by that day. Forward move = next open to the close 5 / 10 days later, no costs.

| Answer | Days | 5-day average | 5-day up | 10-day average | 10-day up |
|---|---|---|---|---|---|
| AVOID (daily trend down) | 868 | +1.4% | 38.8% | +0.9% | 37.5% |
| WAIT | 121 | -6.0% | 28.9% | -6.8% | 28.1% |
| BUY (dashboard signal, trend up or mixed) | 14 | -15.9% | 21.4% | -19.7% | 14.3% |
| MANAGE (filled SMC trade) | 5 | -0.6% | 20.0% | -7.1% | 0.0% |
| BUY PULL-BACK (SMC limit) | 0 | | | | |

Daily trend: DOWN 868 days, MIXED 12, UP 128.

Buy days of each planner before the gate, split by trend (5-day average move / share up):

| Planner | Not in a downtrend | In a downtrend |
|---|---|---|
| Dashboard swing | 53 days, -8.1% / 36% | 1 day, -15.0% / 0% |
| Pro desk verdict BUY | 72 days, -6.2% / 36% | 28 days, -2.2% / 32% |
| Pro best setup ACTIVE | 37 days, -7.6% / 35% | 21 days, -1.2% / 29% |
| Day-trade plan | 84 days, -4.9% / 41% | 34 days, -1.5% / 32% |

* Every planner's buy days lost on average on these coins, inside and outside a downtrend. Removing the downtrend
  signals lowers the share of losing days a little and does not turn the average positive.
* The sample is three small coins that fell 60-90% during the period, with the buy days bunched around a few pumps.
  It cannot tell whether the gate helps on large coins; no such history could be downloaded where this was built.
* What is verified is consistency: no buy answer in a downtrend, and no SMC buy while the dashboard says avoid
  (`tests/test_verdict.py`).

---

# v4.18: SMC trend agreement, and the locked swing plan (`python smc.py --research FOLDER`)

Same data, costs and time split as the v4.16 test below (12 pairs of real 5-minute candles, resampled to 15m and 1h;
0.1% fee per side, 0.2% slippage on stops; rules compared on the first 60%, the later 40% is the check).

| Rules | Part | Trades | Won % | Avg R | Profit factor | Total R |
|---|---|---|---|---|---|---|
| v4.15 (every setup) | first 60% | 215 | 30.7 | -0.38 | 0.51 | -80.8 |
| v4.15 (every setup) | later 40% | 141 | 32.6 | -0.33 | 0.55 | -46.4 |
| v4.16 strict filter | first 60% | 55 | 34.5 | -0.27 | 0.61 | -14.7 |
| v4.16 strict filter | later 40% | 16 | 37.5 | -0.21 | 0.68 | -3.4 |
| v4.18 trend agreement | first 60% | 17 | 41.2 | -0.01 | 0.99 | -0.1 |
| v4.18 trend agreement | later 40% | 9 | 44.4 | -0.07 | 0.86 | -0.7 |

v4.18 by timeframe (whole history): 5m 13 trades, 53.8% won, +0.29R; 15m 12 trades, 33.3%, -0.29R; 1h 1 trade, lost.

Variants tried on the first 60% before choosing (strict = v4.16 filter):

| Variant | First 60%: trades / avg R | Later 40%: trades / avg R |
|---|---|---|
| swing structure up only | 142 / -0.37 | 98 / -0.33 |
| strict + swing structure up | 31 / -0.21 | 9 / -0.07 |
| strict + bigger picture UP | 32 / -0.05 | 16 / -0.21 |
| **strict + bigger picture UP + swing structure up (adopted)** | 17 / -0.01 | 9 / -0.07 |
| bigger picture UP + swing structure up, no premium rule | 55 / -0.22 | 43 / -0.40 |

* Nothing here is profitable. The adopted rule loses least and is the one that follows from the complaint it answers
  (no long setups against the trend). On 26 trades the difference from zero, in either direction, is noise.
* Bundled daily candles (`python smc.py --study`): 4 closed trades with the strict filter off (3 won, +1.40R average),
  3 with it on (2 won, +0.97R). The trade it removed (XAI, 2 Jan) was a winner bought while the 50-day trend was
  falling. Far too few trades to judge the daily rule.
* Swing plan lock: checked on the five bundled daily series and 12 synthetic ones. The levels never change inside
  one signal, a closed signal never reopens, and `lock=False` reproduces the old sliding plan exactly.

---

# v4.13: Trade-ticket back-test (`python tickets.py --history`)

Same candles and simulator as the v4.12 study below. At every completed close, the best-scoring routed strategy
becomes a ticket if it scores 50+ (BUY 65+); the score uses only trades closed before that day. One position at a
time per coin. R is per trade, unsized.

| Tickets | Trades | Won % | Avg R | Profit factor | After split: trades / R | Coins positive |
|---|---|---|---|---|---|---|
| All tickets (BUY + BUY SMALL) | 38 | 61 | +0.09 | 1.24 | 18 / +0.22R | 2/3 |
| BUY only (score ≥ 65) | 15 | 60 | +0.27 | 1.64 | 7 / +0.02R | 3/3 |
| BUY SMALL only (50-64) | 23 | 61 | -0.03 | 0.93 | 11 / +0.34R | 2/3 |
| Grade A tickets | 28 | 61 | +0.09 | 1.26 | 10 / +0.10R | 1/3 |
| Grade B tickets | 10 | 60 | +0.08 | 1.19 | 8 / +0.36R | 1/2 |

BUY (65+) was positive on all 3 coins but rests on 15 trades (7 after the split, +0.02R). The ticket rule overall
did not beat "regime router on grade A days" (+0.16R, 40 trades). Checked in `tests/test_tickets.py`.

---

# v4.12: Strategy Lab study (9 strategies + regime router) on the bundled real candles

`python strategylab.py --study` (re-runs in a few seconds; checked by `tests/test_strategylab.py`).

* **Data:** real Binance daily candles in `tests/data`: PORTAL (Sep 2025 - Dec 2026), XAI and PIXEL (Nov 2025 - Dec
  2026); BTC daily closes for the grade. The first 55 candles are warm-up.
* **Rules:** one position at a time per strategy per coin; signal on a completed close, fill at the next open +
  0.2% slippage, 0.1% fee per side; skip if the open gaps more than 1 ATR above the signal close; stop from the
  spike-proof ATR (or the strategy's structure), clamped to 20%; stop checked before targets in the same candle; a
  gap through the stop fills at the open; half sold at 1R then the stop goes to entry + fees; close-based exits
  filled at the next open; time limit per strategy. R = trade return / initial risk.
* **Walk-forward:** "after split" = signals in the last 40% of each coin's candles. Strategy settings are
  textbook defaults chosen before the test; nothing was tuned on these results.
* **Grade:** A = BTC closed above its 20-day average on the signal day, B = below.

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

**Read:** in three falling coins, single strategies mostly lose after costs; the trend tools rarely fire. The
regime router taken only on grade A days is the one line positive on every coin and after the split. Small samples:
treat the 6-13 trade lines as anecdotes. The grade-A conclusion was read off these same coins: confirm it live.

---

# Back-test report (v4.5, v4.6): realistic, walk-forward, on REAL Binance data

## What was tested
* **Data:** real Binance spot candles for the 10 biggest coins (BTC, ETH, BNB, SOL, XRP, ADA, DOGE, AVAX, DOT,
  LINK): daily 2017-2026 and hourly 2022-2026 (up to 11 Dec 2026).
* **Account:** 10,000 USDT, 1% of equity risked per trade, max 25% of equity per position, max 5 open
  positions, one per coin, no leverage, marked to market daily.
* **Costs:** 0.1% fee per side; slippage on every stop-type fill (3% of the daily ATR, 0.03%-0.5%); target
  limit orders fill only if price trades through them; buy-stop entries valid 2 days.
* **No hindsight:** every gate, every statistic and every target is computed only from what was known on that
  day (tested in `tests/test_backtest.py`: scrambling prices after a date changes no earlier decision).
* **Hourly candles** decide whether the stop or the target came first inside a day (2022+). Result: the app's
  daily "stop first" assumption differs from the hourly truth by only ~0.005R per trade.
* **Train / test:** rules were compared and chosen on 2018-2023 only. 2024-2026 was looked at once, after the
  choice was fixed.

## Results
| Strategy | Period | Trades | Win % | Avg R | Profit factor | Total % | Per year % | Worst drop % | Sharpe |
|---|---|---|---|---|---|---|---|---|---|
| v4.5 app: PRO BUY, trend system, trend-ride exit | TRAIN | 190 | 44.21 | 0.79 | 2.74 | 316.27 | 25.09 | -28.82 | 1.44 |
| v4.5 app: PRO BUY, trend system, trend-ride exit | TEST | 123 | 34.15 | 0.11 | 1.19 | 9.45 | 3.12 | -20.8 | 0.27 |
| v4.4 app: PRO BUY, 7 gates, protect-profit exit | TRAIN | 129 | 57.36 | 0.43 | 2.33 | 75.16 | 9.2 | -8.35 | 1.02 |
| v4.4 app: PRO BUY, 7 gates, protect-profit exit | TEST | 69 | 42.03 | -0.1 | 0.79 | -5.24 | -1.81 | -14.23 | -0.21 |
| v4.3 app: PRO BUY, 7 gates, fixed 1.5R target | TRAIN | 164 | 54.27 | 0.36 | 2.07 | 87.53 | 10.37 | -8.99 | 1.07 |
| v4.3 app: PRO BUY, 7 gates, fixed 1.5R target | TEST | 86 | 44.19 | -0.06 | 0.88 | -5.03 | -1.74 | -19.09 | -0.17 |
| Every setup signal, fixed 1.5R target | TRAIN | 770 | 52.08 | 0.18 | 1.5 | 318.44 | 25.19 | -33.92 | 1.23 |
| Every setup signal, fixed 1.5R target | TEST | 445 | 43.6 | -0.03 | 0.94 | -7.41 | -2.58 | -27.25 | -0.02 |
| Buy & hold all 10 (equal weight) | TRAIN | 0 |  |  |  | 3034.29 | 71.73 | -88.1 | 1.05 |
| Buy & hold all 10 (equal weight) | TEST | 0 |  |  |  | -37.67 | -14.84 | -75.13 | 0.06 |

## What was found (training years only), and changed
1. **Mean reversion lost money** even in training (and most in testing) → never a buy in the crypto system.
2. **Fixed targets cut the big trends short.** Crypto profits come from a few large moves. A trailing exit
   ("trend ride": break-even after +1.5R, then 3 ATR under the highest close, max 60 days) more than doubled the
   average result per trade in training. The v4.4 "sell half at a realistic T1 + profit lock" exit did WORSE on
   real data than even the old fixed target.
3. **A classic trend-following entry** (close above the 50-day high, above the long average) was added: the most
   robust single setup, profitable in training and testing.
4. **Risk-on only** (BTC above a rising 50-day average): trades in risk-off markets lost money.
5. **The extra gates hurt.** "Tested edge", "holds out of sample", "trends agree", "payoff" rest on too few cases
   per coin; as hard gates they made out-of-sample results worse. They are now shown as information only.
6. **Robustness:** with trailing distance 2.5 / 3 / 3.5 ATR and max hold 40 / 60 / 90 days, both trend versions
   stayed profitable in training AND testing. Requiring trends to agree was tried and rejected (worse in training).


## v4.6: fake breakouts and win rate

**Question:** can fake breakouts be filtered out, and the win rate raised, without losing profit?
Same data, same account, same rule: chosen on 2018-2023, then checked once on 2024-2026.

| Variant | Win % train | Win % test | Avg R train | Avg R test | Per year train | Per year test | Worst drop test |
|---|---|---|---|---|---|---|---|
| V0 v4.5 as is | 44.2 | 34.1 | +0.79 | +0.11 | +25.1% | +3.1% | -20.8% |
| V1 + breakout quality filter | 42.2 | 33.9 | +0.72 | +0.06 | +22.4% | +1.4% | -22.2% |
| V2 + confirmation entry | 44.0 | 34.2 | +0.75 | +0.08 | +22.6% | +2.2% | -19.4% |
| V3 + failed-breakout exit (3 days) | 41.1 | 33.9 | +0.73 | +0.13 | +24.5% | +4.3% | -20.6% |
| V4 quality + confirm + failed exit | 41.5 | 34.2 | +0.72 | +0.07 | +21.9% | +1.6% | -22.3% |
| V5 + sell 1/3 at +2R | 45.5 | 36.6 | +0.64 | +0.08 | +20.5% | +2.1% | -20.2% |
| V6 V4 + sell 1/3 at +2R | 42.9 | 36.8 | +0.58 | +0.05 | +17.6% | +1.0% | -20.1% |
| V7 don't chase (skip > 3 ATR stretched breakouts) | 42.7 | 31.6 | +0.76 | +0.08 | +22.2% | +1.6% | -22.9% |

**Verdict: none beat v4.5 as is,** in the training years (where the choice was made) or as a whole. Each defence
removed some losing breakouts and about as many winners. Selling a third at +2R raised the win rate a little
(44% → 45.5% in training) but cut yearly profit by a fifth. The rules stay as in v4.5.

**What the 572 real breakout trades show** (breakout + 50-day setups, all years, hourly-resolved):

| | Trades | Win % | Avg R |
|---|---|---|---|
| Closed back below the level within 3 days (fake-out sign) | 180 | 16 | −0.32 |
| Level held for 3 days | 392 | 55 | +1.03 |
| Breakout close > 3 ATR above the 21-day average (stretched) | 190 | 43 | +0.34 |
| Not stretched | 382 | 43 | +0.74 |
| Strong close (top 30% of the day's range) | 449 | 42 | +0.39 |
| Middle close | 110 | 47 | +1.43 |

The fake-out sign is very informative AFTER it happens, but exiting on it didn't pay overall: about 1 in 6 of those
trades recovered (6% made more than +2R), which paid for the saved losses. The textbook "quality" checks (strong
close, big margin, high volume) didn't pick better breakouts on this data.

**Why the win rate stays ~35-45%:** the profits come from a few big trends. Every way to win more often that was
tested (earlier targets, partial profit, stricter entries) gave up more in the big trends than it saved. A higher
win rate with less money is not an improvement.

**PSX was not in this data.** Penny and low-float PSX stocks may fake out more often. Test the switches on PSX
yourself and keep what wins on YOUR market's training years:
```
python backtest.py --market psx --list KMI30 --years 8                    # baseline
python backtest.py --market psx --list KMI30 --years 8 --fail-exit 3      # failed-breakout exit
python backtest.py --market psx --list KMI30 --years 8 --confirm --quality --no-chase 3 --partial 2
```
(The switches apply to the trend-system rows of the results.)

## Honest limits
* Year by year, the trend system lost little in bad years (2022: −4% vs −70% buy & hold; 2026: −2% vs −50%) but
  trailed far behind in boom years (2024: +8% vs +100%). Over 2019-2026 buy & hold of these 10 coins ends far
  ahead, but that is flattered by survivorship: they are TODAY's top coins, picked with hindsight.
* Expect about 35-45% winning trades; profits come from a few large winners. Long losing streaks are normal.
* Only 10 large coins. Small / low-priced coins (like PORTAL), bStocks, gold and PSX were NOT tested here (no data
  reachable). Run the same test on them yourself before trusting the signals there:

```
python backtest.py --market crypto --list BINANCE_ALL --max 60 --years 5
python backtest.py --market crypto --list MOVERS --max 40 --years 3
python backtest.py --market psx --list KMI30 --years 8
python backtest.py --folder my_csvs --bench BTC          # your own files: SYMBOL_1d.csv (+ SYMBOL_1h.csv)
```
* Past results don't guarantee future ones. 2024-2026 is one period; a different market can behave differently.
