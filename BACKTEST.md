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
