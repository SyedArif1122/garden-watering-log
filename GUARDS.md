# v4.14: the ANL case (PSX), and the guards it led to

Full replay, root causes and the five guards: README.md ("New in v4.14") and `psxguard.py`. In short: a close at the
upper lock (the PSX limit is max(10%, Rs 1), so +11.05% on a Rs 9.05 share) on 33x the normal volume was scored
"Strong buy" / "breakout ACTIVE"; it opened higher the next day and faded, for the third time in eight weeks.

| Guard (`psxguard.py`) | Rule | ANL 9 Dec |
|---|---|---|
| Lock close | close within 3 ticks of prev close + max(10%, Rs 1) | blocked |
| Spike hangover | 10 candles after a spike, unless a close is above the spike's high | blocked 10-15 Dec |
| Spike-and-fade share | 2+ spikes in 120 candles that gave back half within 3 candles | blocked (19 Oct, 23 Nov) |
| Failed breakout | closed back under the level within 3 candles, still under it | blocked from 10 Dec |
| Thin on a normal day | 20-day MEDIAN traded value before today under Rs 3 million | blocked (about Rs 2 million) |

Tests: `python -m pytest tests/test_psxguard.py tests/test_penny.py`.

# v4.7: the PORTAL/USDT case, and the guards it led to

## What really happened (replayed on Binance daily candles, `tests/data/PORTAL_1d.csv`)

| Date (UTC) | PORTAL close | What v4.6 showed |
|---|---|---|
| 27 Nov | 0.04128 (+231% in a day, high 0.0437) | Pro setups fired on the pump candle itself (blocked only by BTC risk-off) |
| 28 Nov | 0.01493 (wick to 0.0562, −64%) | ATR jumps from ~7% of the price to ~40% |
| 4 Dec | 0.00830 (low 0.0072) | |
| 8 Dec | 0.01705 (+48%) | **Swing BUY, grade B**: stop 0.00605 (**−65%**), T1 0.03356 (**+97%**) |
| 9-12 Dec | 0.0177-0.0190 (best high 0.02408 = +41%) | still BUY; T1 never reachable |
| 13 Dec | 0.01421 (−24%) | score falls to "Exit / avoid" → the BUY **vanishes** from Top setups now |

BTC over the same days: 86,600 (Sept) → 43,000 (4 Dec), RISK-OFF the whole time. The Pro desk (trend system)
correctly said NO TRADE, but the Swing and Day planners feeding "Top setups now" had no market gate for BUY.

### Root causes
1. **One pump candle poisoned the ATR.** Stops are 2-3 ATR and T1 is 1.5 × risk, so every plan for weeks had a
   −65% stop and a +100% target. That is why T1 was "not hit": it was never realistic.
2. **No market gate on the Swing / Day planners for crypto.** BTC down ~45% only blocked "Strong buy", not "Buy".
3. **No pump-and-dump filter.** PORTAL had 9 pump days in 8 months (Apr, May-Jun, Aug ×3, Nov ×2, Dec), each
   given back within days.
4. **No stop sanity.** Pro plans even produced a stop below zero (−0.0002) on 29 Nov.
5. **Silent removal.** The list is rebuilt on every refresh; a plan that stops qualifying just disappears with no
   "exit" message.

## v4.9: dips graded A (BTC above its 20-day average, full size) / B (half size); 15 techniques tested, see README

## v4.8: quick-profit mode buys only after a sharp dip (see README and quickprofit.py)

## v4.7.1: pump coins get QUICK-PROFIT MODE instead of being blocked
The pump guard below no longer hides a coin. It switches it from the swing/pro/day plans (whose stop and target
are meaningless after a spike) to `quickprofit.py`: dip buy, half at +$g1, rest at +$g2, stop −$max, 3 days max,
then buy again on the next dip. See the README. Replay on PORTAL (365 days, $40, worst-case fills):

| Plan | Trades | TP1 hit | TP2 hit | Stop | Avg $ / trade | Total $ |
|---|---|---|---|---|---|---|
| +$5 / +$10, stop −$5, buy at market (v4.7.1) | 65 | 29% | 15% | 25% | ≈ 0.00 | ≈ 0 |
| v4.8 dip rule (RSI-2 < 10, bounce exit) | 17 | 24% | 12% | 6% | +1.55 | +26 |
| +$15 / +$20, stop −$10, buy a 0.5-ATR dip | 37 | 11% | 8% | 11% | +0.35 | +13 |

## The guards (`guards.py`, all on by default, switch: `engine.GUARDS`, `pro.PUMP_GUARD`, `setups.GUARDS`)

| Guard | Rule | Effect on PORTAL 8-12 Dec |
|---|---|---|
| Pump hangover | pump day = high ≥ +40% over the previous close (or range ≥ 4× normal with a +20% high); no new buys for 20 days unless a close reclaims the pump's high; never on the pump day itself | blocked |
| Polluted ATR | ATR > 1.5 × robust ATR (true ranges capped at 3× their 20-day median) | blocked |
| Pump-prone coin | 3+ pumps in 180 days that each gave back half the spike within 10 days | blocked (90% of PORTAL's days) |
| Stop cap (Swing) | stop more than 15% (crypto) / 10% (PSX) away = NO TRADE; stop now sized on the robust ATR | stop −20% → NO TRADE |
| Crypto risk-off | BTC below its trend reference blocks Swing and Day BUYs (Pro desk already needed RISK-ON) | blocked |
| Lifecycle (`lifecycle.py`) | a plan that leaves Top setups is listed for 7 days with STOP HIT / TARGET 1 HIT / PLAN CANCELLED / OUT-RANKED and what to do | 13 Dec: "PLAN CANCELLED: signal now Exit / avoid (−17% from entry). Exit or tighten the stop." |

On random-walk coins with 2-6% daily moves the pump guard blocks under 0.2% of days, so normal coins are not
affected. PSX can't trigger the pump rules (10% daily limit).

## Also fixed: the live track record hid gap-down losses
`journal.py` graded every Pro signal as a buy-stop (filled only if price traded back up to the entry). The
breakout / 50-day-high / mean-reversion setups really buy at the next OPEN (that is how the back-test trades them),
so a gap down that never came back was recorded as "not filled" instead of the loss it was. They now fill at the
next open, like the back-test. Expect the live hit rate in the journal to look a little worse, and more honest.

## What was NOT re-tested here (no Binance access from the build sandbox)
The 10-coin walk-forward in BACKTEST.md was not re-run with the guards. On those large coins +40% days are rare,
so little should change, but check it on your computer and keep what wins on the TRAINING years:

```
python backtest.py --market crypto --list MAJOR --years 8               # v4.7 (guards on)
python backtest.py --market crypto --list MAJOR --years 8 --no-guards   # v4.6 behaviour
python backtest.py --market crypto --list MOVERS --max 40 --years 3     # small coins: where the guard matters
python backtest.py --market crypto --list MOVERS --max 40 --years 3 --no-guards
```

Tests: `python -m pytest tests/test_guards.py` (real PORTAL replay: no BUY from any planner on 8-12 Dec, the old
BUY returns with the switch off, no look-ahead, calm coins not blocked, lifecycle reasons).
