# Testing report: v4.13 Trade tickets (15 Dec 2026)

| Test | Result |
|---|---|
| `tests/test_tickets.py` (new, 8 tests): ticket numbers consistent (stop < close < chase cap, risk and position caps, parts add up to the score), the score is identical with the future cut off, open-trade advice replays 30+ lab trades to exactly the lab's result, a mid-candle entry gets no credit for that candle's earlier high, bad inputs, the README back-test result, record / grade round trip, CLI | PASS |
| `tests/test_strategylab.py` after moving the trade walk into `strategylab.walk` (shared by back-test and live advice): study numbers unchanged | PASS |
| `tests/test_prodesk_app.py`: ticket for one symbol, list scan, open-trade orders (plus the v4.12 lab checks) | PASS |
| Found and fixed while testing: a trade still open at the last candle was counted as a finished past trade in the live score; a mid-candle entry was credited with that candle's earlier high; the trail line could show a level under the current stop | fixed |
| Real browser (headless Chromium): ticket card on PORTAL | checked visually |
| Full suite `python -m pytest tests` | **128 passed**, 0 failed. (Found on the way: the new "Scan now" button was being clicked by the old `test_app.py`, which presses the first button starting with "Scan"; renamed to "Make tickets for my list".) |

---

# Testing report: v4.12 Strategy Lab (15 Dec 2026)

Offline sandbox (PSX / Binance blocked here), Python 3.13, pandas 3.0, Streamlit 1.68, Plotly 7.

| Test | Result |
|---|---|
| `tests/test_strategylab.py` (new, 9 tests): no look-ahead (signals, regimes and finished trades unchanged when later candles are cut), stop first when stop and T1 touch in one candle, gap through the stop fills at the open, close-based exits filled at the next open, a flat round trip loses the costs, 25 random walks give no edge after costs, quarter-Kelly is 0 for a losing record / shrunk with few trades / capped, the lab on real PORTAL data, the bundled study result in README, CLI | PASS |
| `tests/test_prodesk_app.py` (full app via AppTest): Strategy Lab on PSX and on crypto, 0 exceptions, 0 error boxes | PASS |
| `tests/test_live_setups.py` under pytest after `test_dashboard.py` | was failing (earlier module left `data.live_prices` patched); now reloads `data` first: PASS |
| pyflakes on every file | new code clean; unused imports removed (app.py, dashboard.py, prodesk.py) |
| Real browser (headless Chromium): the Strategy Lab panel on PORTAL | checked visually |
| Full suite `python -m pytest tests` | 119 of 120 passed; the one failure (`test_engine.test_binance_list`) came from `test_prodesk_app.py` leaving `data.binance_catalog` patched: fixed (it now reloads `data` / `news` when done) and re-checked. In this sandbox `test_dashboard.py`'s execution-desk preview needs Binance testnet (blocked here) and can fail inside the full run; it passes on its own |

---

# Testing report: v4 live dashboard + Pro analysis (4 Dec 2026)

Run in an offline sandbox (no access to PSX or Binance from here), Python 3.13, Streamlit 1.68, Plotly 7.

| Test | Result |
|---|---|
| `py_compile` / pyflakes on every changed file | PASS |
| `tests/test_pro.py` (new): indicators match the engine to 1e-9, pivots/Fibonacci/volume profile, 7 setups with stop < entry < T1 ≤ T2 ≤ T3 and stops 1-3 ATR, few-case setups never "validated", replay has no look-ahead and pays costs, cache single-flight / error memory / stale-if-error / background loading, lazy tabs keep widget values and buttons still work | PASS |
| `tests/test_dashboard.py` (updated for lazy views + background radar) | PASS |
| `tests/test_app.py` (legacy UI test, run with `MIZAN_EAGER_TABS=1`) | PASS — it was **failing in v3** on a stale widget key (`bd_rng_psx:KMI30`); the key is now read from the app |
| `tests/test_engine.py`, `tests/test_signals.py` (32 tests) | PASS |
| Every dashboard view and every top-level / nested tab via AppTest (PSX and crypto) | 0 exceptions, 0 error boxes |
| Real browser (headless Chromium, light + dark theme) | Checked visually: command center, Pro analysis, radar; status bar re-renders by itself |

Timing (same made-up data, AppTest): first load 3.65 s → 1.48 s; each click 1.45-1.5 s → 0.9 s once the first
radar sweep is done (≈1.4 s while it is still scanning in the background).

Not tested here (no network / keys): real PSX data and trading board, real Binance data, testnet orders,
phone alerts. The new bulk price functions (`data.psx_board`, `data.crypto_tickers_mini`, `data.live_prices`) use
the same psxdata scraper and Binance endpoints as before; if a source fails, rows simply show no live price.

---

# Earlier: Testing report: advanced dashboard update (3 Dec 2026)

Run in an offline sandbox (no access to PSX or Binance from this environment), Python 3.13,
Streamlit 1.68, Plotly 6/7.

| Test | Result |
|---|---|
| `python -m py_compile` on every .py file (incl. colab_setup.py) | PASS |
| `tests/test_engine.py`, `tests/test_signals.py` (32 tests, pytest) | PASS |
| `tests/test_dashboard.py` (new, 14 checks, simulated prices) | PASS |
| — position sizing: PKR 500 cap, costs, max-position/cash caps, lot step, min notional | PASS |
| — journal: realised P&L, R-multiple, win rate, drawdown, save/load; Binance rows never saved | PASS |
| — Meezan statement parsing, holding valuation with missing prices left blank | PASS |
| — Binance validation: tick/step rounding, min notional, MARKET quote orders, balance check, withdraw endpoint blocked | PASS |
| — full app via Streamlit AppTest: Dashboard renders (PSX + crypto), radar first batch, log plan, order preview, submit stays locked without keys/confirmation | PASS |
| Headless-browser screenshots of the dashboard (simulated data) | Checked visually |
| `tests/test_app.py` (legacy UI test) | FAILS at `bd_rng_psx:KMI30`, the same place it failed **before** this update (stale widget key in the old test, unrelated to the dashboard) |

Not tested here (no network / no keys in this sandbox):
- Real PSX data (psxdata) and real Binance public data.
- Binance Spot Testnet orders: test with your testnet keys using **Validate on Binance (test order)** first.
- Telegram / WhatsApp alert delivery.
- The Colab script end-to-end (it compiles; the earlier `except Exception:` SyntaxError at cell line 6 comes from the cell starting part-way through the script, so the matching `try:` lines were missing; paste or upload the whole file).
