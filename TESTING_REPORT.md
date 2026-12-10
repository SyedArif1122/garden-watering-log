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
