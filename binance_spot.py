"""Binance SPOT order management with explicit, signed requests.

Scope, on purpose:
  * Spot only. No futures, margin, borrowing, lending, convert or withdrawal endpoints exist here.
  * LIMIT (GTC) and MARKET orders, BUY and SELL. Nothing is ever sent automatically: the app calls
    place_order() only after the user ticks a confirmation box and presses a button.
  * Testnet (https://testnet.binance.vision) is the default. Live needs BINANCE_LIVE_TRADING=true
    AND a toggle in the app.
  * validate_order() is pure (no network) so price/quantity/notional rules are testable offline.
  * Credentials are only ever passed in as arguments; nothing here logs or prints them.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import math
import time
from decimal import Decimal, ROUND_DOWN
from urllib.parse import urlencode

import requests

LIVE_URL = "https://api.binance.com"
LIVE_DATA_URL = "https://data-api.binance.vision"     # public market data mirror (no key)
TESTNET_URL = "https://testnet.binance.vision"
TIMEOUT = 12
log = logging.getLogger("mizan.binance")

# Endpoints this module is allowed to call. A typo can't reach anything else.
_ALLOWED = {"/api/v3/account", "/api/v3/order", "/api/v3/order/test", "/api/v3/openOrders",
            "/api/v3/myTrades", "/api/v3/allOrders", "/sapi/v1/account/apiRestrictions"}


class BinanceSpotError(RuntimeError):
    pass


def _base(live: bool) -> str:
    return LIVE_URL if live else TESTNET_URL


def _request(method: str, path: str, key: str, secret: str, params=None, live=False, signed=False):
    if path not in _ALLOWED:
        raise BinanceSpotError(f"Endpoint {path} is not permitted in Mizan.")
    if not key or not secret:
        raise BinanceSpotError("API key/secret missing for the selected environment.")
    p = {k: v for k, v in dict(params or {}).items() if v is not None}
    headers = {"X-MBX-APIKEY": key}
    if signed:
        p["timestamp"] = int(time.time() * 1000)
        p["recvWindow"] = 5000
        query = urlencode(p)
        p["signature"] = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()
    try:
        response = requests.request(method, _base(live) + path, params=p, headers=headers, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise BinanceSpotError(f"Network error: {type(exc).__name__}") from exc
    try:
        payload = response.json()
    except ValueError:
        payload = {"msg": response.text[:300]}
    if not response.ok:
        msg = payload.get("msg", payload) if isinstance(payload, dict) else payload
        log.warning("Binance %s %s -> %s", method, path, response.status_code)
        raise BinanceSpotError(f"Binance API {response.status_code}: {msg}")
    return payload


def _public(path: str, params=None, live=True):
    hosts = [LIVE_DATA_URL, LIVE_URL] if live else [TESTNET_URL]
    last = None
    for h in hosts:
        try:
            r = requests.get(h + path, params=params or {}, timeout=TIMEOUT)
            data = r.json()
            if r.ok:
                return data
            last = BinanceSpotError(data.get("msg", r.status_code) if isinstance(data, dict) else r.status_code)
        except (requests.RequestException, ValueError) as exc:
            last = exc
    raise BinanceSpotError(f"Binance public data unavailable: {last}")


# ----------------------------------------------------------------------------
# Account (read-only)
# ----------------------------------------------------------------------------
def account(key: str, secret: str, live=False) -> dict:
    """Account balances and spot-trading permission."""
    return _request("GET", "/api/v3/account", key, secret, {"omitZeroBalances": "true"}, live=live, signed=True)


def key_restrictions(key: str, secret: str) -> dict:
    """LIVE only: what the API key may do. Used to warn if withdrawals are enabled on the key."""
    return _request("GET", "/sapi/v1/account/apiRestrictions", key, secret, live=True, signed=True)


def open_orders(key: str, secret: str, symbol: str | None = None, live=False) -> list:
    return _request("GET", "/api/v3/openOrders", key, secret,
                    {"symbol": symbol.upper() if symbol else None}, live=live, signed=True)


def order_status(key: str, secret: str, symbol: str, order_id: int, live=False) -> dict:
    return _request("GET", "/api/v3/order", key, secret, {"symbol": symbol.upper(), "orderId": int(order_id)},
                    live=live, signed=True)


def cancel_order(key: str, secret: str, symbol: str, order_id: int, live=False) -> dict:
    return _request("DELETE", "/api/v3/order", key, secret, {"symbol": symbol.upper(), "orderId": int(order_id)},
                    live=live, signed=True)


def my_trades(key: str, secret: str, symbol: str, limit: int = 50, live=False) -> list:
    return _request("GET", "/api/v3/myTrades", key, secret, {"symbol": symbol.upper(), "limit": int(limit)},
                    live=live, signed=True)


def all_orders(key: str, secret: str, symbol: str, limit: int = 50, live=False) -> list:
    return _request("GET", "/api/v3/allOrders", key, secret, {"symbol": symbol.upper(), "limit": int(limit)},
                    live=live, signed=True)


# ----------------------------------------------------------------------------
# Public market data
# ----------------------------------------------------------------------------
def ticker_price(symbol: str, live=True) -> float:
    d = _public("/api/v3/ticker/price", {"symbol": symbol.upper()}, live=live)
    return float(d["price"])


def ticker_24h(live=True) -> list[dict]:
    """24-hour stats for every spot pair (public, no key)."""
    return _public("/api/v3/ticker/24hr", live=live)


def symbol_rules(symbol: str, live=False) -> dict:
    """Trading filters for one pair from public exchange metadata."""
    try:
        data = _public("/api/v3/exchangeInfo", {"symbol": symbol.upper()}, live=live)
    except BinanceSpotError as exc:
        raise BinanceSpotError(f"Could not load exchange filters: {exc}") from exc
    if not data.get("symbols"):
        raise BinanceSpotError(data.get("msg", f"Unknown or unavailable spot pair: {symbol}"))
    item = data["symbols"][0]
    if item.get("status") != "TRADING" or not item.get("isSpotTradingAllowed", True):
        raise BinanceSpotError(f"{symbol} is not currently enabled for spot trading.")
    filters = {f["filterType"]: f for f in item.get("filters", [])}
    return {"symbol": item.get("symbol", symbol.upper()), "baseAsset": item["baseAsset"],
            "quoteAsset": item["quoteAsset"], "orderTypes": item.get("orderTypes", []), "filters": filters}


# ----------------------------------------------------------------------------
# Validation (pure)
# ----------------------------------------------------------------------------
def _floor_step(value: float, step: str) -> str:
    v, s = Decimal(str(value)), Decimal(str(step))
    if s <= 0:
        raise BinanceSpotError("Invalid exchange step size.")
    q = (v / s).to_integral_value(rounding=ROUND_DOWN) * s
    return format(q.normalize(), "f") if q != 0 else "0"


def validate_order(rules: dict, side: str, order_type: str, quantity: float | None = None,
                   price: float | None = None, quote_qty: float | None = None,
                   ref_price: float | None = None) -> dict:
    """Round to the pair's filters and check every limit. Returns the exact params to send.

    LIMIT: quantity + price.  MARKET BUY: quote_qty (USDT to spend) or quantity.  MARKET SELL: quantity.
    ref_price (last trade price) is needed to check notional and lot size of MARKET orders.
    """
    side, order_type = side.upper().strip(), order_type.upper().strip()
    if side not in ("BUY", "SELL"):
        raise BinanceSpotError("Only BUY and SELL are supported.")
    if order_type not in ("LIMIT", "MARKET"):
        raise BinanceSpotError("Only LIMIT and MARKET orders are supported.")
    if rules.get("orderTypes") and order_type not in rules["orderTypes"]:
        raise BinanceSpotError(f"{order_type} orders are not enabled for {rules.get('symbol')}.")
    f = rules["filters"]
    lot = (f.get("MARKET_LOT_SIZE") if order_type == "MARKET" and f.get("MARKET_LOT_SIZE")
           and Decimal(f["MARKET_LOT_SIZE"].get("stepSize", "0")) > 0 else f.get("LOT_SIZE"))
    pf = f.get("PRICE_FILTER")
    if not lot:
        raise BinanceSpotError("Binance did not provide LOT_SIZE rules for this pair.")
    out = {"symbol": rules["symbol"], "side": side, "type": order_type}

    def finite_pos(x):
        return x is not None and isinstance(x, (int, float)) and math.isfinite(x) and x > 0

    if order_type == "LIMIT":
        if not (finite_pos(quantity) and finite_pos(price)):
            raise BinanceSpotError("LIMIT orders need a positive quantity and price.")
        if not pf:
            raise BinanceSpotError("Binance did not provide PRICE_FILTER rules for this pair.")
        px_ = _floor_step(price, pf["tickSize"]) if Decimal(pf["tickSize"]) > 0 else str(price)
        pd_ = Decimal(px_)
        if Decimal(pf["minPrice"]) > 0 and pd_ < Decimal(pf["minPrice"]):
            raise BinanceSpotError(f"Price {px_} is below the minimum {pf['minPrice']}.")
        if Decimal(pf["maxPrice"]) > 0 and pd_ > Decimal(pf["maxPrice"]):
            raise BinanceSpotError(f"Price {px_} is above the maximum {pf['maxPrice']}.")
        eff_price = pd_
        out.update(timeInForce="GTC", price=px_)
    else:
        if not finite_pos(ref_price):
            raise BinanceSpotError("A current market price is needed to check a MARKET order.")
        eff_price = Decimal(str(ref_price))

    if order_type == "MARKET" and side == "BUY" and finite_pos(quote_qty):
        q = Decimal(str(quote_qty))
        notional, qd = q, q / eff_price
        out["quoteOrderQty"] = _floor_step(quote_qty, "0.00000001")
    else:
        if not finite_pos(quantity):
            raise BinanceSpotError("Quantity must be a positive number.")
        qty = _floor_step(quantity, lot["stepSize"])
        qd = Decimal(qty)
        if qd <= 0:
            raise BinanceSpotError(f"Quantity rounds to zero at step size {lot['stepSize']}.")
        notional = qd * eff_price
        out["quantity"] = qty
    if qd < Decimal(lot["minQty"]) or (Decimal(lot["maxQty"]) > 0 and qd > Decimal(lot["maxQty"])):
        raise BinanceSpotError(f"Quantity {qd:f} is outside the allowed range {lot['minQty']}–{lot['maxQty']}.")
    nf = f.get("NOTIONAL") or f.get("MIN_NOTIONAL")
    if nf:
        applies = order_type == "LIMIT" or nf.get("applyMinToMarket", nf.get("applyToMarket", True))
        minimum = Decimal(str(nf.get("minNotional", "0")))
        maximum = Decimal(str(nf.get("maxNotional", "0") or "0"))
        if applies and notional < minimum:
            raise BinanceSpotError(f"Order value {notional:.4f} is below the minimum notional {minimum}.")
        if maximum > 0 and notional > maximum and (order_type == "LIMIT" or nf.get("applyMaxToMarket", False)):
            raise BinanceSpotError(f"Order value {notional:.4f} exceeds the maximum notional {maximum}.")
    out["_notional"] = float(notional)
    out["_base_qty"] = float(qd)
    return out


def check_balance(acct: dict, rules: dict, side: str, base_qty: float, notional: float) -> None:
    if not acct.get("canTrade", False):
        raise BinanceSpotError("This API key/account does not have spot trading enabled.")
    asset = rules["quoteAsset"] if side == "BUY" else rules["baseAsset"]
    needed = Decimal(str(notional)) if side == "BUY" else Decimal(str(base_qty))
    free = next((Decimal(x.get("free", "0")) for x in acct.get("balances", [])
                 if x.get("asset") == asset), Decimal("0"))
    if needed > free:
        raise BinanceSpotError(f"Insufficient free {asset}: need {needed:.8f}, available {free}.")


def place_order(key: str, secret: str, symbol: str, side: str, order_type: str,
                quantity: float | None = None, price: float | None = None, quote_qty: float | None = None,
                live: bool = False, test: bool = False) -> dict:
    """Validate, check free balance, then submit ONE order. The caller must already have the user's approval.

    test=True calls /api/v3/order/test: Binance validates the order but does not place it.
    """
    rules = symbol_rules(symbol, live=live)
    ref = ticker_price(symbol, live=live) if order_type.upper() == "MARKET" else None
    params = validate_order(rules, side, order_type, quantity, price, quote_qty, ref)
    acct = account(key, secret, live=live)
    check_balance(acct, rules, params["side"], params["_base_qty"], params["_notional"])
    send = {k: v for k, v in params.items() if not k.startswith("_")}
    send["newOrderRespType"] = "FULL"
    path = "/api/v3/order/test" if test else "/api/v3/order"
    res = _request("POST", path, key, secret, send, live=live, signed=True)
    if test:
        return {"test": True, "validated": send, "response": res}
    return res


def place_limit_order(key: str, secret: str, symbol: str, side: str,
                      quantity: float, price: float, live=False) -> dict:
    """Backward-compatible wrapper: one LIMIT GTC order."""
    return place_order(key, secret, symbol, side, "LIMIT", quantity=quantity, price=price, live=live)


def fills_summary(res: dict) -> dict:
    """Average fill price, filled qty and commission from a FULL order response."""
    fills = res.get("fills") or []
    q = sum(float(x["qty"]) for x in fills)
    avg = sum(float(x["price"]) * float(x["qty"]) for x in fills) / q if q else float("nan")
    fee = {}
    for x in fills:
        fee[x.get("commissionAsset", "?")] = fee.get(x.get("commissionAsset", "?"), 0.0) + float(x["commission"])
    return {"filled_qty": q, "avg_price": avg, "commission": fee}
