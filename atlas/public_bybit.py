"""Bybit V5 USDT-linear public market feed and isolated paper simulator.

Public market data only: no authentication, private topics, API keys or order endpoints.
The paper account is intentionally separate from Atlas's existing default spot ledger.
"""
from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timezone
from typing import Callable

import websocket

from atlas.market_replay import MarketEvent
from atlas.models import Asset, AssetClass, Quote

WS_URL = "wss://stream.bybit.com/v5/public/linear"
TIMEOUT_SECONDS = 12
MAX_LEVERAGE = 5.0
DEFAULT_FEE_RATE = 0.00055


def normalize_symbol(symbol: str) -> str:
    pair = str(symbol).strip().upper().replace("/", "")
    if not re.fullmatch(r"[A-Z0-9]{5,20}", pair) or not pair.endswith("USDT"):
        raise ValueError("Bybit linear symbol must be a USDT contract such as BTCUSDT.")
    return pair


def _positive(value, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Bybit {field}.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Bybit {field} must be positive and finite.")
    return number


def build_event(symbol: str, sequence: int, book: dict, trade: dict) -> MarketEvent:
    pair = normalize_symbol(symbol)
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        raise ValueError("sequence must be a positive integer.")
    bids_raw, asks_raw = book.get("b"), book.get("a")
    if not isinstance(bids_raw, list) or not isinstance(asks_raw, list) or not bids_raw or not asks_raw:
        raise ValueError("Bybit order book is missing bids or asks.")
    bids = [(_positive(x[0], "bid price"), _positive(x[1], "bid size")) for x in bids_raw if isinstance(x, (list, tuple)) and len(x) >= 2]
    asks = [(_positive(x[0], "ask price"), _positive(x[1], "ask size")) for x in asks_raw if isinstance(x, (list, tuple)) and len(x) >= 2]
    if not bids or not asks:
        raise ValueError("Bybit order book has no valid levels.")
    bids.sort(key=lambda x: x[0], reverse=True)
    asks.sort(key=lambda x: x[0])
    bid, bid_qty = bids[0]
    ask, ask_qty = asks[0]
    if bid >= ask:
        raise ValueError("Bybit order book is crossed or locked.")
    last = _positive(trade.get("p"), "trade price")
    received = datetime.now(timezone.utc)
    depth_bid = sum(q for _, q in bids)
    depth_ask = sum(q for _, q in asks)
    quote = Quote(
        asset=Asset(symbol=pair, asset_class=AssetClass.CRYPTO, venue="bybit-linear"),
        bid=bid, ask=ask, last=last, timestamp=received,
        source="bybit_v5_linear_public_websocket",
        is_live=True,
        metadata={
            "receipt_timestamp": received.isoformat(),
            "exchange_trade_timestamp_ms": trade.get("T"),
            "trade_id": trade.get("i"),
            "trade_side": trade.get("S"),
            "bid_quantity": bid_qty,
            "ask_quantity": ask_qty,
            "orderbook_imbalance": (depth_bid - depth_ask) / (depth_bid + depth_ask),
            "depth_levels": min(len(bids), len(asks)),
            "depth_semantics": "Bybit orderbook.1 best bid/ask snapshot",
            "price_semantics": "last public linear-contract trade",
            "sequence_semantics": "local paired-sample counter; not an exchange sequence",
        },
    )
    return MarketEvent(
        event_id=f"bybit-linear:{pair}:{sequence}:{received.timestamp():.6f}",
        sequence=sequence, quote=quote,
    )


def collect_events(
    symbol: str = "BTCUSDT",
    count: int = 1,
    *,
    websocket_factory: Callable = websocket.create_connection,
) -> list[MarketEvent]:
    pair = normalize_symbol(symbol)
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 10:
        raise ValueError("count must be an integer between 1 and 10.")
    connection = websocket_factory(WS_URL, timeout=TIMEOUT_SECONDS, enable_multithread=False)
    connection.send(json.dumps({
        "op": "subscribe",
        "args": [f"orderbook.1.{pair}", f"publicTrade.{pair}"],
    }))
    latest_book = None
    latest_trade = None
    events = []
    try:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while len(events) < count:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for Bybit linear order-book and trade data.")
            raw = connection.recv()
            if raw is None:
                raise RuntimeError("Bybit WebSocket closed before a complete market sample arrived.")
            message = json.loads(raw)
            if not isinstance(message, dict):
                continue
            topic = message.get("topic", "")
            data = message.get("data")
            if topic == f"orderbook.1.{pair}" and isinstance(data, dict):
                latest_book = data
            elif topic == f"publicTrade.{pair}" and isinstance(data, list) and data:
                latest_trade = data[-1]
            if latest_book is not None and latest_trade is not None:
                events.append(build_event(pair, len(events) + 1, latest_book, latest_trade))
                latest_trade = None
                latest_book = None
    finally:
        connection.close()
    return events


class BybitLinearPaperAccount:
    """Single-position isolated-margin paper account; no exchange order methods."""

    def __init__(self, starting_cash: float = 10_000.0, fee_rate: float = DEFAULT_FEE_RATE):
        if not math.isfinite(float(starting_cash)) or starting_cash <= 0:
            raise ValueError("starting_cash must be positive and finite.")
        if not math.isfinite(float(fee_rate)) or fee_rate < 0:
            raise ValueError("fee_rate must be finite and non-negative.")
        self.starting_cash = float(starting_cash)
        self.cash = float(starting_cash)
        self.fee_rate = float(fee_rate)
        self.position = None
        self.fills = []

    def open_position(self, side: str, symbol: str, notional: float, leverage: float, price: float):
        pair = normalize_symbol(symbol)
        direction = str(side).lower()
        if direction not in {"long", "short"}:
            raise ValueError("side must be long or short.")
        if self.position is not None:
            raise ValueError("Only one open paper position is supported; close it first.")
        notional = _positive(notional, "notional")
        price = _positive(price, "execution price")
        leverage = float(leverage)
        if not math.isfinite(leverage) or not 1 <= leverage <= MAX_LEVERAGE:
            raise ValueError(f"leverage must be between 1 and {MAX_LEVERAGE:g}x.")
        margin = notional / leverage
        fee = notional * self.fee_rate
        if margin + fee > self.cash:
            raise ValueError("Insufficient paper USDT for isolated margin and opening fee.")
        quantity = notional / price
        self.cash -= margin + fee
        self.position = {
            "symbol": pair, "side": direction, "quantity": quantity,
            "entry_price": price, "mark_price": price, "leverage": leverage,
            "margin": margin, "opening_fee": fee,
        }
        self.fills.append({"action": f"open_{direction}", "symbol": pair, "quantity": quantity,
                           "price": price, "fee": fee, "timestamp": datetime.now(timezone.utc).isoformat()})
        return dict(self.position)

    def mark(self, price: float):
        price = _positive(price, "mark price")
        if self.position:
            self.position["mark_price"] = price
        return self.summary()

    def close_position(self, price: float):
        if self.position is None:
            raise ValueError("No open paper position to close.")
        price = _positive(price, "close price")
        pos = self.position
        direction = 1.0 if pos["side"] == "long" else -1.0
        pnl = (price - pos["entry_price"]) * pos["quantity"] * direction
        fee = price * pos["quantity"] * self.fee_rate
        self.cash += pos["margin"] + pnl - fee
        self.fills.append({"action": "close", "symbol": pos["symbol"], "side": pos["side"],
                           "quantity": pos["quantity"], "price": price, "pnl": pnl, "fee": fee,
                           "timestamp": datetime.now(timezone.utc).isoformat()})
        self.position = None
        return {"realized_pnl": pnl - pos["opening_fee"] - fee, "closing_fee": fee, "gross_pnl": pnl}

    def summary(self):
        unrealized = 0.0
        margin = 0.0
        if self.position:
            pos = self.position
            direction = 1.0 if pos["side"] == "long" else -1.0
            unrealized = (pos["mark_price"] - pos["entry_price"]) * pos["quantity"] * direction
            margin = pos["margin"]
        return {
            "starting_cash": self.starting_cash, "available_cash": self.cash,
            "equity": self.cash + margin + unrealized,
            "unrealized_pnl": unrealized, "position": dict(self.position) if self.position else None,
            "fills": list(self.fills), "fee_rate": self.fee_rate,
        }
