"""Read-only Binance Spot WebSocket depth/trade feed for PAPER research.

Uses the public partial-depth stream (top five levels) and public trade stream.
It never authenticates or submits orders. Sequence numbers are local receive
counters, not exchange sequence IDs; this is not a full depth-diff order book.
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

WS_BASE_URL = "wss://stream.binance.com:9443/stream"
TIMEOUT_SECONDS = 8
USER_AGENT = "AtlasTrader-PaperResearch/0.6"


def _positive(value, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric {field} in Binance WebSocket payload.") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"Non-positive or non-finite {field} in Binance WebSocket payload.")
    return number


def build_binance_depth_trade_event(
    symbol: str,
    sequence: int,
    depth_payload: dict,
    trade_payload: dict,
) -> MarketEvent:
    """Build a validated quote from one depth5 and one public trade payload."""
    pair = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{5,20}", pair):
        raise ValueError("Invalid Binance Spot symbol.")
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        raise ValueError("sequence must be a positive integer.")
    if depth_payload.get("e") != "depthUpdate" or trade_payload.get("e") != "trade":
        raise ValueError("Expected depthUpdate and trade WebSocket payloads.")
    if depth_payload.get("s") != pair or trade_payload.get("s") != pair:
        raise ValueError("Binance WebSocket returned a mismatched symbol.")

    bids_raw, asks_raw = depth_payload.get("b"), depth_payload.get("a")
    if not isinstance(bids_raw, list) or not isinstance(asks_raw, list) or not bids_raw or not asks_raw:
        raise ValueError("Binance depth payload is missing bid or ask levels.")
    bids = [(_positive(level[0], "bid price"), _positive(level[1], "bid quantity"))
            for level in bids_raw if isinstance(level, (list, tuple)) and len(level) >= 2]
    asks = [(_positive(level[0], "ask price"), _positive(level[1], "ask quantity"))
            for level in asks_raw if isinstance(level, (list, tuple)) and len(level) >= 2]
    if not bids or not asks:
        raise ValueError("Binance depth payload contains no valid levels.")
    bids.sort(key=lambda level: level[0], reverse=True)
    asks.sort(key=lambda level: level[0])
    bid, bid_qty = bids[0]
    ask, ask_qty = asks[0]
    last = _positive(trade_payload.get("p"), "trade price")
    if bid > ask:
        raise ValueError("Binance returned a crossed depth book.")

    bid_depth = sum(quantity for _, quantity in bids)
    ask_depth = sum(quantity for _, quantity in asks)
    depth_imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth)
    top_imbalance = (bid_qty - ask_qty) / (bid_qty + ask_qty)
    event_ms = max(int(depth_payload.get("E", 0)), int(trade_payload.get("T", trade_payload.get("E", 0))))
    received_at = datetime.fromtimestamp(event_ms / 1000, tz=timezone.utc) if event_ms > 0 else datetime.now(timezone.utc)

    quote = Quote(
        asset=Asset(symbol=pair, asset_class=AssetClass.CRYPTO, venue="binance-spot"),
        bid=bid, ask=ask, last=last, timestamp=received_at,
        source="binance_spot_public_websocket_depth5_trade",
        is_live=True,
        metadata={
            "receipt_timestamp": datetime.now(timezone.utc).isoformat(),
            "bid_quantity": bid_qty,
            "ask_quantity": ask_qty,
            "orderbook_imbalance": depth_imbalance,
            "top_of_book_imbalance": top_imbalance,
            "imbalance_source": "aggregated_top_five_partial_depth_levels",
            "depth_levels": min(len(bids), len(asks)),
            "depth_semantics": "partial_depth5_snapshot_not_full_order_book",
            "price_semantics": "last_public_trade_price",
            "trade_id": trade_payload.get("t"),
            "exchange_event_time_ms": event_ms or None,
            "sequence_semantics": "local_websocket_receive_counter_not_exchange_sequence",
        },
    )
    event_id = f"binance-spot-ws:{pair}:{sequence}:{received_at.timestamp():.6f}"
    return MarketEvent(event_id=event_id, sequence=sequence, quote=quote)


def collect_binance_spot_websocket_events(
    symbol: str = "BTCUSDT",
    count: int = 10,
    *,
    websocket_factory: Callable = websocket.create_connection,
    sleep: Callable = time.sleep,
) -> list[MarketEvent]:
    """Collect public depth5 + trade snapshots; read-only, no broker interaction."""
    pair = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{5,20}", pair):
        raise ValueError("Invalid Binance Spot symbol.")
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 20:
        raise ValueError("count must be an integer between 1 and 20.")
    streams = f"{pair.lower()}@depth5@100ms/{pair.lower()}@trade"
    url = f"{WS_BASE_URL}?streams={streams}"
    connection = websocket_factory(url, timeout=TIMEOUT_SECONDS, enable_multithread=False)
    results = []
    latest_depth = None
    latest_trade = None
    try:
        while len(results) < count:
            raw = connection.recv()
            if raw is None:
                raise RuntimeError("Binance WebSocket closed before enough snapshots arrived.")
            message = json.loads(raw)
            payload = message.get("data") if isinstance(message, dict) else None
            if not isinstance(payload, dict) or payload.get("s") != pair:
                continue
            if payload.get("e") == "depthUpdate":
                latest_depth = payload
            elif payload.get("e") == "trade":
                latest_trade = payload
            if latest_depth is not None and latest_trade is not None:
                results.append(build_binance_depth_trade_event(
                    pair, len(results) + 1, latest_depth, latest_trade
                ))
                # Do not emit the same pair of messages twice; wait for a new
                # depth and trade update for the next paired snapshot.
                latest_depth = None
                latest_trade = None
    finally:
        connection.close()
    return results

def run_binance_websocket_paper_cycles(
    coordinator,
    symbol: str = "BTCUSDT",
    count: int = 10,
    *,
    websocket_factory: Callable = websocket.create_connection,
) -> dict:
    """Collect public WebSocket snapshots and pass each through PAPER coordinator."""
    events = collect_binance_spot_websocket_events(
        symbol, count=count, websocket_factory=websocket_factory
    )
    results = []
    engine_map = getattr(getattr(coordinator, "engine", None), "signal_engines", {})
    router = getattr(getattr(coordinator, "engine", None), "router", None)
    for event in events:
        diagnostics = []
        raw_signals = []
        for engine_name, signal_engine in sorted(engine_map.items()):
            signals = signal_engine.evaluate([event.quote])
            raw_signals.extend(signals)
            diagnostics.append({
                "engine": engine_name,
                "signals": [{
                    "side": signal.side.value,
                    "confidence": signal.confidence,
                    "strength": signal.strength,
                    "rationale": signal.rationale,
                } for signal in signals],
                "status": "signal" if signals else "no_signal",
                "no_signal_reason": (
                    None if signals else
                    "no_signal: WebSocket snapshot did not satisfy this engine's current input and threshold requirements"
                ),
            })
        consensus = router.route(raw_signals) if router is not None else []
        cycle = coordinator.run_events(
            f"public-binance-websocket:{symbol.upper()}:{event.event_id}", [event]
        )
        cycle["signal_diagnostics"] = {
            "engines": diagnostics,
            "raw_signal_count": len(raw_signals),
            "consensus_signal_count": len(consensus),
            "consensus_engines": sorted({signal.engine for signal in consensus}),
            "router_diagnostics": router.diagnose(raw_signals) if router is not None else [],
        }
        results.append(cycle)
    monitor = coordinator.monitor()
    return {
        "symbol": symbol.upper(),
        "cycles": results,
        "monitor": monitor,
        "source": "Binance Spot public WebSocket depth5 + trade streams",
        "sequence_semantics": "local WebSocket receive counter; not an exchange sequence",
        "signal_input_coverage": {
            "order_book": "aggregated top-five partial-depth snapshots; not full depth-diff book",
            "trade": "public individual trade price and trade ID",
            "large_flow_event": "not classified or verified by this adapter",
            "cross_venue_depth_and_costs": "not supplied by this adapter",
            "volatility_direction": "not inferred; no directional breakout is fabricated",
        },
    }

