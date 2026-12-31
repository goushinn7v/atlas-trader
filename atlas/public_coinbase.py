"""Read-only Coinbase Advanced Trade public WebSocket market data for PAPER research."""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from datetime import datetime, timezone
from typing import Callable

import websocket

from atlas.market_replay import MarketEvent
from atlas.models import Asset, AssetClass, Quote

WS_URL = "wss://advanced-trade-ws.coinbase.com"
TIMEOUT_SECONDS = 10


def normalize_product_id(symbol: str) -> str:
    value = symbol.strip().upper().replace("/", "-").replace("_", "-")
    if "-" not in value:
        if value.endswith("USDT"):
            value = value[:-4] + "-USD"
        elif value.endswith("USD"):
            value = value[:-3] + "-USD"
        else:
            raise ValueError("Coinbase product must be a USD pair, e.g. BTC-USD or BTCUSDT.")
    if not re.fullmatch(r"[A-Z0-9]{2,15}-USD", value):
        raise ValueError("Only Coinbase USD spot products are supported, e.g. BTC-USD.")
    return value


def _number(value, field: str, *, allow_zero: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid Coinbase {field}.") from exc
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise ValueError(f"Invalid Coinbase {field}.")
    return number


def _apply_l2(book: dict, message: dict, product_id: str) -> None:
    if message.get("channel") != "l2_data":
        return
    for event in message.get("events", []):
        if event.get("product_id") != product_id:
            continue
        kind = event.get("type")
        if kind == "snapshot":
            book["bids"].clear()
            book["asks"].clear()
        if kind not in {"snapshot", "update"}:
            continue
        for update in event.get("updates", []):
            side = update.get("side")
            if side not in {"bid", "ask", "offer"}:
                continue
            side = "ask" if side == "offer" else side
            price = _number(update.get("price_level"), "price level")
            quantity = _number(update.get("new_quantity"), "quantity", allow_zero=True)
            levels = book["bids"] if side == "bid" else book["asks"]
            if quantity == 0:
                levels.pop(price, None)
            else:
                levels[price] = quantity


def _extract_trades(message: dict, product_id: str) -> list[dict]:
    trades = []
    if message.get("channel") != "market_trades":
        return trades
    for event in message.get("events", []):
        for trade in event.get("trades", []):
            if trade.get("product_id", product_id) == product_id:
                trades.append(trade)
    return trades


def build_coinbase_event(product_id: str, sequence: int, book: dict, trade: dict) -> MarketEvent:
    bids = sorted(book["bids"].items(), reverse=True)[:5]
    asks = sorted(book["asks"].items())[:5]
    if not bids or not asks:
        raise ValueError("Coinbase level2 book has no bid or ask levels yet.")
    bid, bid_qty = bids[0]
    ask, ask_qty = asks[0]
    if bid >= ask:
        raise ValueError("Coinbase level2 book is crossed or locked.")
    last = _number(trade.get("price"), "trade price")
    bid_depth = sum(q for _, q in bids)
    ask_depth = sum(q for _, q in asks)
    trade_time = trade.get("time")
    try:
        exchange_trade_timestamp = (
            datetime.fromisoformat(trade_time.replace("Z", "+00:00"))
            if trade_time else None
        )
        if exchange_trade_timestamp is not None and (
            exchange_trade_timestamp.tzinfo is None
            or exchange_trade_timestamp.utcoffset() is None
        ):
            exchange_trade_timestamp = exchange_trade_timestamp.replace(tzinfo=timezone.utc)
    except (AttributeError, ValueError):
        exchange_trade_timestamp = None
    # Freshness gates must use local receipt time, not the exchange trade
    # timestamp: delayed public trade messages can legitimately arrive late.
    # Preserve the exchange timestamp separately for latency/data diagnostics.
    received_at = datetime.now(timezone.utc)
    base = product_id.split("-")[0]
    quote = Quote(
        asset=Asset(symbol=product_id, asset_class=AssetClass.CRYPTO, venue="coinbase-advanced-trade"),
        bid=bid, ask=ask, last=last, timestamp=received_at,
        source="coinbase_advanced_trade_public_websocket_level2_market_trades",
        is_live=True,
        metadata={
            "receipt_timestamp": received_at.isoformat(),
            "exchange_trade_timestamp": (
                exchange_trade_timestamp.isoformat()
                if exchange_trade_timestamp is not None else None
            ),
            "freshness_timestamp_semantics": "local_receipt_time_for_quality_gate",
            "bid_quantity": bid_qty,
            "ask_quantity": ask_qty,
            "orderbook_imbalance": (bid_depth - ask_depth) / (bid_depth + ask_depth),
            "top_of_book_imbalance": (bid_qty - ask_qty) / (bid_qty + ask_qty),
            "depth_levels": min(len(bids), len(asks)),
            "depth_semantics": "Coinbase level2 maintained order book top five levels",
            "trade_id": trade.get("trade_id"),
            "trade_side": trade.get("side"),
            "sequence_semantics": "Coinbase channel sequence_num is exchange feed sequence; local event counter identifies paired samples",
        },
    )
    return MarketEvent(
        event_id=f"coinbase:{product_id}:{sequence}:{received_at.timestamp():.6f}",
        sequence=sequence, quote=quote,
    )


def collect_coinbase_spot_websocket_events(
    symbol: str = "BTC-USD",
    count: int = 10,
    *,
    websocket_factory: Callable = websocket.create_connection,
    min_sample_interval_seconds: float = 0.0,
) -> list[MarketEvent]:
    product_id = normalize_product_id(symbol)
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 20:
        raise ValueError("count must be an integer between 1 and 20.")
    if not math.isfinite(float(min_sample_interval_seconds)) or min_sample_interval_seconds < 0:
        raise ValueError("min_sample_interval_seconds must be finite and non-negative.")
    connection = websocket_factory(WS_URL, timeout=TIMEOUT_SECONDS, enable_multithread=False)
    book = {"bids": {}, "asks": {}}
    latest_trade = None
    events = []
    last_sample_monotonic = None
    subscribed = False
    try:
        for channel in ("level2", "market_trades", "heartbeats"):
            connection.send(json.dumps({
                "type": "subscribe",
                "product_ids": [product_id],
                "channel": channel,
            }))
        subscribed = True
        while len(events) < count:
            raw = connection.recv()
            if raw is None:
                raise RuntimeError("Coinbase WebSocket closed before enough market snapshots arrived.")
            message = json.loads(raw)
            if not isinstance(message, dict):
                continue
            if message.get("type") == "error":
                raise RuntimeError(f"Coinbase subscription error: {message.get('message', 'unknown error')}")
            if message.get("channel") == "l2_data":
                _apply_l2(book, message, product_id)
            trades = _extract_trades(message, product_id)
            if trades:
                latest_trade = trades[-1]
            if latest_trade and book["bids"] and book["asks"]:
                now_monotonic = time.monotonic()
                if (
                    last_sample_monotonic is not None
                    and now_monotonic - last_sample_monotonic < min_sample_interval_seconds
                ):
                    continue
                event = build_coinbase_event(product_id, len(events) + 1, book, latest_trade)
                if not events or event.quote.timestamp > events[-1].quote.timestamp:
                    events.append(event)
                    last_sample_monotonic = now_monotonic
                    latest_trade = None
    finally:
        connection.close()
    return events


def _coinbase_no_signal_reason(engine_name: str, signal_engine, quote: Quote) -> str:
    """Return a factual, engine-specific explanation using only observed inputs."""
    metadata = quote.metadata
    if engine_name == "momentum":
        lookbacks = metadata.get("return_lookbacks")
        raw = metadata.get("return_lookback")
        if isinstance(lookbacks, dict):
            for horizon in ("poll_10", "poll_5", "poll_1"):
                if horizon in lookbacks:
                    raw = lookbacks[horizon]
                    break
        if raw is None:
            return "missing_input: Coinbase adapter supplies no observed polling return history"
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return "invalid_input: polling return is not numeric"
        if not math.isfinite(value):
            return "invalid_input: polling return is not finite"
        threshold = signal_engine.config.min_abs_return
        if abs(value) < threshold:
            return f"below_threshold: absolute polling return {abs(value):.6%} is below {threshold:.6%}"
        return "no_signal: return passed the basic threshold but engine produced no directional signal"
    if engine_name == "volatility":
        raw = metadata.get("realized_volatility")
        if raw is None:
            return "missing_input: Coinbase adapter does not supply rolling realized volatility"
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return "invalid_input: realized volatility is not numeric"
        if not math.isfinite(value):
            return "invalid_input: realized volatility is not finite"
        threshold = signal_engine.config.elevated_threshold
        if value < threshold:
            return f"below_threshold: realized volatility {value:.6%} is below {threshold:.6%}"
        direction = metadata.get("volatility_breakout_direction")
        if signal_engine.config.directional_breakout_required and direction not in {"buy", "sell"}:
            return "missing_direction: elevated volatility has no explicit adapter-supplied breakout direction"
        return "no_signal: volatility conditions did not produce a directional signal"
    if engine_name == "whale_flow":
        event = metadata.get("large_flow_event")
        if not isinstance(event, dict):
            return "missing_input: Coinbase adapter does not classify or verify large-flow events"
        if event.get("verified") is not True:
            return "unverified_input: large-flow event is not marked verified"
        if event.get("direction") not in {"buy", "sell"}:
            return "invalid_input: large-flow event has no valid buy/sell direction"
        if not event.get("source") or not event.get("event_id"):
            return "incomplete_input: large-flow event lacks source or event_id"
        return "no_signal: verified large-flow event did not pass engine validation"
    if engine_name == "arbitrage":
        return "missing_input: Coinbase adapter provides one venue only; cross-venue prices, costs, depth and two-leg readiness are unavailable"
    if engine_name == "order_flow":
        imbalance = metadata.get("orderbook_imbalance")
        if imbalance is None:
            return "missing_input: order-book imbalance is unavailable"
        try:
            value = float(imbalance)
        except (TypeError, ValueError):
            return "invalid_input: order-book imbalance is not numeric"
        if not math.isfinite(value) or not -1 <= value <= 1:
            return "invalid_input: order-book imbalance is outside [-1, 1]"
        if abs(value) < signal_engine.config.min_imbalance:
            return f"below_threshold: absolute order-book imbalance {abs(value):.6f} is below {signal_engine.config.min_imbalance:.6f}"
        spread = (quote.ask - quote.bid) / quote.last
        if spread > signal_engine.config.max_spread_pct:
            return f"quality_gate: spread {spread:.6%} exceeds {signal_engine.config.max_spread_pct:.6%}"
        return "no_signal: order-flow inputs passed reported gates but engine returned no signal"
    return "no_signal: no engine-specific diagnostic is defined"


def run_coinbase_websocket_paper_cycles(
    coordinator,
    symbol: str = "BTC-USD",
    count: int = 10,
    *,
    websocket_factory: Callable = websocket.create_connection,
    sample_interval_seconds: float = 0.0,
) -> dict:
    events = collect_coinbase_spot_websocket_events(
        symbol, count=count, websocket_factory=websocket_factory,
        min_sample_interval_seconds=sample_interval_seconds,
    )
    results = []
    # Build strategy inputs only from observed Coinbase snapshots in this run.
    # These are event-to-event horizons, not fabricated fixed-time candles.
    price_history = []
    observed_returns = []
    engine_map = getattr(getattr(coordinator, "engine", None), "signal_engines", {})
    router = getattr(getattr(coordinator, "engine", None), "router", None)
    for event in events:
        price_history.append(event.quote.last)
        lookbacks = {}
        for horizon in (1, 5, 10):
            if len(price_history) > horizon:
                lookbacks[f"poll_{horizon}"] = (
                    price_history[-1] / price_history[-1 - horizon] - 1
                )
        event.quote.metadata["return_lookbacks"] = lookbacks
        if lookbacks:
            # Compatibility field mirrors the shortest actually observed horizon.
            event.quote.metadata["return_lookback"] = lookbacks.get(
                "poll_1", lookbacks.get("poll_5", lookbacks.get("poll_10"))
            )
        if len(price_history) > 1:
            observed_returns.append(price_history[-1] / price_history[-2] - 1)
        if len(observed_returns) >= 5:
            event.quote.metadata["realized_volatility"] = statistics.stdev(
                observed_returns[-5:]
            )
            event.quote.metadata["realized_volatility_semantics"] = (
                "sample_stddev_of_five_observed_coinbase_event_returns_not_annualized"
            )
        else:
            event.quote.metadata["realized_volatility"] = None
            event.quote.metadata["realized_volatility_semantics"] = (
                "requires_five_observed_event_returns"
            )
        diagnostics, raw_signals = [], []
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
                "no_signal_reason": None if signals else
                    _coinbase_no_signal_reason(engine_name, signal_engine, event.quote),
            })
        consensus = router.route(raw_signals) if router is not None else []
        cycle = coordinator.run_events(
            f"public-coinbase:{event.event_id}", [event]
        )
        cycle["signal_diagnostics"] = {
            "engines": diagnostics,
            "raw_signal_count": len(raw_signals),
            "consensus_signal_count": len(consensus),
            "consensus_engines": sorted({signal.engine for signal in consensus}),
            "router_diagnostics": router.diagnose(raw_signals) if router is not None else [],
        }
        results.append(cycle)
    return {
        "symbol": normalize_product_id(symbol),
        "cycles": results,
        "monitor": coordinator.monitor(),
        "source": "Coinbase Advanced Trade public WebSocket level2 + market_trades",
        "sequence_semantics": "Coinbase channel sequence_num is exchange feed sequence; event counter identifies paired samples",
        "sampling": {
            "minimum_interval_seconds": sample_interval_seconds,
            "semantics": "minimum local spacing between emitted observed trade/book samples; not a fixed-time candle",
        },
        "signal_input_coverage": {
            "order_book": "maintained Coinbase level2 order book; top five levels summarized",
            "trade": "public market_trades channel",
            "return_lookbacks": "poll_1, poll_5 and poll_10 from actual Coinbase events; available after required snapshots",
            "realized_volatility": "sample standard deviation of five observed Coinbase event-to-event returns; not annualized",
            "large_flow_event": "not classified or verified by this adapter",
            "cross_venue_depth_and_costs": "not supplied by this adapter",
            "volatility_direction": "not inferred; no directional breakout is fabricated",
        },
    }
