"""Unauthenticated public Binance Spot quote polling for PAPER-only research.

This adapter reads public market data only. It has no API-key, account, order,
or broker endpoints. Sequence numbers are local poll counters, not exchange IDs.
"""
from __future__ import annotations

import re
import statistics
import time
from datetime import datetime, timezone
from typing import Callable

import requests

from atlas.market_replay import MarketEvent
from atlas.models import Asset, AssetClass, Quote

BASE_URL = "https://data-api.binance.vision"
TIMEOUT_SECONDS = 8
USER_AGENT = "AtlasTrader-PaperResearch/0.5"


def fetch_binance_spot_event(
    symbol: str,
    sequence: int,
    *,
    http_get: Callable = requests.get,
) -> MarketEvent:
    """Fetch best bid/ask and last price, stamping local receipt time for freshness checks."""
    pair = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{5,20}", pair):
        raise ValueError("Invalid Binance Spot symbol, e.g. BTCUSDT.")
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        raise ValueError("sequence must be a positive integer.")

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    book_response = http_get(
        f"{BASE_URL}/api/v3/ticker/bookTicker",
        params={"symbol": pair}, headers=headers, timeout=TIMEOUT_SECONDS,
    )
    book_response.raise_for_status()
    book = book_response.json()
    price_response = http_get(
        f"{BASE_URL}/api/v3/ticker/price",
        params={"symbol": pair}, headers=headers, timeout=TIMEOUT_SECONDS,
    )
    price_response.raise_for_status()
    price = price_response.json()

    if not isinstance(book, dict) or not isinstance(price, dict):
        raise ValueError("Binance returned an unexpected quote payload.")
    if book.get("symbol") != pair or price.get("symbol") != pair:
        raise ValueError("Binance returned a mismatched symbol.")

    try:
        bid = float(book["bidPrice"])
        ask = float(book["askPrice"])
        last = float(price["price"])
        bid_qty = float(book["bidQty"])
        ask_qty = float(book["askQty"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Binance quote payload contains invalid numeric fields.") from exc

    values = (bid, ask, last, bid_qty, ask_qty)
    if any(not (value > 0 and value < float("inf")) for value in values):
        raise ValueError("Binance quote contains non-positive or non-finite values.")
    if bid > ask:
        raise ValueError("Binance returned a crossed best bid/ask.")

    received_at = datetime.now(timezone.utc)
    quote = Quote(
        asset=Asset(symbol=pair, asset_class=AssetClass.CRYPTO, venue="binance-spot"),
        bid=bid,
        ask=ask,
        last=last,
        timestamp=received_at,
        source="binance_spot_public_rest",
        is_live=True,
        metadata={
            "receipt_timestamp": received_at.isoformat(),
            "bid_quantity": bid_qty,
            "ask_quantity": ask_qty,
            # This is top-of-book size imbalance only, not full-depth order flow.
            "orderbook_imbalance": (bid_qty - ask_qty) / (bid_qty + ask_qty)
                if bid_qty + ask_qty > 0 else None,
            "imbalance_source": "top_of_book_bid_ask_quantity",
            "price_semantics": "last_trade_price",
            "sequence_semantics": "local_poll_counter_not_exchange_sequence",
        },
    )
    event_id = f"binance-spot:{pair}:{sequence}:{received_at.timestamp():.6f}"
    return MarketEvent(event_id=event_id, sequence=sequence, quote=quote)


def collect_binance_spot_events(
    symbol: str = "BTCUSDT",
    count: int = 10,
    interval_seconds: float = 1.0,
    *,
    http_get: Callable = requests.get,
    sleep: Callable = time.sleep,
) -> list[MarketEvent]:
    """Collect sequential public quote snapshots; does not execute or place orders."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 20:
        raise ValueError("count must be an integer between 1 and 20.")
    if not (interval_seconds >= 0.5 and interval_seconds < 60):
        raise ValueError("interval_seconds must be between 0.5 and 60.")
    events = []
    for sequence in range(1, count + 1):
        if sequence > 1:
            sleep(interval_seconds)
        events.append(
            fetch_binance_spot_event(symbol, sequence, http_get=http_get)
        )
    return events


def run_binance_spot_paper_cycles(
    coordinator,
    symbol: str = "BTCUSDT",
    count: int = 10,
    interval_seconds: float = 1.0,
    *,
    http_get: Callable = requests.get,
    sleep: Callable = time.sleep,
) -> dict:
    """Poll and immediately route each public quote through the paper quality gate."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 20:
        raise ValueError("count must be an integer between 1 and 20.")
    if not (interval_seconds >= 0.5 and interval_seconds < 60):
        raise ValueError("interval_seconds must be between 0.5 and 60.")
    results = []
    price_history = []
    for sequence in range(1, count + 1):
        if sequence > 1:
            sleep(interval_seconds)
        event = fetch_binance_spot_event(symbol, sequence, http_get=http_get)
        # Expose observed multi-poll returns with explicit polling semantics.
        price_history.append(event.quote.last)
        event.quote.metadata["return_lookbacks"] = {}
        for horizon in (1, 5, 10):
            if len(price_history) > horizon:
                base_price = price_history[-horizon - 1]
                if base_price > 0:
                    event.quote.metadata["return_lookbacks"][f"poll_{horizon}"] = (
                        event.quote.last - base_price
                    ) / base_price
        if "poll_1" in event.quote.metadata["return_lookbacks"]:
            event.quote.metadata["return_lookback"] = event.quote.metadata["return_lookbacks"]["poll_1"]
            event.quote.metadata["return_lookback_semantics"] = "one_poll_interval"
        # Sample standard deviation of the latest five observed one-poll
        # returns. This is poll-interval volatility, not annualized volatility.
        if len(price_history) >= 6:
            recent_returns = [
                (price_history[index] - price_history[index - 1]) / price_history[index - 1]
                for index in range(len(price_history) - 5, len(price_history))
                if price_history[index - 1] > 0
            ]
            if len(recent_returns) == 5:
                event.quote.metadata["realized_volatility"] = statistics.stdev(recent_returns)
                event.quote.metadata["realized_volatility_semantics"] = (
                    "sample_stddev_of_five_one_poll_returns_not_annualized"
                )
        # Run a read-only per-engine diagnostic alongside the paper cycle so
        # missing inputs and consensus failures are visible instead of inferred
        # from a zero-order result. Signal engines are evaluated without routing
        # orders here; the coordinator remains the sole execution path.
        engine_diagnostics = []
        engine_map = getattr(getattr(coordinator, "engine", None), "signal_engines", {})
        diagnostic_signals = []
        for engine_name, signal_engine in sorted(engine_map.items()):
            engine_signals = signal_engine.evaluate([event.quote])
            diagnostic_signals.extend(engine_signals)
            no_signal_reason = None
            if not engine_signals:
                metadata = event.quote.metadata
                if engine_name == "momentum":
                    lookbacks = metadata.get("return_lookbacks")
                    raw_return = metadata.get("return_lookback")
                    if isinstance(lookbacks, dict) and lookbacks:
                        raw_return = next((lookbacks[key] for key in ("poll_10", "poll_5", "poll_1") if key in lookbacks), raw_return)
                    if raw_return is None:
                        no_signal_reason = "missing_input: observed polling return is not available yet"
                    else:
                        try:
                            threshold = signal_engine.config.min_abs_return
                            no_signal_reason = f"below_threshold: absolute return {abs(float(raw_return)):.6%} is below {threshold:.6%}"
                        except (TypeError, ValueError, AttributeError):
                            no_signal_reason = "invalid_input: polling return is not numeric"
                elif engine_name == "volatility":
                    raw_vol = metadata.get("realized_volatility")
                    if raw_vol is None:
                        no_signal_reason = "missing_input: five one-poll returns are not available yet"
                    else:
                        try:
                            if float(raw_vol) < signal_engine.config.elevated_threshold:
                                no_signal_reason = f"below_threshold: realized volatility {float(raw_vol):.6%} is below {signal_engine.config.elevated_threshold:.6%}"
                            elif signal_engine.config.directional_breakout_required and metadata.get("volatility_breakout_direction") not in {"buy", "sell"}:
                                no_signal_reason = "missing_direction: elevated volatility has no explicit breakout direction"
                            else:
                                no_signal_reason = "no_signal: volatility conditions did not produce a directional signal"
                        except (TypeError, ValueError):
                            no_signal_reason = "invalid_input: realized volatility is not numeric"
                elif engine_name == "whale_flow":
                    event_data = metadata.get("large_flow_event")
                    no_signal_reason = ("missing_input: verified large_flow_event is not supplied"
                                        if not isinstance(event_data, dict) else
                                        "unverified_or_incomplete_input: event needs verified=true, buy/sell direction, valid scores, source and event_id")
                elif engine_name == "arbitrage":
                    no_signal_reason = "missing_input: requires at least two venues plus cost, depth and two-leg readiness fields"
                elif engine_name == "order_flow":
                    imbalance = metadata.get("orderbook_imbalance")
                    if imbalance is None:
                        no_signal_reason = "missing_input: top-of-book imbalance or aggressive trade volumes are unavailable"
                    else:
                        try:
                            no_signal_reason = f"below_threshold_or_quality_gate: imbalance={float(imbalance):.6f}; minimum={signal_engine.config.min_imbalance:.6f}, spread must be <= {signal_engine.config.max_spread_pct:.6%}"
                        except (TypeError, ValueError, AttributeError):
                            no_signal_reason = "invalid_input: order-flow imbalance is not numeric"
                else:
                    no_signal_reason = "no_signal: engine returned no signal; no engine-specific diagnostic is defined"
            engine_diagnostics.append({
                "engine": engine_name,
                "signals": [
                    {
                        "side": signal.side.value,
                        "confidence": signal.confidence,
                        "strength": signal.strength,
                        "rationale": signal.rationale,
                    }
                    for signal in engine_signals
                ],
                "status": "signal" if engine_signals else "no_signal",
                "no_signal_reason": no_signal_reason,
            })
        routed_diagnostics = (
            coordinator.engine.router.route(diagnostic_signals)
            if engine_map else []
        )
        cycle_result = coordinator.run_events(
            f"public-binance:{symbol.upper()}:{event.event_id}", [event]
        )
        cycle_result["signal_diagnostics"] = {
            "engines": engine_diagnostics,
            "raw_signal_count": len(diagnostic_signals),
            "consensus_signal_count": len(routed_diagnostics),
            "consensus_engines": sorted({signal.engine for signal in routed_diagnostics}),
            "router_diagnostics": (
                coordinator.engine.router.diagnose(diagnostic_signals)
                if getattr(getattr(coordinator, "engine", None), "router", None) is not None
                else []
            ),
        }
        results.append(cycle_result)
    monitor = coordinator.monitor()
    return {
        "symbol": symbol.upper(),
        "cycles": results,
        "monitor": monitor,
        "source": "Binance Spot public REST market-data endpoints",
        "sequence_semantics": "local polling counter; not an exchange sequence",
        "signal_input_coverage": {
            "top_of_book_imbalance": "available from best bid/ask quantities; not full order-book depth",
            "return_lookback": "available after the first poll; one-interval price change only",
            "realized_volatility": "sample standard deviation of five one-poll returns after six price snapshots; not annualized",
            "large_flow_event": "not supplied by this adapter",
            "cross_venue_depth_and_costs": "not supplied by this adapter",
        },
    }
