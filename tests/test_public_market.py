from datetime import datetime, timezone

import pytest

from atlas.market_replay import MarketDataQualityGate
from atlas.public_market import collect_binance_spot_events, fetch_binance_spot_event


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def _fake_get(url, params, headers, timeout):
    symbol = params["symbol"]
    if url.endswith("/bookTicker"):
        return FakeResponse({
            "symbol": symbol, "bidPrice": "60000.0", "bidQty": "1.2",
            "askPrice": "60001.0", "askQty": "0.8",
        })
    return FakeResponse({"symbol": symbol, "price": "60000.5"})


def test_public_binance_event_is_timestamped_and_validated():
    event = fetch_binance_spot_event("btcusdt", 1, http_get=_fake_get)

    assert event.sequence == 1
    assert event.quote.asset.symbol == "BTCUSDT"
    assert event.quote.asset.venue == "binance-spot"
    assert event.quote.source == "binance_spot_public_rest"
    assert event.quote.is_live is True
    assert event.quote.bid == 60000.0
    assert event.quote.ask == 60001.0
    assert event.quote.last == 60000.5
    assert event.quote.timestamp.tzinfo is not None
    assert event.quote.metadata["orderbook_imbalance"] == pytest.approx(0.2)
    assert event.quote.metadata["imbalance_source"] == "top_of_book_bid_ask_quantity"


def test_ten_public_snapshots_pass_quality_gate_in_sequence():
    events = collect_binance_spot_events(
        "BTCUSDT", count=10, interval_seconds=0.5,
        http_get=_fake_get, sleep=lambda _seconds: None,
    )
    gate = MarketDataQualityGate()
    for event in events:
        accepted, reason = gate.accept(event, now=datetime.now(timezone.utc))
        assert accepted, reason

    snapshot = gate.snapshot()
    assert snapshot["accepted_count"] == 10
    assert snapshot["rejected_count"] == 0
    assert snapshot["last_sequence"] == 10
    assert snapshot["healthy"] is True


def test_public_quote_rejects_crossed_book():
    def crossed_get(url, params, headers, timeout):
        if url.endswith("/bookTicker"):
            return FakeResponse({
                "symbol": "BTCUSDT", "bidPrice": "60002",
                "bidQty": "1", "askPrice": "60001", "askQty": "1",
            })
        return FakeResponse({"symbol": "BTCUSDT", "price": "60001.5"})

    with pytest.raises(ValueError, match="crossed"):
        fetch_binance_spot_event("BTCUSDT", 1, http_get=crossed_get)


@pytest.mark.parametrize("symbol", ["", "../BTCUSDT", "BTC-USDT"])
def test_public_quote_rejects_invalid_symbol(symbol):
    with pytest.raises(ValueError, match="symbol"):
        fetch_binance_spot_event(symbol, 1, http_get=_fake_get)


def test_ten_live_poll_events_are_forwarded_one_by_one_to_paper_coordinator():
    from atlas.public_market import run_binance_spot_paper_cycles

    class FakeCoordinator:
        def __init__(self):
            self.events = []

        def run_events(self, cycle_id, events):
            self.events.append((cycle_id, events[0]))
            return {
                "timestamp": events[0].quote.timestamp.isoformat(),
                "quotes_received": 1,
                "signals_count": 0,
                "submitted_count": 0,
                "fills_count": 0,
                "status": "healthy",
            }

        def monitor(self):
            gate = MarketDataQualityGate()
            for _, event in self.events:
                accepted, reason = gate.accept(event, now=datetime.now(timezone.utc))
                assert accepted, reason
            return {
                "cycles_completed": len(self.events),
                "market_data_quality": gate.snapshot(),
                "reconciliation": {"matches": True},
            }

    coordinator = FakeCoordinator()
    result = run_binance_spot_paper_cycles(
        coordinator, count=10, interval_seconds=0.5,
        http_get=_fake_get, sleep=lambda _seconds: None,
    )

    assert len(result["cycles"]) == 10
    assert len(coordinator.events) == 10
    assert result["monitor"]["market_data_quality"]["accepted_count"] == 10
    assert result["sequence_semantics"].startswith("local polling counter")
    assert "five one-poll returns" in result["signal_input_coverage"]["realized_volatility"]
    assert result["signal_input_coverage"]["large_flow_event"] == "not supplied by this adapter"
    assert "return_lookback" not in coordinator.events[0][1].quote.metadata
    assert coordinator.events[1][1].quote.metadata["return_lookback"] == pytest.approx(0.0)


def test_public_paper_cycle_exposes_per_engine_and_consensus_diagnostics():
    from types import SimpleNamespace
    from atlas.engines.order_flow import OrderFlowEngine
    from atlas.engines.router import SignalRouter
    from atlas.public_market import run_binance_spot_paper_cycles

    class DiagnosticCoordinator:
        def __init__(self):
            self.engine = SimpleNamespace(
                signal_engines={"order_flow": OrderFlowEngine()},
                router=SignalRouter(min_confidence=0.55, min_engines=1),
            )

        def run_events(self, cycle_id, events):
            return {"cycle_id": cycle_id, "signals_count": 0, "status": "healthy"}

        def monitor(self):
            return {"cycles_completed": 1}

    def imbalanced_get(url, params, headers, timeout):
        symbol = params["symbol"]
        if url.endswith("/bookTicker"):
            return FakeResponse({
                "symbol": symbol, "bidPrice": "60000.0", "bidQty": "9",
                "askPrice": "60001.0", "askQty": "1",
            })
        return FakeResponse({"symbol": symbol, "price": "60000.5"})

    result = run_binance_spot_paper_cycles(
        DiagnosticCoordinator(), count=1, http_get=imbalanced_get,
        sleep=lambda _seconds: None,
    )
    diagnostic = result["cycles"][0]["signal_diagnostics"]
    assert diagnostic["raw_signal_count"] == 1
    assert diagnostic["consensus_signal_count"] == 1
    assert diagnostic["consensus_engines"] == ["order_flow"]
    assert diagnostic["engines"][0]["status"] == "signal"

    assert diagnostic["engines"][0]["no_signal_reason"] is None

    def balanced_get(url, params, headers, timeout):
        symbol = params["symbol"]
        if url.endswith("/bookTicker"):
            return FakeResponse({
                "symbol": symbol, "bidPrice": "60000.0", "bidQty": "1",
                "askPrice": "60001.0", "askQty": "1",
            })
        return FakeResponse({"symbol": symbol, "price": "60000.5"})

    balanced = run_binance_spot_paper_cycles(
        DiagnosticCoordinator(), count=1, http_get=balanced_get,
        sleep=lambda _seconds: None,
    )
    balanced_engine = balanced["cycles"][0]["signal_diagnostics"]["engines"][0]
    assert balanced_engine["status"] == "no_signal"
    assert balanced_engine["no_signal_reason"].startswith("below_threshold_or_quality_gate:")



def test_public_polling_exposes_explicit_multi_horizon_returns():
    prices = iter([60000.0, 60010.0, 60020.0, 60030.0, 60040.0, 60200.0])

    def trending_get(url, params, headers, timeout):
        symbol = params["symbol"]
        if url.endswith("/bookTicker"):
            return FakeResponse({
                "symbol": symbol, "bidPrice": "60000.0", "bidQty": "1",
                "askPrice": "60001.0", "askQty": "1",
            })
        return FakeResponse({"symbol": symbol, "price": str(next(prices))})

    from atlas.public_market import run_binance_spot_paper_cycles

    class CaptureCoordinator:
        def __init__(self):
            self.quotes = []

        def run_events(self, cycle_id, events):
            self.quotes.append(events[0].quote)
            return {"signals_count": 0, "status": "healthy"}

        def monitor(self):
            return {"cycles_completed": len(self.quotes)}

    coordinator = CaptureCoordinator()
    run_binance_spot_paper_cycles(
        coordinator, count=6, interval_seconds=0.5,
        http_get=trending_get, sleep=lambda _seconds: None,
    )
    final = coordinator.quotes[-1]
    assert final.metadata["return_lookbacks"]["poll_1"] == pytest.approx(160 / 60040)
    assert final.metadata["return_lookbacks"]["poll_5"] == pytest.approx(200 / 60000)



def test_public_polling_exposes_non_annualized_rolling_volatility():
    prices = iter([60000.0, 60000.0, 60600.0, 60000.0, 60600.0, 60000.0])

    def volatile_get(url, params, headers, timeout):
        symbol = params["symbol"]
        if url.endswith("/bookTicker"):
            return FakeResponse({
                "symbol": symbol, "bidPrice": "60000.0", "bidQty": "1",
                "askPrice": "60001.0", "askQty": "1",
            })
        return FakeResponse({"symbol": symbol, "price": str(next(prices))})

    from atlas.public_market import run_binance_spot_paper_cycles

    class CaptureCoordinator:
        def __init__(self):
            self.quotes = []

        def run_events(self, cycle_id, events):
            self.quotes.append(events[0].quote)
            return {"signals_count": 0, "status": "healthy"}

        def monitor(self):
            return {"cycles_completed": len(self.quotes)}

    coordinator = CaptureCoordinator()
    run_binance_spot_paper_cycles(
        coordinator, count=6, interval_seconds=0.5,
        http_get=volatile_get, sleep=lambda _seconds: None,
    )
    final = coordinator.quotes[-1]
    assert final.metadata["realized_volatility"] > 0
    assert final.metadata["realized_volatility_semantics"].startswith("sample_stddev")

def test_websocket_depth_trade_event_uses_top_five_depth_and_public_trade():
    from atlas.public_websocket import build_binance_depth_trade_event

    event = build_binance_depth_trade_event(
        "BTCUSDT", 1,
        {
            "e": "depthUpdate", "s": "BTCUSDT", "E": 1735689600000,
            "b": [["60000", "3"], ["59999", "2"]],
            "a": [["60001", "1"], ["60002", "1"]],
        },
        {"e": "trade", "s": "BTCUSDT", "T": 1735689600001, "p": "60000.5", "t": 42},
    )

    assert event.sequence == 1
    assert event.quote.source == "binance_spot_public_websocket_depth5_trade"
    assert event.quote.bid == 60000
    assert event.quote.ask == 60001
    assert event.quote.last == 60000.5
    assert event.quote.metadata["depth_levels"] == 2
    assert event.quote.metadata["orderbook_imbalance"] == pytest.approx(3 / 7)
    assert event.quote.metadata["depth_semantics"] == "partial_depth5_snapshot_not_full_order_book"
    assert event.quote.metadata["trade_id"] == 42


def test_websocket_collector_pairs_new_depth_and_trade_updates_and_closes():
    import json
    from atlas.public_websocket import collect_binance_spot_websocket_events

    messages = [
        {"data": {"e": "depthUpdate", "s": "BTCUSDT", "E": 1735689600000,
                  "b": [["60000", "3"]], "a": [["60001", "1"]]}},
        {"data": {"e": "trade", "s": "BTCUSDT", "T": 1735689600001, "p": "60000.5", "t": 1}},
        {"data": {"e": "depthUpdate", "s": "BTCUSDT", "E": 1735689601000,
                  "b": [["60000", "4"]], "a": [["60001", "1"]]}},
        {"data": {"e": "trade", "s": "BTCUSDT", "T": 1735689601001, "p": "60000.7", "t": 2}},
    ]

    class FakeConnection:
        def __init__(self):
            self.closed = False

        def recv(self):
            return json.dumps(messages.pop(0))

        def close(self):
            self.closed = True

    connection = FakeConnection()
    def factory(url, timeout, enable_multithread):
        assert "btcusdt@depth5@100ms" in url
        assert "btcusdt@trade" in url
        assert timeout > 0
        return connection

    events = collect_binance_spot_websocket_events(
        "BTCUSDT", count=2, websocket_factory=factory
    )
    assert [event.sequence for event in events] == [1, 2]
    assert [event.quote.last for event in events] == [60000.5, 60000.7]
    assert connection.closed


def test_websocket_event_rejects_mismatched_symbol_and_crossed_book():
    from atlas.public_websocket import build_binance_depth_trade_event

    depth = {"e": "depthUpdate", "s": "ETHUSDT", "E": 1735689600000,
             "b": [["60002", "1"]], "a": [["60001", "1"]]}
    trade = {"e": "trade", "s": "BTCUSDT", "T": 1735689600001, "p": "60001.5"}
    with pytest.raises(ValueError, match="mismatched"):
        build_binance_depth_trade_event("BTCUSDT", 1, depth, trade)

def test_websocket_paper_cycles_forward_public_events_to_coordinator():
    import json
    from atlas.public_websocket import run_binance_websocket_paper_cycles

    messages = []
    for index in range(2):
        stamp = 1735689600000 + index * 1000
        messages.extend([
            {"data": {"e": "depthUpdate", "s": "BTCUSDT", "E": stamp,
                      "b": [["60000", "3"]], "a": [["60001", "1"]]}},
            {"data": {"e": "trade", "s": "BTCUSDT", "T": stamp + 1,
                      "p": str(60000.5 + index), "t": index + 1}},
        ])

    class FakeConnection:
        def recv(self):
            return json.dumps(messages.pop(0))
        def close(self):
            self.closed = True

    connection = FakeConnection()
    def factory(url, timeout, enable_multithread):
        return connection

    class Coordinator:
        def __init__(self):
            self.received = []
        def run_events(self, cycle_id, events):
            self.received.append(events[0])
            return {"timestamp": events[0].quote.timestamp.isoformat(),
                    "quotes_received": 1, "signals_count": 0,
                    "submitted_count": 0, "fills_count": 0, "status": "healthy"}
        def monitor(self):
            return {"cycles_completed": len(self.received),
                    "market_data_quality": {"accepted_count": len(self.received),
                                             "rejected_count": 0},
                    "reconciliation": {"matches": True}}

    coordinator = Coordinator()
    result = run_binance_websocket_paper_cycles(
        coordinator, count=2, websocket_factory=factory
    )
    assert len(result["cycles"]) == 2
    assert len(coordinator.received) == 2
    assert result["source"].endswith("depth5 + trade streams")
    assert result["cycles"][0]["quotes_received"] == 1
    assert connection.closed



def test_coinbase_product_normalization_and_event_building():
    from atlas.public_coinbase import normalize_product_id, build_coinbase_event
    assert normalize_product_id("BTCUSDT") == "BTC-USD"
    book = {"bids": {60000.0: 3.0, 59999.0: 2.0}, "asks": {60001.0: 1.0, 60002.0: 1.0}}
    event = build_coinbase_event("BTC-USD", 1, book, {
        "price": "60000.5", "trade_id": "abc", "side": "BUY",
        "time": "2026-12-31T11:00:00Z",
    })
    assert event.quote.bid == 60000
    assert event.quote.ask == 60001
    assert event.quote.last == 60000.5
    assert event.quote.metadata["orderbook_imbalance"] == pytest.approx(3 / 7)
    assert event.quote.metadata["trade_id"] == "abc"


def test_coinbase_websocket_subscribes_public_channels_and_forwards_paper_events():
    import json
    from atlas.public_coinbase import collect_coinbase_spot_websocket_events

    class FakeConnection:
        def __init__(self):
            self.sent = []
            self.closed = False
            self.messages = [
                {"channel": "l2_data", "events": [{"type": "snapshot", "product_id": "BTC-USD",
                    "updates": [
                        {"side": "bid", "price_level": "60000", "new_quantity": "3"},
                        {"side": "ask", "price_level": "60001", "new_quantity": "1"}]}]},
                {"channel": "market_trades", "events": [{"type": "update", "trades": [
                    {"product_id": "BTC-USD", "price": "60000.5", "trade_id": "t1",
                     "side": "BUY", "time": "2026-12-31T11:00:00Z"}]}]},
                {"channel": "l2_data", "events": [{"type": "update", "product_id": "BTC-USD",
                    "updates": [{"side": "bid", "price_level": "60000", "new_quantity": "4"}]}]},
                {"channel": "market_trades", "events": [{"type": "update", "trades": [
                    {"product_id": "BTC-USD", "price": "60000.7", "trade_id": "t2",
                     "side": "BUY", "time": "2026-12-31T11:00:01Z"}]}]},
            ]
        def send(self, value):
            self.sent.append(json.loads(value))
        def recv(self):
            return json.dumps(self.messages.pop(0))
        def close(self):
            self.closed = True

    connection = FakeConnection()
    def factory(url, timeout, enable_multithread):
        assert url == "wss://advanced-trade-ws.coinbase.com"
        return connection
    events = collect_coinbase_spot_websocket_events("BTCUSDT", 2, websocket_factory=factory)
    assert [e.quote.last for e in events] == [60000.5, 60000.7]
    assert {m["channel"] for m in connection.sent} == {"level2", "market_trades", "heartbeats"}
    assert all("jwt" not in m for m in connection.sent)
    assert connection.closed


def test_coinbase_quote_freshness_uses_receipt_time_not_delayed_exchange_trade_time():
    from datetime import timedelta
    from atlas.public_coinbase import build_coinbase_event

    delayed_trade_time = (datetime.now(timezone.utc) - timedelta(minutes=2)).isoformat()
    event = build_coinbase_event(
        "BTC-USD", 1,
        {"bids": {60000.0: 3.0}, "asks": {60001.0: 1.0}},
        {"price": "60000.5", "trade_id": "delayed", "time": delayed_trade_time},
    )
    gate = MarketDataQualityGate(max_age_seconds=10)
    accepted, reason = gate.accept(event, now=datetime.now(timezone.utc))

    assert accepted, reason
    assert event.quote.metadata["exchange_trade_timestamp"] == delayed_trade_time
    assert event.quote.metadata["freshness_timestamp_semantics"] == "local_receipt_time_for_quality_gate"


def test_signal_router_diagnoses_independent_engine_and_score_rejections():
    from types import SimpleNamespace
    from atlas.engines.router import SignalRouter

    def signal(engine, confidence, strength, side="buy"):
        return SimpleNamespace(
            engine=engine,
            asset=SimpleNamespace(
                asset_class=SimpleNamespace(value="crypto"),
                symbol="BTC-USD",
            ),
            side=SimpleNamespace(value=side),
            confidence=confidence,
            strength=strength,
            metadata={},
        )

    router = SignalRouter(min_confidence=0.55, min_engines=2)
    one_engine = router.diagnose([signal("order_flow", 0.433, 0.165)])
    assert one_engine[0]["reason"] == "insufficient_independent_engines"
    assert one_engine[0]["score"] == pytest.approx(0.071445)

    two_weak = router.diagnose([
        signal("order_flow", 0.433, 0.165),
        signal("momentum", 0.5, 0.2),
    ])
    assert two_weak[0]["reason"] == "consensus_score_below_threshold"

    approved = router.diagnose([
        signal("order_flow", 0.9, 0.9),
        signal("momentum", 0.9, 0.9),
    ])
    assert approved[0]["reason"] == "approved"


def test_coinbase_engine_no_signal_reasons_are_specific_to_missing_inputs():
    from types import SimpleNamespace
    from atlas.engines.momentum import MomentumEngine
    from atlas.engines.volatility import VolatilityEngine
    from atlas.engines.whale import WhaleFlowEngine
    from atlas.engines.arbitrage import ArbitrageEngine
    from atlas.engines.order_flow import OrderFlowEngine
    from atlas.public_coinbase import _coinbase_no_signal_reason

    quote = SimpleNamespace(
        metadata={
            "orderbook_imbalance": 0.05,
            "realized_volatility": None,
        },
        bid=60000.0, ask=60001.0, last=60000.5,
    )
    assert "no observed polling return history" in _coinbase_no_signal_reason(
        "momentum", MomentumEngine(), quote
    )
    assert "does not supply rolling realized volatility" in _coinbase_no_signal_reason(
        "volatility", VolatilityEngine(), quote
    )
    assert "does not classify or verify large-flow events" in _coinbase_no_signal_reason(
        "whale_flow", WhaleFlowEngine(), quote
    )
    assert "one venue only" in _coinbase_no_signal_reason(
        "arbitrage", ArbitrageEngine(), quote
    )
    assert "below_threshold" in _coinbase_no_signal_reason(
        "order_flow", OrderFlowEngine(), quote
    )


def test_coinbase_paper_cycles_add_only_observed_multi_horizon_history(monkeypatch):
    from types import SimpleNamespace
    import atlas.public_coinbase as coinbase

    book = {"bids": {60000.0: 3.0}, "asks": {60001.0: 1.0}}
    events = [
        coinbase.build_coinbase_event("BTC-USD", i + 1, book, {
            "price": str(price), "trade_id": f"t{i}", "side": "BUY",
            "time": "2026-12-31T11:00:00Z",
        })
        for i, price in enumerate([60000, 60010, 60020, 60030, 60040, 60200])
    ]
    monkeypatch.setattr(coinbase, "collect_coinbase_spot_websocket_events",
                        lambda *args, **kwargs: events)

    class Coordinator:
        def __init__(self):
            self.engine = SimpleNamespace(signal_engines={}, router=None)
            self.seen = []
        def run_events(self, cycle_id, event_list):
            self.seen.append(event_list[0].quote.metadata.copy())
            return {"signals_count": 0, "status": "healthy"}
        def monitor(self):
            return {"cycles_completed": len(self.seen)}

    coordinator = Coordinator()
    result = coinbase.run_coinbase_websocket_paper_cycles(coordinator, count=6)
    assert len(result["cycles"]) == 6
    assert "poll_1" not in coordinator.seen[0]["return_lookbacks"]
    assert coordinator.seen[1]["return_lookbacks"]["poll_1"] == pytest.approx(10 / 60000)
    assert coordinator.seen[5]["return_lookbacks"]["poll_5"] == pytest.approx(200 / 60000)
    assert coordinator.seen[5]["realized_volatility"] > 0
    assert "not_annualized" in coordinator.seen[5]["realized_volatility_semantics"]
