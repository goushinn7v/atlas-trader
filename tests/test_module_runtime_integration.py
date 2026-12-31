"""End-to-end paper-only integration coverage for the six signal modules."""
from atlas.core import EngineConfig, PaperTradingEngine
from atlas.engines.arbitrage import ArbitrageEngine
from atlas.engines.momentum import MomentumEngine
from atlas.engines.order_flow import OrderFlowEngine
from atlas.engines.router import SignalRouter
from atlas.engines.volatility import VolatilityEngine
from atlas.engines.whale import WhaleFlowEngine
from atlas.execution import PaperExecutionCoordinator
from atlas.models import Asset, AssetClass, Quote
from atlas.orders import PaperOrderManager
from atlas.paper_broker import PaperBroker
from atlas.risk import RiskConfig, RiskManager


def _quotes():
    asset_a = Asset(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO, venue="venue-a")
    asset_b = Asset(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO, venue="venue-b")
    common = {
        "return_lookback": 0.025,
        "realized_volatility": 0.04,
        "volatility_breakout_direction": "buy",
        "orderbook_imbalance": 0.45,
        "large_flow_event": {
            "verified": True, "event_id": "integration-whale-001",
            "source": "synthetic-integration-fixture", "direction": "buy",
            "confidence": 0.75, "notional_score": 0.8,
        },
    }
    return [
        Quote(asset=asset_a, bid=99.8, ask=100.0, last=99.9, volume=5000,
              source="synthetic-integration-fixture", is_live=False,
              metadata={**common, "estimated_total_cost_pct": 0.001,
                        "depth_sufficient": True, "two_leg_executable": True}),
        Quote(asset=asset_b, bid=100.8, ask=101.0, last=100.9, volume=5000,
              source="synthetic-integration-fixture", is_live=False,
              metadata={**common, "estimated_total_cost_pct": 0.001,
                        "depth_sufficient": True, "two_leg_executable": True}),
    ]


def _coordinator():
    broker = PaperBroker(starting_cash=10_000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    engine = PaperTradingEngine(
        manager,
        RiskManager(RiskConfig(
            max_trade_notional=1_000,
            max_gross_exposure=5_000,
            max_open_positions=5,
            min_confidence=0.2,
        )),
        router=SignalRouter(min_confidence=0.2, min_engines=2),
        config=EngineConfig(default_quantity=1, auto_fill_paper_orders=True),
    )
    for module in (
        OrderFlowEngine(), MomentumEngine(), VolatilityEngine(),
        WhaleFlowEngine(), ArbitrageEngine(min_net_edge=0.002),
    ):
        engine.register_signal_engine(module)
    return PaperExecutionCoordinator(engine), manager, broker


def test_all_five_signal_producers_route_through_risk_to_paper_fill():
    coordinator, manager, broker = _coordinator()
    result = coordinator.run_cycle("module-integration-001", _quotes())

    assert result["signals_count"] >= 5  # multiple quotes may produce multiple signals per module
    assert result["routed_signals_count"] >= 5  # router deduplicates by module, not by quote
    assert result["submitted_count"] == 1
    assert result["fills_count"] == 1
    assert result["mode"] == "paper_only"
    assert result["reconciliation"]["matches"] is True
    assert manager.reconcile()["matches"] is True
    assert len(broker.fills) == 1
    assert broker.portfolio().positions[0].asset.symbol == "BTCUSDT"
    order = manager.list_orders()[0]
    assert set(order.request.signal_engine.split(",")) == {
        "order_flow", "momentum", "volatility", "whale_flow", "arbitrage"
    }


def test_module_integration_cycle_is_idempotent():
    coordinator, manager, broker = _coordinator()
    first = coordinator.run_cycle("module-integration-idempotent", _quotes())
    second = coordinator.run_cycle("module-integration-idempotent", _quotes())

    assert second == first
    assert len(manager.list_orders()) == 1
    assert len(broker.fills) == 1
    assert coordinator.monitor()["cycles_completed"] == 1



def test_engine_rejects_crossed_quote_before_signal_or_order_processing():
    import pytest

    coordinator, manager, broker = _coordinator()
    quotes = _quotes()
    quotes[0].bid = 101.0
    quotes[0].ask = 100.0

    with pytest.raises(ValueError, match="Crossed market quote rejected"):
        coordinator.run_cycle("crossed-market-must-not-trade", quotes)

    assert manager.list_orders() == []
    assert broker.fills == []
