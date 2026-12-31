"""Acceptance tests for paper execution coordination and monitoring."""
import pytest

from atlas.core import EngineConfig, PaperTradingEngine
from atlas.engines.base import SignalEngine
from atlas.engines.router import SignalRouter
from atlas.models import Asset, AssetClass, Quote, Side, Signal
from atlas.orders import PaperOrderManager
from atlas.paper_broker import PaperBroker
from atlas.risk import RiskConfig, RiskManager
from atlas.execution import PaperExecutionCoordinator


class _BuySignal(SignalEngine):
    name = "coordinator-test"

    def evaluate(self, quotes):
        return [
            Signal(engine=self.name, asset=q.asset, side=Side.BUY,
                   confidence=0.95, strength=1.0, rationale="deterministic test")
            for q in quotes
        ]


def _coordinator():
    broker = PaperBroker(starting_cash=10_000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    engine = PaperTradingEngine(
        manager,
        RiskManager(RiskConfig(max_trade_notional=1_000,
                               max_gross_exposure=5_000,
                               min_confidence=0.2)),
        router=SignalRouter(min_confidence=0.2, min_engines=1),
        config=EngineConfig(default_quantity=1, auto_fill_paper_orders=True),
    )
    engine.register_signal_engine(_BuySignal())
    asset = Asset(symbol="BTCUSDT", asset_class=AssetClass.CRYPTO, venue="paper")
    quote = Quote(asset=asset, bid=99.9, ask=100.1, last=100,
                  source="unit-test", is_live=False)
    return PaperExecutionCoordinator(engine), manager, broker, [quote]


def test_cycle_executes_only_on_paper_ledger_and_reconciles():
    coordinator, manager, broker, quotes = _coordinator()
    result = coordinator.run_cycle("cycle-001", quotes)
    assert result["mode"] == "paper_only"
    assert result["status"] == "healthy"
    assert result["submitted_count"] == 1
    assert result["fills_count"] == 1
    assert broker.portfolio().positions[0].quantity == 1
    assert manager.reconcile()["matches"] is True


def test_repeated_cycle_id_is_idempotent():
    coordinator, manager, broker, quotes = _coordinator()
    first = coordinator.run_cycle("cycle-001", quotes)
    second = coordinator.run_cycle("cycle-001", quotes)
    assert second == first
    assert len(manager.list_orders()) == 1
    assert len(broker.fills) == 1
    assert coordinator.monitor()["cycles_completed"] == 1


def test_monitor_reports_portfolio_and_audit_events():
    coordinator, _, broker, quotes = _coordinator()
    coordinator.run_cycle("cycle-001", quotes)
    health = coordinator.monitor()
    assert health["status"] == "healthy"
    assert health["orders_total"] == 1
    assert health["fills_total"] == 1
    assert health["portfolio"].equity == 10_000
    assert health["events"][0]["event"] == "cycle_completed"


def test_cycle_id_required():
    coordinator, _, _, quotes = _coordinator()
    with pytest.raises(ValueError, match="cycle_id"):
        coordinator.run_cycle(" ", quotes)
