from datetime import date
from atlas.models import Asset, AssetClass, Side, OrderRequest, Signal
from atlas.paper_broker import PaperBroker
from atlas.risk import RiskManager, RiskConfig
from atlas.engines.router import SignalRouter


def asset(symbol="TEST"):
    return Asset(symbol=symbol, asset_class=AssetClass.STOCK, venue="paper")


def test_paper_buy_and_portfolio():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    order = OrderRequest(asset=asset(), side=Side.BUY, quantity=2,
                         reference_price=100, signal_engine="test", confidence=0.9)
    broker.execute(order)
    p = broker.portfolio()
    assert p.cash == 9800
    assert len(p.positions) == 1
    assert p.equity == 10000


def test_risk_rejects_oversized_trade():
    broker = PaperBroker(starting_cash=10000)
    order = OrderRequest(asset=asset(), side=Side.BUY, quantity=20,
                         reference_price=100, signal_engine="test", confidence=0.9)
    rm = RiskManager(RiskConfig(max_trade_notional=500))
    ok, reason = rm.approve(order, broker.portfolio())
    assert not ok
    assert "max_trade_notional" in reason


def test_router_rejects_conflicting_signals():
    a = asset()
    signals = [
        Signal(engine="momentum", asset=a, side=Side.BUY, confidence=0.9, strength=0.9, rationale="x"),
        Signal(engine="whale_flow", asset=a, side=Side.SELL, confidence=0.9, strength=0.9, rationale="y"),
    ]
    assert SignalRouter(min_confidence=0.1, min_engines=1).route(signals) == []


def test_demo_rerun_does_not_duplicate_orders():
    from atlas.demo import run_demo
    broker = PaperBroker(starting_cash=100000, slippage_bps=5, fee_rate=0.001)
    risk = RiskManager(RiskConfig(max_trade_notional=500, max_gross_exposure=5000,
                                  max_open_positions=5, min_confidence=0.20,
                                  max_daily_loss_pct=0.02))
    run_demo(broker, risk)
    first_fill_count = len(broker.fills)
    first_positions = {p.asset.symbol: p.quantity for p in broker.portfolio().positions}
    second = run_demo(broker, risk)
    assert first_fill_count == 6
    assert len(second["fills"]) == 0
    assert len(broker.fills) == first_fill_count
    assert {p.asset.symbol: p.quantity for p in broker.portfolio().positions} == first_positions
    assert len(second["rejected"]) == 6
    assert all("Duplicate order" in row["reason"] for row in second["rejected"])


def test_daily_loss_circuit_breaker_blocks_buys_but_allows_sells():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    risk = RiskManager(RiskConfig(max_trade_notional=1000, max_gross_exposure=5000,
                                  max_open_positions=5, min_confidence=0.1,
                                  max_daily_loss_pct=0.02))
    buy = OrderRequest(asset=asset(), side=Side.BUY, quantity=10,
                       reference_price=100, signal_engine="test", confidence=0.9)
    assert risk.approve(buy, broker.portfolio(), today=date(2026, 12, 30))[0]
    broker.execute(buy)
    broker.positions["stock:TEST"].market_price = 70.0
    blocked, reason = risk.approve(buy, broker.portfolio(), today=date(2026, 12, 30))
    assert not blocked
    assert "circuit breaker" in reason.lower()
    assert risk.circuit_breaker_tripped
    sell = buy.model_copy(update={"side": Side.SELL})
    allowed, _ = risk.approve(sell, broker.portfolio(), today=date(2026, 12, 30))
    assert allowed



def test_historical_market_data_rejects_invalid_inputs():
    from atlas.market_data import fetch_historical_daily, fetch_binance_daily, fetch_stooq_daily
    from datetime import date
    import pytest

    with pytest.raises(ValueError):
        fetch_binance_daily("BTC/USDT", date(2024, 1, 1), date(2024, 2, 1))
    with pytest.raises(ValueError):
        fetch_stooq_daily("../AAPL", date(2024, 1, 1), date(2024, 2, 1))
    with pytest.raises(ValueError):
        fetch_historical_daily("unknown", "AAPL", date(2024, 1, 1), date(2024, 2, 1))


# End-to-end orchestration acceptance tests for the unified paper core.
import pytest
from atlas.core import EngineConfig, PaperTradingEngine
from atlas.engines.base import SignalEngine
from atlas.orders import OrderStatus, PaperOrderManager


class FixedSignalEngine(SignalEngine):
    def __init__(self, name, side=Side.BUY, confidence=0.9):
        self.name, self.side, self.confidence = name, side, confidence

    def evaluate(self, quotes):
        return [Signal(engine=self.name, asset=q.asset, side=self.side,
                       confidence=self.confidence, strength=1.0,
                       rationale="deterministic integration test") for q in quotes]


def make_core(auto_fill=False, max_notional=1000):
    broker = PaperBroker(starting_cash=10_000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    engine = PaperTradingEngine(
        manager,
        RiskManager(RiskConfig(max_trade_notional=max_notional,
                               max_gross_exposure=5_000, min_confidence=0.2)),
        router=SignalRouter(min_confidence=0.2, min_engines=2),
        config=EngineConfig(default_quantity=1, auto_fill_paper_orders=auto_fill),
    )
    engine.register_signal_engine(FixedSignalEngine("alpha"))
    engine.register_signal_engine(FixedSignalEngine("beta"))
    return engine, manager, broker


def make_quote(price=100):
    from atlas.models import Quote
    return Quote(asset=asset("BTCUSDT").model_copy(update={"asset_class": AssetClass.CRYPTO}),
                 bid=price - 0.1, ask=price + 0.1, last=price,
                 source="unit-test", is_live=False)


def test_strategy_registry_can_register_enable_disable():
    engine, _, _ = make_core()
    engine.strategies.register(FixedSignalEngine("optional"), enabled=False)
    assert engine.strategies.evaluate([make_quote()]) == []
    engine.strategies.enable("optional")
    assert len(engine.strategies.evaluate([make_quote()])) == 1
    engine.strategies.disable("optional")
    assert engine.strategies.evaluate([make_quote()]) == []


def test_end_to_end_signal_risk_order_and_reconciliation():
    engine, manager, broker = make_core()
    result = engine.process([make_quote()])
    assert result["mode"] == "paper_only"
    assert len(result["signals"]) == 2
    assert len(result["routed_signals"]) == 2
    assert len(result["submitted_orders"]) == 1
    assert result["submitted_orders"][0].status == OrderStatus.SUBMITTED
    assert broker.fills == []
    assert result["reconciliation"]["matches"] is True
    assert manager.list_orders() == result["submitted_orders"]


def test_opt_in_paper_autofill_updates_ledger_and_position():
    engine, manager, broker = make_core(auto_fill=True)
    result = engine.process([make_quote()])
    assert len(result["fills"]) == 1
    assert len(broker.fills) == 1
    assert broker.portfolio().positions[0].quantity == 1
    assert manager.reconcile()["matches"] is True


def test_risk_rejection_prevents_order_submission():
    engine, manager, broker = make_core(auto_fill=True, max_notional=50)
    result = engine.process([make_quote()])
    assert result["submitted_orders"] == []
    assert result["fills"] == []
    assert len(result["rejected"]) == 1
    assert manager.list_orders() == []
    assert broker.fills == []


def test_conflicting_signal_directions_are_vetoed():
    engine, manager, broker = make_core()
    engine.register_signal_engine(FixedSignalEngine("seller", side=Side.SELL))
    result = engine.process([make_quote()])
    assert result["routed_signals"] == []
    assert result["submitted_orders"] == []
    assert manager.list_orders() == []
    assert broker.fills == []


def test_duplicate_engine_registration_and_empty_quotes_rejected():
    engine, _, _ = make_core()
    with pytest.raises(ValueError, match="already registered"):
        engine.register_signal_engine(FixedSignalEngine("alpha"))
    with pytest.raises(ValueError, match="At least one quote"):
        engine.process([])
