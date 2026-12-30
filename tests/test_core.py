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
