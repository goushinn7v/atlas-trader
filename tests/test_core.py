from atlas.models import Asset, AssetClass, Side, OrderRequest, Signal
from atlas.paper_broker import PaperBroker
from atlas.risk import RiskManager, RiskConfig
from atlas.engines.router import SignalRouter

def asset():
    return Asset(symbol="TEST", asset_class=AssetClass.STOCK, venue="paper")

def test_paper_buy_and_portfolio():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    order = OrderRequest(asset=asset(), side=Side.BUY, quantity=2, reference_price=100, signal_engine="test", confidence=0.9)
    broker.execute(order)
    p = broker.portfolio()
    assert p.cash == 9800
    assert len(p.positions) == 1
    assert p.equity == 10000

def test_risk_rejects_oversized_trade():
    broker = PaperBroker(starting_cash=10000)
    order = OrderRequest(asset=asset(), side=Side.BUY, quantity=20, reference_price=100, signal_engine="test", confidence=0.9)
    rm = RiskManager(RiskConfig(max_trade_notional=500))
    ok, reason = rm.approve(order, broker.portfolio())
    assert not ok
    assert "max_trade_notional" in reason

def test_router_rejects_conflicting_signals():
    a = asset()
    signals = [Signal(engine="momentum", asset=a, side=Side.BUY, confidence=0.9, strength=0.9, rationale="x"), Signal(engine="whale_flow", asset=a, side=Side.SELL, confidence=0.9, strength=0.9, rationale="y")]
    assert SignalRouter(min_confidence=0.1, min_engines=1).route(signals) == []
