from atlas.models import Asset, AssetClass, Quote, OrderRequest
from atlas.engines.order_flow import OrderFlowEngine
from atlas.engines.momentum import MomentumEngine
from atlas.engines.volatility import VolatilityEngine
from atlas.engines.whale import WhaleFlowEngine
from atlas.engines.arbitrage import ArbitrageEngine
from atlas.engines.router import SignalRouter
from atlas.risk import RiskManager, RiskConfig
from atlas.paper_broker import PaperBroker

def run_demo(broker: PaperBroker):
    quotes = [
        Quote(asset=Asset(symbol="DEMO_STOCK", asset_class=AssetClass.STOCK, venue="demo"), bid=99.99, ask=100.01, last=100.00, volume=100000, source="synthetic-demo", metadata={"return_lookback": 0.025, "realized_volatility": 0.012}),
        Quote(asset=Asset(symbol="DEMO_COIN", asset_class=AssetClass.CRYPTO, venue="demo"), bid=49.99, ask=50.01, last=50.00, volume=200000, source="synthetic-demo", metadata={"return_lookback": 0.018, "realized_volatility": 0.04, "large_flow_event": {"direction": "buy", "confidence": 0.65, "notional_score": 0.7}})
    ]
    engines = [OrderFlowEngine(), MomentumEngine(), VolatilityEngine(), WhaleFlowEngine(), ArbitrageEngine()]
    signals = [s for engine in engines for s in engine.evaluate(quotes)]
    approved = SignalRouter(min_confidence=0.20, min_engines=2).route(signals)
    risk = RiskManager(RiskConfig(max_trade_notional=500, max_gross_exposure=5000, max_open_positions=5, min_confidence=0.20))
    fills = []
    for sig in approved:
        q = next(x for x in quotes if x.asset.symbol == sig.asset.symbol)
        order = OrderRequest(asset=sig.asset, side=sig.side, quantity=1, reference_price=q.last, signal_engine=sig.engine, confidence=sig.confidence)
        ok, _ = risk.approve(order, broker.portfolio())
        if ok:
            try: fills.append(broker.execute(order))
            except ValueError: pass
    return {"quotes": quotes, "signals": signals, "approved": approved, "fills": fills}
