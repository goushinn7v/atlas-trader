from atlas.models import Asset, AssetClass, Quote, OrderRequest
from atlas.engines.order_flow import OrderFlowEngine
from atlas.engines.momentum import MomentumEngine
from atlas.engines.volatility import VolatilityEngine
from atlas.engines.whale import WhaleFlowEngine
from atlas.engines.arbitrage import ArbitrageEngine
from atlas.engines.router import SignalRouter
from atlas.risk import RiskManager, RiskConfig
from atlas.paper_broker import PaperBroker

def run_demo(broker: PaperBroker, risk_manager: RiskManager | None = None):
    quotes = [
        Quote(asset=Asset(symbol="DEMO_STOCK", asset_class=AssetClass.STOCK, venue="demo"), bid=99.99, ask=100.01, last=100.00, volume=100000, source="synthetic-demo", metadata={"return_lookback": 0.025, "realized_volatility": 0.012, "orderbook_imbalance": 0.35}),
        Quote(asset=Asset(symbol="DEMO_COIN", asset_class=AssetClass.CRYPTO, venue="demo"), bid=49.99, ask=50.01, last=50.00, volume=200000, source="synthetic-demo", metadata={"return_lookback": 0.018, "realized_volatility": 0.04, "volatility_breakout_direction": "buy", "orderbook_imbalance": 0.4, "large_flow_event": {"verified": True, "event_id": "demo-whale-001", "source": "synthetic-demo", "direction": "buy", "confidence": 0.65, "notional_score": 0.7}})
    ]
    engines = [OrderFlowEngine(), MomentumEngine(), VolatilityEngine(), WhaleFlowEngine(), ArbitrageEngine()]
    signals = [s for engine in engines for s in engine.evaluate(quotes)]
    approved = SignalRouter(min_confidence=0.20, min_engines=2).route(signals)
    risk = risk_manager or RiskManager(RiskConfig(max_trade_notional=500, max_gross_exposure=5000, max_open_positions=5, min_confidence=0.20, max_daily_loss_pct=0.02))
    fills, rejected = [], []
    for sig in approved:
        q = next(x for x in quotes if x.asset.symbol == sig.asset.symbol)
        order = OrderRequest(asset=sig.asset, side=sig.side, quantity=1, reference_price=q.last, signal_engine=sig.engine, confidence=sig.confidence)
        # Stable demo key: re-running identical synthetic signals cannot add duplicate positions.
        key = f"demo:{sig.engine}:{sig.asset.asset_class.value}:{sig.asset.symbol}:{sig.side.value}"
        ok, reason = risk.approve(order, broker.portfolio())
        if not ok:
            rejected.append({"engine": sig.engine, "asset": sig.asset.symbol, "reason": reason})
            continue
        try:
            fills.append(broker.execute(order, idempotency_key=key))
        except ValueError as exc:
            rejected.append({"engine": sig.engine, "asset": sig.asset.symbol, "reason": str(exc)})
    return {"quotes": quotes, "signals": signals, "approved": approved, "fills": fills, "rejected": rejected, "circuit_breaker_tripped": risk.circuit_breaker_tripped}
