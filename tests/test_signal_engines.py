import pytest

from atlas.engines.arbitrage import ArbitrageEngine
from atlas.engines.momentum import MomentumEngine, MomentumConfig
from atlas.engines.order_flow import OrderFlowEngine, OrderFlowConfig
from atlas.engines.router import SignalRouter
from atlas.engines.volatility import VolatilityEngine
from atlas.engines.whale import WhaleFlowEngine
from atlas.models import Asset, AssetClass, Quote, Side, Signal


def q(symbol="BTCUSDT", venue="venue-a", **metadata):
    return Quote(
        asset=Asset(symbol=symbol, asset_class=AssetClass.CRYPTO, venue=venue),
        bid=99.9, ask=100.1, last=100, volume=1000,
        source="test-adapter", is_live=False, metadata=metadata,
    )


def test_order_flow_requires_directional_imbalance_and_tight_spread():
    engine = OrderFlowEngine(OrderFlowConfig(max_spread_pct=0.01, min_imbalance=0.1))
    buy = engine.evaluate([q(orderbook_imbalance=0.5)])
    sell = engine.evaluate([q(orderbook_imbalance=-0.4)])
    neutral = engine.evaluate([q(orderbook_imbalance=0.02)])
    missing = engine.evaluate([q()])
    assert buy[0].side == Side.BUY
    assert sell[0].side == Side.SELL
    assert neutral == [] and missing == []


def test_order_flow_can_derive_imbalance_from_aggressive_trade_volumes():
    signals = OrderFlowEngine().evaluate([
        q(aggressive_buy_volume=80, aggressive_sell_volume=20)
    ])
    assert len(signals) == 1
    assert signals[0].metadata["imbalance_source"] == "aggressive_trade_volume"


def test_momentum_validates_and_scales_positive_negative_returns():
    engine = MomentumEngine(MomentumConfig(min_abs_return=0.001))
    signals = engine.evaluate([q(return_lookback=0.025), q("ETHUSDT", return_lookback=-0.01)])
    assert [s.side for s in signals] == [Side.BUY, Side.SELL]
    assert signals[0].strength == pytest.approx(0.5)
    assert engine.evaluate([q(return_lookback=float("nan"))]) == []


def test_volatility_is_not_directional_without_explicit_breakout():
    engine = VolatilityEngine()
    assert engine.evaluate([q(realized_volatility=0.12)]) == []
    signal = engine.evaluate([q(realized_volatility=0.12,
                                volatility_breakout_direction="sell")])[0]
    assert signal.side == Side.SELL
    assert signal.metadata["realized_volatility"] == pytest.approx(0.12)


def test_whale_requires_verified_event_and_provenance():
    engine = WhaleFlowEngine()
    unverified = {"verified": False, "direction": "buy", "confidence": 0.9,
                  "notional_score": 0.8, "source": "adapter", "event_id": "evt-1"}
    assert engine.evaluate([q(large_flow_event=unverified)]) == []
    verified = {**unverified, "verified": True}
    assert engine.evaluate([q(large_flow_event=verified)])[0].side == Side.BUY
    assert engine.evaluate([q(large_flow_event={**verified, "confidence": 9})]) == []


def test_arbitrage_requires_net_edge_depth_and_two_leg_readiness():
    a = q(venue="venue-a", estimated_total_cost_pct=0.001,
          depth_sufficient=True, two_leg_executable=True).model_copy(
              update={"bid": 98.0, "ask": 99.0, "last": 98.5})
    b = q(venue="venue-b", depth_sufficient=True, two_leg_executable=True).model_copy(
              update={"bid": 101.0, "ask": 102.0, "last": 101.5})
    signals = ArbitrageEngine(min_net_edge=0.001).evaluate([a, b])
    assert len(signals) == 1
    assert signals[0].metadata["net_edge"] > 0.001
    no_depth = b.model_copy(update={"metadata": {"depth_sufficient": False,
                                                 "two_leg_executable": True}})
    assert ArbitrageEngine().evaluate([a, no_depth]) == []


def test_arbitrage_rejects_missing_cost_estimate():
    a = q(venue="venue-a").model_copy(update={"ask": 99.0, "last": 99.5})
    b = q(venue="venue-b").model_copy(update={"bid": 101.0, "last": 100.5})
    assert ArbitrageEngine().evaluate([a, b]) == []


def signal(engine, side=Side.BUY, confidence=0.9, strength=0.9, metadata=None):
    return Signal(engine=engine, asset=q().asset, side=side, confidence=confidence,
                  strength=strength, rationale="router test", metadata=metadata or {})


def test_router_requires_independent_engines_and_threshold():
    router = SignalRouter(min_confidence=0.5, min_engines=2)
    assert router.route([signal("momentum"), signal("momentum")]) == []
    assert len(router.route([signal("momentum"), signal("order_flow")])) == 2
    assert router.route([signal("momentum", confidence=0.1),
                         signal("order_flow", confidence=0.1)]) == []


def test_router_vetoes_conflicts_and_non_actionable_signals():
    router = SignalRouter(min_confidence=0.1, min_engines=1)
    assert router.route([signal("momentum"), signal("whale", Side.SELL)]) == []
    assert router.route([signal("volatility", metadata={"actionable": False})]) == []
