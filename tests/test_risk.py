from datetime import date

from atlas.models import Asset, AssetClass, OrderRequest, Portfolio, Position, Side
from atlas.paper_broker import PaperBroker
from atlas.risk import RiskConfig, RiskManager


TODAY = date(2026, 12, 30)


def make_order(symbol="TEST", quantity=1, price=100, confidence=0.9, side=Side.BUY):
    return OrderRequest(
        asset=Asset(symbol=symbol, asset_class=AssetClass.STOCK, venue="paper"),
        side=side,
        quantity=quantity,
        reference_price=price,
        signal_engine="risk-test",
        confidence=confidence,
    )


def make_portfolio(cash=100_000, positions=None, equity=None):
    broker = PaperBroker(starting_cash=cash, slippage_bps=0, fee_rate=0)
    broker.positions = positions or {}
    marked_value = sum(p.quantity * p.market_price for p in broker.positions.values())
    return Portfolio(
        cash=cash,
        equity=equity if equity is not None else cash + marked_value,
        realized_pnl=0,
        unrealized_pnl=0,
        positions=list(broker.positions.values()),
    )


def test_rejects_single_trade_above_notional_limit():
    risk = RiskManager(RiskConfig(max_trade_notional=500, min_confidence=0.2))
    approved, reason = risk.approve(make_order(quantity=6, price=100), make_portfolio(), TODAY)
    assert approved is False
    assert "max_trade_notional" in reason


def test_rejects_order_that_would_exceed_gross_exposure():
    held = Position(
        asset=Asset(symbol="HELD", asset_class=AssetClass.STOCK, venue="paper"),
        quantity=48,
        average_price=100,
        market_price=100,
    )
    risk = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5_000, min_confidence=0.2
    ))
    approved, reason = risk.approve(
        make_order(symbol="NEXT", quantity=3, price=100),
        make_portfolio(positions={"stock:HELD": held}),
        TODAY,
    )
    assert approved is False
    assert "max_gross_exposure" in reason


def test_rejects_new_symbol_when_max_open_positions_reached():
    positions = {}
    for index in range(5):
        asset = Asset(symbol=f"HELD{index}", asset_class=AssetClass.STOCK, venue="paper")
        positions[f"stock:HELD{index}"] = Position(
            asset=asset, quantity=1, average_price=10, market_price=10
        )
    risk = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5_000,
        max_open_positions=5, min_confidence=0.2
    ))
    approved, reason = risk.approve(
        make_order(symbol="SIXTH", quantity=1, price=10),
        make_portfolio(positions=positions),
        TODAY,
    )
    assert approved is False
    assert "Maximum open positions" in reason


def test_rejects_signal_below_minimum_confidence():
    risk = RiskManager(RiskConfig(min_confidence=0.2))
    approved, reason = risk.approve(
        make_order(confidence=0.19), make_portfolio(), TODAY
    )
    assert approved is False
    assert "Confidence below risk threshold" in reason


def test_daily_loss_circuit_breaker_blocks_new_buys():
    risk = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5_000,
        min_confidence=0.2, max_daily_loss_pct=0.02
    ))
    start = make_portfolio(cash=100_000, equity=100_000)
    first_ok, _ = risk.approve(make_order(), start, TODAY)
    assert first_ok is True

    # Equity falls by exactly the 2% daily loss threshold.
    drawdown = make_portfolio(cash=98_000, equity=98_000)
    approved, reason = risk.approve(make_order(symbol="AFTER_LOSS"), drawdown, TODAY)
    assert approved is False
    assert "Daily loss circuit breaker" in reason
    assert risk.circuit_breaker_tripped is True


def test_daily_loss_circuit_breaker_allows_sell_orders():
    risk = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5_000,
        min_confidence=0.2, max_daily_loss_pct=0.02
    ))
    risk.approve(make_order(), make_portfolio(equity=100_000), TODAY)
    held_asset = Asset(symbol="TEST", asset_class=AssetClass.STOCK, venue="paper")
    held = Position(asset=held_asset, quantity=5, average_price=100, market_price=100)
    drawdown = make_portfolio(cash=98_000, positions={"stock:TEST": held}, equity=98_500)
    sell = make_order(side=Side.SELL)
    approved, _ = risk.approve(sell, drawdown, TODAY)
    assert approved is True



def test_daily_loss_circuit_breaker_resets_on_next_session_day():
    risk = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5_000,
        min_confidence=0.2, max_daily_loss_pct=0.02
    ))
    risk.approve(make_order(), make_portfolio(equity=100_000), TODAY)
    drawdown = make_portfolio(equity=98_000)
    blocked, _ = risk.approve(make_order(), drawdown, TODAY)
    assert blocked is False
    assert risk.circuit_breaker_tripped is True

    next_day = make_portfolio(equity=98_000)
    allowed, _ = risk.approve(make_order(), next_day, date(2026, 12, 31))
    assert allowed is True
    assert risk.circuit_breaker_tripped is False



def test_sell_reduces_projected_gross_exposure_instead_of_increasing_it():
    held_asset = Asset(symbol="TEST", asset_class=AssetClass.STOCK, venue="paper")
    held = Position(asset=held_asset, quantity=10, average_price=100, market_price=100)
    risk = RiskManager(RiskConfig(
        max_trade_notional=2_000, max_gross_exposure=1_000, min_confidence=0.2
    ))
    portfolio = make_portfolio(cash=0, positions={"stock:TEST": held}, equity=1_000)
    approved, reason = risk.approve(
        make_order(symbol="TEST", quantity=5, price=100, side=Side.SELL),
        portfolio, TODAY
    )
    assert approved is True
    assert reason == "Approved for paper execution."


def test_sell_cannot_exceed_held_position():
    held_asset = Asset(symbol="TEST", asset_class=AssetClass.STOCK, venue="paper")
    held = Position(asset=held_asset, quantity=2, average_price=100, market_price=100)
    risk = RiskManager(RiskConfig(min_confidence=0.2))
    portfolio = make_portfolio(cash=0, positions={"stock:TEST": held}, equity=200)
    approved, reason = risk.approve(
        make_order(symbol="TEST", quantity=3, price=100, side=Side.SELL),
        portfolio, TODAY
    )
    assert approved is False
    assert "available position" in reason


def test_order_model_rejects_nan_quantity_before_risk_check():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        make_order(quantity=float("nan"))


def test_position_percentage_limit_blocks_concentration():
    risk = RiskManager(RiskConfig(max_trade_notional=50_000, max_gross_exposure=100_000,
                                  max_position_pct=0.002, min_confidence=0.2))
    approved, reason = risk.approve(make_order(quantity=3, price=100), make_portfolio(), TODAY)
    assert approved is False
    assert "max_position_pct" in reason


def test_stop_loss_breaches_are_alerts_only():
    held_asset = Asset(symbol="LOSS", asset_class=AssetClass.STOCK, venue="paper")
    held = Position(asset=held_asset, quantity=2, average_price=100, market_price=94)
    risk = RiskManager(RiskConfig(stop_loss_pct=0.05))
    breaches = risk.stop_loss_breaches(make_portfolio(positions={"stock:LOSS": held}))
    assert len(breaches) == 1
    assert breaches[0]["symbol"] == "LOSS"
    assert breaches[0]["loss_pct"] == 0.06


def test_max_drawdown_circuit_breaker_blocks_new_buys():
    risk = RiskManager(RiskConfig(max_drawdown_pct=0.05, min_confidence=0.2))
    risk.approve(make_order(), make_portfolio(equity=100_000), TODAY)
    drawdown = make_portfolio(equity=94_000)
    approved, reason = risk.approve(make_order(), drawdown, TODAY)
    assert approved is False
    assert "Maximum drawdown" in reason
    assert risk.max_drawdown_tripped is True
