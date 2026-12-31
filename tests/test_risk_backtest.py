import pytest

from atlas.backtest import make_demo_prices
from atlas.risk import RiskConfig
from atlas.risk_backtest import run_risk_managed_sma_backtest


def test_risk_backtest_caps_each_single_asset_position():
    prices = [100 + i * 0.8 for i in range(90)]
    result = run_risk_managed_sma_backtest(
        prices, fast_window=3, slow_window=12, fee_rate=0,
        slippage_bps=0,
        risk_config=RiskConfig(max_trade_notional=10_000,
                               max_gross_exposure=10_000,
                               max_position_pct=0.20,
                               max_open_positions=2,
                               min_confidence=0.1),
    )
    buys = [trade for trade in result["trades"] if trade["side"] == "buy"]
    assert buys
    # Risk-managed backtests cannot allocate more than 20% of initial equity
    # to the single simulated asset on entry.
    assert buys[0]["quantity"] * buys[0]["price"] <= 2_000 + 1e-6


def test_risk_backtest_records_stop_loss_alert_without_automatic_exit():
    prices = [100.0] * 25 + [120.0] * 20 + [100.0] * 20 + [80.0] * 15
    result = run_risk_managed_sma_backtest(
        prices, fast_window=3, slow_window=10, fee_rate=0,
        slippage_bps=0,
        risk_config=RiskConfig(max_trade_notional=10_000,
                               max_gross_exposure=10_000,
                               max_position_pct=0.25,
                               stop_loss_pct=0.05,
                               min_confidence=0.1),
    )
    assert result["stop_loss_alerts"]
    # A stop-loss alert is explicitly informational; exit follows the SMA signal.
    assert all("symbol" in alert for alert in result["stop_loss_alerts"])


def test_risk_backtest_reports_rejected_orders_after_drawdown_breaker():
    prices = [100.0] * 25 + [120.0] * 20 + [90.0] * 20 + [70.0] * 20 + [110.0] * 20
    result = run_risk_managed_sma_backtest(
        prices, fast_window=3, slow_window=10, fee_rate=0,
        slippage_bps=0,
        risk_config=RiskConfig(max_trade_notional=10_000,
                               max_gross_exposure=10_000,
                               max_position_pct=0.50,
                               max_drawdown_pct=0.05,
                               min_confidence=0.1),
    )
    assert result["max_drawdown_pct"] >= 5.0
    assert result["max_drawdown_tripped"] is True
    assert result["rejected_orders"]
    assert any(
        "Maximum drawdown circuit breaker" in item["reason"]
        for item in result["rejected_orders"]
    )


def test_risk_backtest_sell_sizing_respects_reference_price_notional_cap():
    # Sell fills below the reference mark under slippage. RiskManager checks
    # quantity * reference_price, so sizing against fill_price would exceed cap.
    prices = [100.0] * 25 + [120.0] * 20 + [100.0] * 25
    labels = [f"2024-01-{(i % 28) + 1:02d}" for i in range(len(prices))]
    result = run_risk_managed_sma_backtest(
        prices, dates=labels, fast_window=3, slow_window=10, fee_rate=0,
        slippage_bps=50,
        risk_config=RiskConfig(max_trade_notional=500,
                               max_gross_exposure=10_000,
                               max_position_pct=0.50,
                               max_open_positions=5,
                               min_confidence=0.1),
    )
    sells = [trade for trade in result["trades"] if trade["side"] == "sell"]
    assert sells
    assert not any(
        item["reason"] == "Trade exceeds max_trade_notional."
        for item in result["rejected_orders"]
    )


def test_risk_backtest_closes_full_position_without_dust_trades():
    prices = [100.0] * 25 + [120.0] * 20 + [100.0] * 25
    labels = [f"2024-02-{(i % 28) + 1:02d}" for i in range(len(prices))]
    result = run_risk_managed_sma_backtest(
        prices, dates=labels, fast_window=3, slow_window=10, fee_rate=0,
        slippage_bps=50,
        risk_config=RiskConfig(max_trade_notional=500,
                               max_gross_exposure=10_000,
                               max_position_pct=0.50,
                               max_open_positions=5,
                               min_confidence=0.1),
    )
    sells = [trade for trade in result["trades"] if trade["side"] == "sell"]
    assert sells
    assert all(trade["quantity"] >= 1e-6 for trade in result["trades"])
    assert all(trade["quantity"] * trade["price"] <= 500 + 1e-6 for trade in sells)
