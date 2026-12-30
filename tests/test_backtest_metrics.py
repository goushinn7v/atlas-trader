import math

import pytest

from atlas.backtest import make_demo_prices, run_sma_backtest


def test_flat_curve_has_zero_risk_adjusted_metrics():
    result = run_sma_backtest([100.0] * 25, fee_rate=0, slippage_bps=0)
    assert result.annualized_return_pct == pytest.approx(0.0)
    assert result.annualized_volatility_pct == pytest.approx(0.0)
    assert result.sharpe_ratio == 0.0
    assert result.periods_per_year == 252


def test_risk_and_trade_statistics_are_finite_and_consistent():
    dates, prices = make_demo_prices(240)
    result = run_sma_backtest(prices, dates, fee_rate=0.001,
                              slippage_bps=5, periods_per_year=365)
    assert math.isfinite(result.annualized_return_pct)
    assert math.isfinite(result.annualized_volatility_pct)
    assert math.isfinite(result.sharpe_ratio)
    assert result.periods_per_year == 365
    assert result.winning_trades + result.losing_trades <= result.trades
    assert result.average_trade_pnl == pytest.approx(
        sum(t.get("trade_pnl", 0.0) for t in result.trades_log if t["side"] == "SELL") / result.trades
    )
    assert result.profit_factor is None or result.profit_factor >= 0


@pytest.mark.parametrize("periods", [0, -1, 252.5, True])
def test_rejects_invalid_annualization_period(periods):
    _, prices = make_demo_prices(40)
    with pytest.raises(ValueError, match="positive integer"):
        run_sma_backtest(prices, periods_per_year=periods)
