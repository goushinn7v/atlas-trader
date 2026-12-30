from atlas.backtest import make_demo_prices, run_sma_backtest
from atlas.research import slippage_sensitivity


def test_slippage_cost_is_reported_separately_and_increases_with_slippage():
    dates, prices = make_demo_prices(240)
    rows = slippage_sensitivity(
        prices, dates, fast_window=5, slow_window=20,
        slippage_values_bps=(0.0, 2.5, 5.0, 10.0, 20.0),
        fee_rate=0.001,
    )
    assert rows[0]["slippage_paid"] == 0
    costs = [row["slippage_paid"] for row in rows]
    assert costs == sorted(costs)
    returns = [row["total_return_pct"] for row in rows]
    assert returns == sorted(returns, reverse=True)
    assert all(row["fees_paid"] >= 0 for row in rows)


def test_zero_slippage_cost_matches_backtest_result():
    dates, prices = make_demo_prices(180)
    result = run_sma_backtest(prices, dates, slippage_bps=0)
    assert result.slippage_paid == 0
