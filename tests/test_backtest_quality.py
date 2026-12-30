import pytest

from atlas.backtest import run_sma_backtest


def test_current_bar_price_does_not_change_signal_timing():
    base = [100.0] * 20 + [120.0] * 5 + [121.0, 122.0]
    changed = list(base)
    changed[22] = 150.0
    dates = [f"2025-01-{i + 1:03d}" for i in range(len(base))]

    a = run_sma_backtest(base, dates, fast_window=5, slow_window=20,
                         fee_rate=0, slippage_bps=0)
    b = run_sma_backtest(changed, dates, fast_window=5, slow_window=20,
                         fee_rate=0, slippage_bps=0)

    buys_a = [trade["date"] for trade in a.trades_log if trade["side"] == "BUY"]
    buys_b = [trade["date"] for trade in b.trades_log if trade["side"] == "BUY"]
    assert buys_a == buys_b
    assert buys_a == [dates[21]]


def test_buy_hold_benchmark_uses_mark_to_market_without_exit_cost():
    prices = [100.0] * 25
    result = run_sma_backtest(prices, initial_cash=10_000, fee_rate=0.01,
                              slippage_bps=0)
    # No strategy trade occurs; benchmark only pays its initial entry fee.
    assert result.trades == 0
    assert result.buy_hold_return_pct == pytest.approx((1 / 1.01 - 1) * 100)
    assert result.final_equity == pytest.approx(10_000.0)
