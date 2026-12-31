import pytest
from atlas.backtest import run_sma_backtest


def test_idle_cash_accrues_interest_over_completed_bar_intervals():
    prices = [100.0] * 8
    dates = [f"2026-01-{i:02d}" for i in range(1, 9)]
    result = run_sma_backtest(prices, dates, fast_window=2, slow_window=3,
        initial_cash=10_000, cash_annual_yield_pct=3.5, force_close_at_end=True)
    expected = 10_000 * (1 + 0.035) ** (7 / 252)
    assert result.trades == 0
    assert result.final_equity == pytest.approx(expected)


def test_zero_cash_yield_preserves_original_idle_cash_result():
    prices = [100.0] * 8
    dates = [f"2026-01-{i:02d}" for i in range(1, 9)]
    result = run_sma_backtest(prices, dates, fast_window=2, slow_window=3,
        initial_cash=10_000, cash_annual_yield_pct=0, force_close_at_end=True)
    assert result.final_equity == pytest.approx(10_000)


def test_cash_yield_rejects_negative_rate():
    prices = [100.0] * 8
    dates = [f"2026-01-{i:02d}" for i in range(1, 9)]
    with pytest.raises(ValueError):
        run_sma_backtest(prices, dates, fast_window=2, slow_window=3,
            cash_annual_yield_pct=-1)
