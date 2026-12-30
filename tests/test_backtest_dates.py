import pytest

from atlas.backtest import make_demo_prices, run_sma_backtest


def test_backtest_rejects_duplicate_dates():
    _, prices = make_demo_prices(40)
    dates = [f"2025-01-{i + 1:02d}" for i in range(40)]
    dates[10] = dates[9]
    with pytest.raises(ValueError, match="unique"):
        run_sma_backtest(prices, dates)


def test_backtest_rejects_out_of_order_dates():
    _, prices = make_demo_prices(40)
    dates = [f"2025-02-{i + 1:02d}" for i in range(40)]
    dates[20], dates[21] = dates[21], dates[20]
    with pytest.raises(ValueError, match="increasing chronological"):
        run_sma_backtest(prices, dates)


def test_backtest_rejects_empty_date_labels():
    _, prices = make_demo_prices(40)
    dates = [f"bar-{i + 1:03d}" for i in range(40)]
    dates[5] = " "
    with pytest.raises(ValueError, match="empty"):
        run_sma_backtest(prices, dates)
