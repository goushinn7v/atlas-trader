from atlas.backtest import make_demo_prices, run_sma_backtest
from atlas.trend_filter_research import trend_filter_holdout


def test_trend_filter_does_not_change_baseline_when_disabled():
    dates, prices = make_demo_prices(400)
    a = run_sma_backtest(prices, dates, fast_window=5, slow_window=20, force_close_at_end=True)
    b = run_sma_backtest(prices, dates, fast_window=5, slow_window=20, force_close_at_end=True, trend_filter_window=None)
    assert a.total_return_pct == b.total_return_pct
    assert a.trades == b.trades


def test_trend_filter_uses_train_only_selection_and_reports_matched_benchmarks():
    dates, prices = make_demo_prices(600)
    result = trend_filter_holdout(prices, dates, 5, 20, holdout_fraction=0.2, filter_windows=(30, 50, 100))
    assert result["holdout_start_date"] > result["train_end_date"]
    assert result["paper_only"] is True
    assert result["holdout_comparison"]["original_sma"]["cash_return_pct"] == result["benchmarks"]["cash_return_pct"]
    assert result["holdout_comparison"]["trend_filtered_sma"]["buy_hold_return_pct"] == result["benchmarks"]["buy_hold_return_pct"]
    assert len(result["selection_scores"]) == 4
