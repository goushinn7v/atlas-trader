import pytest

from atlas.backtest import make_demo_prices
from atlas.robust_research import robust_sma_holdout


def test_holdout_is_chronologically_after_training_and_cash_baseline_exists():
    dates, prices = make_demo_prices(360)
    result = robust_sma_holdout(
        prices, dates, holdout_fraction=0.2,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    assert result["train_end_date"] < result["holdout_start_date"]
    assert result["holdout_bars"] == 72
    assert result["cash_return_pct"] > 0
    assert result["selected"]["fast_window"] < result["selected"]["slow_window"]
    assert result["strategy_excess_vs_cash_pct"] == pytest.approx(
        result["holdout_strategy_return_pct"] - result["cash_return_pct"]
    )
    assert result["regime_performance"]


def test_holdout_fraction_and_dates_are_validated():
    dates, prices = make_demo_prices(240)
    with pytest.raises(ValueError, match="留出比例"):
        robust_sma_holdout(prices, dates, holdout_fraction=0.05)
    bad_dates = dates[:]
    bad_dates[2] = bad_dates[1]
    with pytest.raises(ValueError, match="不能为空或重复"):
        robust_sma_holdout(prices, bad_dates)



def test_changing_only_untouched_holdout_does_not_change_selected_parameters():
    dates, prices = make_demo_prices(360)
    baseline = robust_sma_holdout(
        prices, dates, holdout_fraction=0.2,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    changed = prices[:]
    split = int(len(changed) * 0.8)
    changed[split:] = [value * (1.0 + 0.0001 * i) for i, value in enumerate(changed[split:])]
    altered = robust_sma_holdout(
        changed, dates, holdout_fraction=0.2,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    assert baseline["selected"]["fast_window"] == altered["selected"]["fast_window"]
    assert baseline["selected"]["slow_window"] == altered["selected"]["slow_window"]
