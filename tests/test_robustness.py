import pytest

from atlas.backtest import make_demo_prices
from atlas.robustness import final_holdout_report, select_parameters


def test_parameter_selection_uses_risk_adjusted_training_metrics():
    dates, prices = make_demo_prices(220)
    result = select_parameters(prices, dates)
    assert result["candidate_count"] > 0
    assert 2 <= result["fast_window"] < result["slow_window"]
    assert "夏普" in result["rule"]


def test_final_holdout_is_separate_from_parameter_selection():
    dates, prices = make_demo_prices(300)
    result = final_holdout_report(prices, dates, holdout_fraction=0.20)
    assert result["train_end"] < result["holdout_start"]
    assert result["holdout_bars"] == 60
    assert result["cash_return_pct"] == 0
    assert result["strategy_final_equity"] > 0
    assert result["buy_hold_return_pct"] > -100
    assert set(result["regime_performance"]) == {"趋势偏强", "趋势偏弱"}


def test_final_holdout_rejects_too_short_data():
    dates, prices = make_demo_prices(100)
    with pytest.raises(ValueError):
        final_holdout_report(prices, dates)
