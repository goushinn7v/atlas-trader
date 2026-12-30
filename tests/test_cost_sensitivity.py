import pytest

from atlas.backtest import make_demo_prices
from atlas.cost_sensitivity import fixed_parameter_cost_sensitivity


def test_cost_scenarios_keep_parameters_and_holdout_dates_fixed():
    dates, prices = make_demo_prices(420)
    result = fixed_parameter_cost_sensitivity(
        prices, dates, fast_window=5, slow_window=20,
        holdout_fraction=0.2, fee_rate=0.001, slippage_bps=5.0,
    )
    assert result["parameters_frozen_across_cost_scenarios"] is True
    assert (result["fast_window"], result["slow_window"]) == (5, 20)
    assert result["train_end_date"] < result["holdout_start_date"]
    assert len(result["scenarios"]) == 3
    assert [x["scenario"] for x in result["scenarios"]] == ["零成本", "基础成本", "双倍成本"]
    assert [x["fee_rate_pct_one_way"] for x in result["scenarios"]] == pytest.approx([0, 0.1, 0.2])
    assert [x["slippage_bps_one_way"] for x in result["scenarios"]] == pytest.approx([0, 5, 10])


def test_cost_sensitivity_reports_cash_and_buy_hold_comparisons():
    dates, prices = make_demo_prices(360)
    result = fixed_parameter_cost_sensitivity(
        prices, dates, fast_window=3, slow_window=15,
        cash_annual_yield_pct=3.5, holdout_fraction=0.2,
    )
    for scenario in result["scenarios"]:
        assert scenario["excess_vs_cash_pct"] == pytest.approx(
            scenario["strategy_return_pct"] - scenario["cash_return_pct"]
        )
        assert scenario["excess_vs_buy_hold_pct"] == pytest.approx(
            scenario["strategy_return_pct"] - scenario["buy_hold_return_pct"]
        )
