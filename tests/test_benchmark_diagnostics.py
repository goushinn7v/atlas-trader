import pytest

from atlas.backtest import make_demo_prices
from atlas.robust_research import robust_sma_holdout
from atlas.benchmark_diagnostics import benchmark_regime_diagnostics


def test_diagnostics_use_same_holdout_and_include_three_benchmarks():
    dates, prices = make_demo_prices(600)
    robust = robust_sma_holdout(prices, dates, holdout_fraction=0.2)
    result = benchmark_regime_diagnostics(
        prices, dates,
        fast_window=robust["selected"]["fast_window"],
        slow_window=robust["selected"]["slow_window"],
        holdout_fraction=0.2,
        candidate_scores=robust["candidate_scores"],
    )
    assert result["holdout"]["train_end_date"] == robust["train_end_date"]
    assert result["holdout"]["start_date"] == robust["holdout_start_date"]
    assert result["holdout"]["end_date"] == robust["holdout_end_date"]
    assert set(result["overall"]) >= {
        "strategy_return_pct", "cash_return_pct", "buy_hold_return_pct",
        "strategy_excess_vs_cash_pct", "strategy_excess_vs_buy_hold_pct",
    }
    assert result["paper_only"] is True
    assert result["parameter_stability"]["candidate_count"] == len(robust["candidate_scores"])


def test_regime_rows_explain_slice_compounding():
    dates, prices = make_demo_prices(600)
    result = benchmark_regime_diagnostics(
        prices, dates, fast_window=5, slow_window=20,
        holdout_fraction=0.2,
    )
    assert result["regime_comparison"]
    assert all("cash_return_pct" in row and "buy_hold_price_return_pct" in row
               for row in result["regime_comparison"])
    assert all("独立复合" in row["interpretation"]
               for row in result["regime_comparison"])
