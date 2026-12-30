import pytest

from atlas.backtest import make_demo_prices, run_sma_backtest
from atlas.research import compare_strategies, fee_sensitivity, walk_forward_sma


def test_walk_forward_uses_disjoint_train_and_test_folds():
    dates, prices = make_demo_prices(240)
    result = walk_forward_sma(
        prices, dates, train_size=100, test_size=40, step_size=40,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    assert result["fold_count"] == 3
    assert result["positive_oos_folds"] <= result["fold_count"]
    assert result["compounded_oos_return_pct"] > -100
    for fold in result["folds"]:
        assert fold["train_end"] < fold["test_start"]
        assert fold["selected_fast_window"] < fold["selected_slow_window"]
        assert fold["test_end"] - fold["test_start"] + 1 == 40
        assert fold["warmup_start"] == fold["test_start"]
        assert fold["warmup_end"] == fold["test_start"] + fold["selected_slow_window"] - 1
        assert fold["first_tradable_bar"] == fold["warmup_end"] + 1
        assert fold["buy_count"] >= fold["sell_count"]
        assert fold["open_position"] == (fold["buy_count"] > fold["sell_count"])
        assert fold["total_costs"] == pytest.approx(fold["fees_paid"] + fold["slippage_paid"])
    assert result["audit"]["buy_count"] == sum(f["buy_count"] for f in result["folds"])
    assert result["audit"]["sell_count"] == sum(f["sell_count"] for f in result["folds"])


def test_walk_forward_rejects_insufficient_history_and_bad_windows():
    dates, prices = make_demo_prices(120)
    with pytest.raises(ValueError, match="Not enough observations"):
        walk_forward_sma(prices, dates, train_size=100, test_size=40)
    with pytest.raises(ValueError, match="No valid"):
        walk_forward_sma(prices, dates, train_size=100, test_size=40,
                         fast_windows=(20,), slow_windows=(10,))


def test_fee_sensitivity_reuses_same_strategy_parameters():
    dates, prices = make_demo_prices(160)
    rows = fee_sensitivity(prices, dates, fast_window=5, slow_window=20,
                           fee_rates=(0.0, 0.001, 0.005))
    assert [row["fee_rate_pct"] for row in rows] == [0.0, 0.1, 0.5]
    assert rows[0]["fees_paid"] == 0
    assert rows[-1]["total_return_pct"] <= rows[0]["total_return_pct"]


def test_walk_forward_rejects_overlapping_test_windows():
    dates, prices = make_demo_prices(240)
    with pytest.raises(ValueError, match="avoid overlapping"):
        walk_forward_sma(prices, dates, train_size=100, test_size=40, step_size=20)


def test_strategy_comparison_includes_buy_and_hold_and_fixed_sma():
    dates, prices = make_demo_prices(180)
    result = compare_strategies(
        prices, dates, parameter_pairs=((3, 15), (5, 20), (8, 30))
    )
    names = {row["strategy"] for row in result["rows"]}
    assert names == {"SMA 3/15", "SMA 5/20", "SMA 8/30", "Buy and hold"}
    assert result["rows"] == sorted(
        result["rows"], key=lambda row: row["total_return_pct"], reverse=True
    )
    buy_hold = next(row for row in result["rows"] if row["strategy"] == "Buy and hold")
    assert buy_hold["max_drawdown_pct"] is None
    assert buy_hold["fees_paid"] > 0



def test_forced_liquidation_closes_open_position_and_charges_costs():
    prices = [100 + i * 0.5 for i in range(80)]
    dates = [f"2026-01-{i+1:02d}" for i in range(28)] + [f"2026-02-{i-27:02d}" for i in range(28, 80)]
    result = run_sma_backtest(
        prices, dates, fast_window=3, slow_window=15,
        fee_rate=0.001, slippage_bps=10, force_close_at_end=True,
    )
    assert result.trades_log[-1]["side"] == "SELL"
    assert result.trades_log[-1]["forced_liquidation"] is True
    assert result.equity_curve[-1]["action"] == "FORCED_SELL"
    assert result.final_equity == pytest.approx(result.equity_curve[-1]["equity"])
    assert result.fees_paid > 0
    assert result.slippage_paid > 0


def test_forced_liquidation_does_not_create_trade_without_open_position():
    prices = [100.0] * 80
    dates = [f"bar-{i:03d}" for i in range(80)]
    result = run_sma_backtest(
        prices, dates, fast_window=3, slow_window=15,
        force_close_at_end=True,
    )
    assert not any(trade.get("forced_liquidation") for trade in result.trades_log)


def test_walk_forward_has_forced_exit_and_continuous_account_when_folds_touch():
    dates, prices = make_demo_prices(300)
    result = walk_forward_sma(
        prices, dates, train_size=100, test_size=40, step_size=40,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    assert all("forced_exit_return_pct" in fold for fold in result["folds"])
    continuous = result["continuous_oos"]
    assert continuous is not None
    assert continuous["forced_liquidated"] is True
    assert continuous["sell_count"] >= continuous["buy_count"]
    assert continuous["fees_paid"] >= 0
    assert continuous["slippage_paid"] >= 0
    assert "buy_hold_return_pct" in continuous


def test_walk_forward_omits_continuous_account_when_test_windows_have_gaps():
    dates, prices = make_demo_prices(340)
    result = walk_forward_sma(
        prices, dates, train_size=100, test_size=40, step_size=50,
        fast_windows=(3, 5), slow_windows=(15, 20),
    )
    assert result["continuous_oos"] is None
