from atlas.backtest import make_demo_prices, run_sma_backtest
from atlas.short_term_trade_filter import short_term_trade_filter_holdout


def test_default_confirmation_and_hold_match_original_backtest():
    dates, prices = make_demo_prices(300)
    original = run_sma_backtest(prices, dates, fast_window=5, slow_window=20, force_close_at_end=True)
    controlled = run_sma_backtest(prices, dates, fast_window=5, slow_window=20, force_close_at_end=True,
                                   entry_confirmation_bars=1, minimum_holding_bars=0)
    assert original.total_return_pct == controlled.total_return_pct
    assert original.trades == controlled.trades


def test_short_term_filter_selects_on_validation_and_evaluates_holdout_once():
    dates, prices = make_demo_prices(600)
    result = short_term_trade_filter_holdout(prices, dates, 5, 20, holdout_fraction=0.2)
    assert result["paper_only"] is True
    assert result["holdout_start_date"] > result["train_end_date"]
    assert len(result["selection_scores"]) == 9
    assert result["holdout_comparison"]["baseline_sma"]["cash_return_pct"] == result["benchmarks"]["cash_return_pct"]
    assert result["holdout_comparison"]["filtered_sma"]["buy_hold_return_pct"] == result["benchmarks"]["buy_hold_return_pct"]
    assert result["trade_frequency_change"]["filtered_round_trips"] >= 0


def test_minimum_holding_period_prevents_early_signal_exit():
    # Entry confirmation is one bar; the first opposite signal occurs before
    # the 3-bar minimum hold expires, so the position must remain open.
    prices = [100, 101, 102, 103, 104, 105, 104, 103, 102, 101, 100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 87]
    dates = [f"2024-{(i // 28)+1:02d}-{(i % 28)+1:02d}" for i in range(len(prices))]
    result = run_sma_backtest(prices, dates, fast_window=2, slow_window=3, force_close_at_end=True,
                              minimum_holding_bars=3)
    buys = [x for x in result.trades_log if x["side"] == "BUY"]
    sells = [x for x in result.trades_log if x["side"] == "SELL"]
    for buy, sell in zip(buys, sells):
        assert dates.index(sell["date"]) - dates.index(buy["date"]) >= 3
