import pytest

from atlas.backtest import make_demo_prices
from atlas.trade_audit import audit_sma_execution


def test_trade_audit_pairs_round_trips_and_checks_signal_timing():
    dates, prices = make_demo_prices(600)
    result = audit_sma_execution(prices, dates, fast_window=5, slow_window=20)
    assert result["paper_only"] is True
    assert result["signal_timing_audit"]["passed"] is True
    assert result["signal_timing_audit"]["timing_mismatches"] == []
    assert result["summary"]["completed_round_trips"] == result["summary"]["trades"]
    assert all(t["holding_bars"] > 0 for t in result["trades"])
    assert all(t["exit_date"] >= t["entry_date"] for t in result["trades"])


def test_trade_audit_rejects_bad_inputs():
    dates, prices = make_demo_prices(120)
    with pytest.raises(ValueError):
        audit_sma_execution(prices, dates, fast_window=20, slow_window=5)
    with pytest.raises(ValueError):
        audit_sma_execution(prices[:-1], dates, fast_window=5, slow_window=20)



def test_force_close_does_not_open_a_new_position_on_final_bar():
    from atlas.backtest import run_sma_backtest

    prices = [1000, 100, 100, 100, 100, 100, 200, 200]
    dates = [f"2026-01-{i:02d}" for i in range(1, len(prices) + 1)]

    result = run_sma_backtest(
        prices,
        dates,
        fast_window=2,
        slow_window=5,
        force_close_at_end=True,
    )

    assert result.trades_log == []
    assert result.trades == 0
    assert result.final_equity == pytest.approx(10_000.0)
