from atlas.trade_loss_attribution import trade_loss_attribution


def test_trade_loss_attribution_groups_duration_and_entry_regime():
    dates = [f"2020-01-{i:02d}" for i in range(1, 16)]
    prices = [100 + i for i in range(15)]
    trades = [
        {"entry_date": dates[6], "exit_date": dates[9], "entry_close": prices[6], "entry_fill": prices[6] + 0.1, "exit_close": prices[9], "exit_fill": prices[9] - 0.1, "quantity": 2, "holding_bars": 3, "entry_fee": 1, "exit_fee": 1, "net_trade_pnl": -5},
        {"entry_date": dates[7], "exit_date": dates[14], "entry_close": prices[7], "entry_fill": prices[7] + 0.1, "exit_close": prices[14], "exit_fill": prices[14] - 0.1, "quantity": 2, "holding_bars": 7, "entry_fee": 1, "exit_fee": 1, "net_trade_pnl": 10},
    ]
    result = trade_loss_attribution(prices, dates, trades, trend_window=3)
    assert result["overall"]["trades"] == 2
    assert result["overall"]["winning_trades"] == 1
    assert result["by_holding_duration"]["短线（1-5根）"]["losing_trades"] == 1
    assert result["by_holding_duration"]["偏短（6-20根）"]["winning_trades"] == 1
    assert result["trades"][0]["estimated_total_cost"] > 0


def test_trade_loss_attribution_rejects_mismatched_holding_period():
    dates = [f"2020-01-{i:02d}" for i in range(1, 8)]
    prices = [100 + i for i in range(7)]
    trade = {"entry_date": dates[2], "exit_date": dates[5], "entry_close": prices[2], "entry_fill": prices[2], "exit_close": prices[5], "exit_fill": prices[5], "quantity": 1, "holding_bars": 1, "entry_fee": 0, "exit_fee": 0, "net_trade_pnl": 1}
    try:
        trade_loss_attribution(prices, dates, [trade], trend_window=2)
    except ValueError as exc:
        assert "持仓根数" in str(exc)
    else:
        raise AssertionError("Expected holding-period validation error")
