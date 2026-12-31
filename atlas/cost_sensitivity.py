"""Fixed-parameter cost stress testing for chronological holdout research."""
from __future__ import annotations

import math
from typing import Iterable

from atlas.backtest import run_sma_backtest


def fixed_parameter_cost_sensitivity(
    prices: Iterable[float],
    dates: Iterable[str],
    fast_window: int,
    slow_window: int,
    initial_cash: float = 10_000.0,
    holdout_fraction: float = 0.20,
    cash_annual_yield_pct: float = 3.5,
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
) -> dict:
    """Stress the same selected parameters at 0x/1x/2x transaction costs.

    Parameter selection is intentionally outside this function. The caller
    supplies the already-selected windows, so cost scenarios cannot re-select
    parameters or leak holdout information into model selection.
    """
    px = [float(x) for x in prices]
    labels = [str(x) for x in dates]
    if len(px) != len(labels) or len(px) < 100:
        raise ValueError("成本压力测试至少需要 100 根且日期与价格长度一致的日线。")
    if not 2 <= fast_window < slow_window:
        raise ValueError("均线参数必须满足 2 <= fast_window < slow_window。")
    if not 0.10 <= holdout_fraction <= 0.40:
        raise ValueError("未触碰留出比例必须在 10% 到 40% 之间。")
    if fee_rate < 0 or slippage_bps < 0 or cash_annual_yield_pct < 0:
        raise ValueError("手续费、滑点和现金收益率不能为负数。")
    split = int(len(px) * (1 - holdout_fraction))
    hold_px, hold_dates = px[split:], labels[split:]
    bars = len(hold_px) - 1
    cash_return = ((1 + cash_annual_yield_pct / 100) ** (bars / periods_per_year) - 1) * 100
    scenarios = []
    for label, multiplier in (("零成本", 0.0), ("基础成本", 1.0), ("双倍成本", 2.0)):
        fee = fee_rate * multiplier
        slip_bps = slippage_bps * multiplier
        result = run_sma_backtest(
            hold_px, hold_dates, initial_cash=initial_cash,
            fast_window=fast_window, slow_window=slow_window,
            fee_rate=fee, slippage_bps=slip_bps,
            periods_per_year=periods_per_year, force_close_at_end=True,
            cash_annual_yield_pct=cash_annual_yield_pct,
        )
        slip = slip_bps / 10000.0
        buy_price = hold_px[0] * (1 + slip)
        quantity = initial_cash / (buy_price * (1 + fee))
        sell_value = quantity * hold_px[-1] * (1 - slip) * (1 - fee)
        buy_hold_return = (sell_value / initial_cash - 1) * 100
        scenarios.append({
            "scenario": label,
            "fee_rate_pct_one_way": fee * 100,
            "slippage_bps_one_way": slip_bps,
            "strategy_return_pct": result.total_return_pct,
            "cash_return_pct": cash_return,
            "excess_vs_cash_pct": result.total_return_pct - cash_return,
            "buy_hold_return_pct": buy_hold_return,
            "excess_vs_buy_hold_pct": result.total_return_pct - buy_hold_return,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
            "trades": result.trades,
            "fees_paid": result.fees_paid,
            "slippage_paid": result.slippage_paid,
        })
    return {
        "fast_window": fast_window,
        "slow_window": slow_window,
        "train_end_date": labels[split - 1],
        "holdout_start_date": hold_dates[0],
        "holdout_end_date": hold_dates[-1],
        "holdout_bars": len(hold_px),
        "scenarios": scenarios,
        "parameters_frozen_across_cost_scenarios": True,
    }
