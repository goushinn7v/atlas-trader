"""Trade-level execution and signal-timing audit for paper SMA research."""
from __future__ import annotations

import math
from typing import Iterable

from atlas.backtest import run_sma_backtest


def audit_sma_execution(
    prices: Iterable[float],
    dates: Iterable[str],
    fast_window: int,
    slow_window: int,
    initial_cash: float = 10_000.0,
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
    cash_annual_yield_pct: float = 0.0,
) -> dict:
    """Re-run a fixed SMA rule and expose every completed round trip.

    Signals on bar i use only closes in [i-window, i), then fill at bar i.
    This checks implementation timing; it does not prove the source data itself
    is free of revisions, survivorship bias, or corporate-action problems.
    """
    px = [float(x) for x in prices]
    labels = [str(x).strip() for x in dates]
    if len(px) != len(labels) or len(px) < 100:
        raise ValueError("至少需要 100 根且日期与价格长度一致的日线。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须为有限正数。")
    if any(not x for x in labels) or any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须非空且严格递增。")
    if isinstance(fast_window, bool) or isinstance(slow_window, bool) or not 2 <= fast_window < slow_window:
        raise ValueError("均线参数必须满足 2 <= fast_window < slow_window。")

    result = run_sma_backtest(
        px, labels, initial_cash=initial_cash, fast_window=fast_window,
        slow_window=slow_window, fee_rate=fee_rate,
        slippage_bps=slippage_bps, periods_per_year=periods_per_year,
        force_close_at_end=True,
        cash_annual_yield_pct=cash_annual_yield_pct,
    )
    index = {label: i for i, label in enumerate(labels)}
    expected = []
    for i in range(slow_window, len(px)):
        fast = sum(px[i-fast_window:i]) / fast_window
        slow = sum(px[i-slow_window:i]) / slow_window
        expected.append((labels[i], "BUY" if fast > slow else "SELL"))

    # A forced end-of-test liquidation is an accounting close, not a fresh SMA signal.
    observed = [(row["date"], row["side"]) for row in result.trades_log]
    expected_actions = {(day, side) for day, side in expected}
    timing_mismatches = [
        {"date": row["date"], "side": row["side"], "reason": "成交动作与前序收盘价生成的信号不一致"}
        for row in result.trades_log
        if not row.get("forced_liquidation", False)
        and (row["date"], row["side"]) not in expected_actions
    ]

    completed = []
    open_buy = None
    for row in result.trades_log:
        if row["side"] == "BUY":
            if open_buy is not None:
                timing_mismatches.append({
                    "date": row["date"], "side": "BUY",
                    "reason": "出现上一笔尚未平仓时再次买入",
                })
            open_buy = row
        elif row["side"] == "SELL":
            if open_buy is None:
                timing_mismatches.append({
                    "date": row["date"], "side": "SELL", "reason": "卖出没有对应买入",
                })
                continue
            entry_i, exit_i = index[open_buy["date"]], index[row["date"]]
            completed.append({
                "entry_date": open_buy["date"],
                "exit_date": row["date"],
                "entry_close": px[entry_i],
                "entry_fill": open_buy["price"],
                "exit_close": px[exit_i],
                "exit_fill": row["price"],
                "quantity": row["quantity"],
                "holding_bars": exit_i - entry_i,
                "entry_fee": open_buy["fee"],
                "exit_fee": row["fee"],
                "net_trade_pnl": row.get("trade_pnl"),
                "forced_liquidation": bool(row.get("forced_liquidation", False)),
            })
            open_buy = None

    if open_buy is not None:
        timing_mismatches.append({
            "date": open_buy["date"], "side": "BUY",
            "reason": "回测结束仍有未平仓买入；审计要求强制平仓",
        })

    wins = sum(1 for trade in completed if (trade["net_trade_pnl"] or 0) > 0)
    losses = sum(1 for trade in completed if (trade["net_trade_pnl"] or 0) < 0)
    return {
        "paper_only": True,
        "parameters": {"fast_window": fast_window, "slow_window": slow_window},
        "period": {"start_date": labels[0], "end_date": labels[-1], "bars": len(px)},
        "execution_model": {
            "signal_rule": "bar i 的信号仅使用 i 之前已完成的收盘价；成交按 bar i 收盘价加/减滑点。",
            "force_close_at_end": True,
            "cash_annual_yield_pct": cash_annual_yield_pct,
            "fee_rate_pct_one_way": fee_rate * 100,
            "slippage_bps_one_way": slippage_bps,
        },
        "summary": {
            "strategy_return_pct": result.total_return_pct,
            "trades": result.trades,
            "completed_round_trips": len(completed),
            "winning_trades": wins,
            "losing_trades": losses,
            "win_rate_pct": wins / len(completed) * 100 if completed else 0.0,
            "fees_paid": result.fees_paid,
            "slippage_paid": result.slippage_paid,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
        },
        "signal_timing_audit": {
            "observed_actions": len(observed),
            "timing_mismatches": timing_mismatches,
            "passed": not timing_mismatches,
        },
        "trades": completed,
    }
