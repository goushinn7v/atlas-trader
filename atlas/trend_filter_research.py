"""Training-selected trend-filter comparison for paper SMA research."""
from __future__ import annotations

import math
from statistics import median, pstdev
from typing import Iterable

from atlas.backtest import run_sma_backtest


def _score(returns: list[float], drawdowns: list[float]) -> float:
    return median(returns) - 0.50 * median(drawdowns) - 0.25 * pstdev(returns)


def trend_filter_holdout(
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
    filter_windows: Iterable[int] = (50, 100, 150, 200),
) -> dict:
    """Select filter window on three pre-holdout blocks; evaluate once on holdout."""
    px = [float(x) for x in prices]
    labels = [str(x) for x in dates]
    if len(px) != len(labels) or len(px) < 300:
        raise ValueError("Trend-filter research needs at least 300 aligned daily bars.")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("Prices must be finite and positive.")
    if any(not x.strip() for x in labels) or any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("Dates must be non-empty and strictly increasing.")
    if not 0.10 <= holdout_fraction <= 0.40:
        raise ValueError("Holdout fraction must be between 10% and 40%.")
    if not 2 <= fast_window < slow_window:
        raise ValueError("Require 2 <= fast_window < slow_window.")
    split = int(len(px) * (1 - holdout_fraction))
    train_px, train_dates = px[:split], labels[:split]
    hold_px, hold_dates = px[split:], labels[split:]
    block_size = len(train_px) // 3
    candidates: list[int | None] = [None] + sorted(set(int(x) for x in filter_windows))
    if block_size < max([slow_window] + [x for x in candidates if x is not None]) + 3:
        raise ValueError("Insufficient pre-holdout history for the requested trend filters.")
    blocks = []
    for i in range(3):
        start = i * block_size
        end = (i + 1) * block_size if i < 2 else len(train_px)
        blocks.append((start, end))

    scored = []
    for window in candidates:
        results = [
            run_sma_backtest(
                train_px[start:end], train_dates[start:end],
                initial_cash=initial_cash, fast_window=fast_window, slow_window=slow_window,
                fee_rate=fee_rate, slippage_bps=slippage_bps,
                periods_per_year=periods_per_year, force_close_at_end=True,
                cash_annual_yield_pct=cash_annual_yield_pct,
                trend_filter_window=window,
            )
            for start, end in blocks
        ]
        returns = [r.total_return_pct for r in results]
        drawdowns = [r.max_drawdown_pct for r in results]
        scored.append({
            "trend_filter_window": window,
            "validation_block_returns_pct": returns,
            "median_validation_return_pct": median(returns),
            "median_validation_drawdown_pct": median(drawdowns),
            "validation_return_dispersion_pct": pstdev(returns),
            "robust_score": _score(returns, drawdowns),
        })
    scored.sort(key=lambda x: x["robust_score"], reverse=True)
    selected = scored[0]["trend_filter_window"]

    def evaluate(series: list[float], day_labels: list[str], window: int | None) -> dict:
        result = run_sma_backtest(
            series, day_labels, initial_cash=initial_cash,
            fast_window=fast_window, slow_window=slow_window,
            fee_rate=fee_rate, slippage_bps=slippage_bps,
            periods_per_year=periods_per_year, force_close_at_end=True,
            cash_annual_yield_pct=cash_annual_yield_pct,
            trend_filter_window=window,
        )
        return {
            "trend_filter_window": window,
            "strategy_return_pct": result.total_return_pct,
            "cash_return_pct": (1 + cash_annual_yield_pct / 100) ** ((len(series)-1)/periods_per_year) * 100 - 100,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
            "round_trips": result.trades,
            "fees_paid": result.fees_paid,
            "slippage_paid": result.slippage_paid,
            "cost_drag_pct_initial_cash": (result.fees_paid + result.slippage_paid) / initial_cash * 100,
            "final_equity": result.final_equity,
        }

    baseline = evaluate(hold_px, hold_dates, None)
    filtered = evaluate(hold_px, hold_dates, selected)
    slip = slippage_bps / 10000.0
    bh_entry = hold_px[0] * (1 + slip) * (1 + fee_rate)
    bh_exit = hold_px[-1] * (1 - slip) * (1 - fee_rate)
    buy_hold_return = (initial_cash / bh_entry * bh_exit / initial_cash - 1) * 100
    cash_return = (1 + cash_annual_yield_pct / 100) ** ((len(hold_px)-1)/periods_per_year) * 100 - 100
    for row in (baseline, filtered):
        row["cash_return_pct"] = cash_return
        row["buy_hold_return_pct"] = buy_hold_return
        row["excess_vs_cash_pct"] = row["strategy_return_pct"] - cash_return
        row["excess_vs_buy_hold_pct"] = row["strategy_return_pct"] - buy_hold_return

    return {
        "paper_only": True,
        "methodology": "原始 SMA 与趋势过滤共用训练段选出的 SMA 参数；过滤窗口（含不启用过滤的基准）只在留出集之前的三个连续验证块中选择；留出集仅评估一次。过滤条件使用执行日之前已完成的收盘价与其 trailing SMA。",
        "train_end_date": train_dates[-1],
        "holdout_start_date": hold_dates[0],
        "holdout_end_date": hold_dates[-1],
        "holdout_bars": len(hold_px),
        "base_sma_parameters": {"fast_window": fast_window, "slow_window": slow_window},
        "selected_filter_window": selected,
        "selection_scores": scored,
        "benchmarks": {"cash_return_pct": cash_return, "buy_hold_return_pct": buy_hold_return},
        "holdout_comparison": {"original_sma": baseline, "trend_filtered_sma": filtered},
        "trade_frequency_change": {
            "original_round_trips": baseline["round_trips"],
            "filtered_round_trips": filtered["round_trips"],
            "round_trips_reduced": baseline["round_trips"] - filtered["round_trips"],
        },
    }
