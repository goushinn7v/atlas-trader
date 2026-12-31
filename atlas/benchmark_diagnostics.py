"""Matched holdout benchmark and regime diagnostics for paper research."""
from __future__ import annotations

import math
from typing import Iterable

from atlas.backtest import run_sma_backtest


def benchmark_regime_diagnostics(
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
    top_candidates: int = 5,
    candidate_scores: list[dict] | None = None,
) -> dict:
    """Compare SMA, cash and buy/hold on the exact same untouched holdout.

    Regime returns compound only the daily returns observed in that regime;
    they are diagnostic slices, not a sequential investable portfolio.
    """
    px = [float(x) for x in prices]
    labels = [str(x) for x in dates]
    if len(px) != len(labels) or len(px) < 100:
        raise ValueError("至少需要 100 根且日期与价格长度一致的日线。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须为有限正数。")
    if any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须严格按时间递增。")
    if not 0.10 <= holdout_fraction <= 0.40:
        raise ValueError("留出比例必须在 10% 到 40% 之间。")
    if not 2 <= fast_window < slow_window:
        raise ValueError("均线参数必须满足 2 <= fast_window < slow_window。")

    split = int(len(px) * (1 - holdout_fraction))
    hold_px, hold_dates = px[split:], labels[split:]
    strategy = run_sma_backtest(
        hold_px, hold_dates, initial_cash=initial_cash,
        fast_window=fast_window, slow_window=slow_window,
        fee_rate=fee_rate, slippage_bps=slippage_bps,
        periods_per_year=periods_per_year, force_close_at_end=True,
        cash_annual_yield_pct=cash_annual_yield_pct,
    )

    slip = slippage_bps / 10000.0
    buy_entry = hold_px[0] * (1 + slip) * (1 + fee_rate)
    buy_exit_factor = (1 - slip) * (1 - fee_rate)
    buy_hold_daily = []
    cash_daily = []
    strategy_daily = []
    previous_strategy_equity = float(initial_cash)
    daily_cash_rate = (1 + cash_annual_yield_pct / 100) ** (1 / periods_per_year) - 1
    for i, point in enumerate(strategy.equity_curve):
        equity = float(point["equity"])
        strategy_daily.append(equity / previous_strategy_equity - 1)
        previous_strategy_equity = equity
        cash_daily.append(0.0 if i == 0 else daily_cash_rate)
        buy_hold_daily.append(hold_px[i] / hold_px[i - 1] - 1 if i else 0.0)

    buy_hold_return = ((hold_px[-1] * buy_exit_factor / buy_entry) - 1) * 100
    cash_return = ((1 + cash_annual_yield_pct / 100) ** ((len(hold_px) - 1) / periods_per_year) - 1) * 100

    def compound(values: list[float]) -> float:
        return (math.prod(1 + x for x in values) - 1) * 100

    grouped: dict[str, list[int]] = {}
    for i in range(len(hold_px)):
        absolute = split + i
        if absolute < 55:
            regime = "数据不足"
        else:
            sma_now = sum(px[absolute - 50:absolute]) / 50
            sma_prev = sum(px[absolute - 55:absolute - 5]) / 50
            close = px[absolute]
            if close > sma_now and sma_now > sma_prev:
                regime = "上行趋势"
            elif close < sma_now and sma_now < sma_prev:
                regime = "下行趋势"
            else:
                regime = "震荡/混合"
        grouped.setdefault(regime, []).append(i)

    regime_rows = []
    for regime in ("上行趋势", "下行趋势", "震荡/混合", "数据不足"):
        indices = grouped.get(regime, [])
        if not indices:
            continue
        regime_rows.append({
            "regime": regime,
            "bars": len(indices),
            "strategy_return_pct": compound([strategy_daily[i] for i in indices]),
            "cash_return_pct": compound([cash_daily[i] for i in indices]),
            "buy_hold_price_return_pct": compound([buy_hold_daily[i] for i in indices]),
            "interpretation": "按该阶段出现的日收益独立复合（逐阶段单独计算）；不是阶段间连续持仓收益。",
        })

    scores = sorted(candidate_scores or [], key=lambda x: x.get("robust_score", float("-inf")), reverse=True)
    selected_blocks = list(scores[0].get("validation_block_returns_pct", [])) if scores else []
    cost_drag_pct = (strategy.fees_paid + strategy.slippage_paid) / initial_cash * 100
    return {
        "parameters": {"fast_window": fast_window, "slow_window": slow_window},
        "holdout": {
            "train_end_date": labels[split - 1],
            "start_date": hold_dates[0],
            "end_date": hold_dates[-1],
            "bars": len(hold_px),
        },
        "overall": {
            "strategy_return_pct": strategy.total_return_pct,
            "cash_return_pct": cash_return,
            "buy_hold_return_pct": buy_hold_return,
            "strategy_excess_vs_cash_pct": strategy.total_return_pct - cash_return,
            "strategy_excess_vs_buy_hold_pct": strategy.total_return_pct - buy_hold_return,
            "strategy_max_drawdown_pct": strategy.max_drawdown_pct,
            "strategy_sharpe_ratio": strategy.sharpe_ratio,
            "trades": strategy.trades,
            "fees_paid": strategy.fees_paid,
            "slippage_paid": strategy.slippage_paid,
            "fees_plus_slippage_pct_initial_cash": cost_drag_pct,
        },
        "regime_comparison": regime_rows,
        "parameter_stability": {
            "selected_validation_block_returns_pct": selected_blocks,
            "selected_positive_validation_blocks": sum(x > 0 for x in selected_blocks),
            "selected_validation_block_range_pct": (
                max(selected_blocks) - min(selected_blocks) if selected_blocks else None
            ),
            "top_candidates": [
                {
                    "fast_window": x["fast_window"],
                    "slow_window": x["slow_window"],
                    "robust_score": x["robust_score"],
                    "validation_block_returns_pct": x.get("validation_block_returns_pct", []),
                }
                for x in scores[:max(1, int(top_candidates))]
            ],
            "candidate_count": len(scores),
        },
        "regime_return_note": "分阶段收益是各阶段日收益的独立复合统计，不代表在阶段切换时重新投资的真实组合收益。",
        "paper_only": True,
    }
