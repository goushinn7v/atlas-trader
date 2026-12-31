"""Short-term entry confirmation and minimum-hold research (paper only)."""
from __future__ import annotations
import math
from statistics import median, pstdev
from typing import Iterable
from atlas.backtest import run_sma_backtest


def short_term_trade_filter_holdout(
    prices: Iterable[float], dates: Iterable[str], fast_window: int, slow_window: int,
    initial_cash: float = 10000.0, holdout_fraction: float = 0.20,
    cash_annual_yield_pct: float = 3.5, fee_rate: float = 0.001,
    slippage_bps: float = 5.0, periods_per_year: int = 252,
    confirmation_options: Iterable[int] = (1, 2, 3),
    minimum_hold_options: Iterable[int] = (0, 5, 10),
) -> dict:
    """Select entry-confirmation/minimum-hold controls on pre-holdout blocks only."""
    px = [float(x) for x in prices]
    labels = [str(x).strip() for x in dates]
    if len(px) != len(labels) or len(px) < 150:
        raise ValueError("至少需要 150 根且日期与价格长度一致的日线。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须为有限正数。")
    if any(not x for x in labels) or any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须非空且严格递增。")
    if not 0.10 <= holdout_fraction <= 0.40:
        raise ValueError("留出比例必须在 10% 到 40% 之间。")
    split = int(len(px) * (1 - holdout_fraction))
    train_px, train_dates = px[:split], labels[:split]
    hold_px, hold_dates = px[split:], labels[split:]
    blocks = []
    block_size = len(train_px) // 3
    if block_size < slow_window + 2:
        raise ValueError("训练数据不足以容纳三个连续验证块。")
    for k in range(3):
        start = k * block_size
        end = (k + 1) * block_size if k < 2 else len(train_px)
        blocks.append((start, end))
    confirmations = sorted(set(int(x) for x in confirmation_options))
    minimum_holds = sorted(set(int(x) for x in minimum_hold_options))
    if not confirmations or any(x < 1 for x in confirmations):
        raise ValueError("入场确认根数必须为正整数。")
    if not minimum_holds or any(x < 0 for x in minimum_holds):
        raise ValueError("最短持仓根数不能为负数。")

    candidates = []
    for confirm in confirmations:
        for minimum_hold in minimum_holds:
            returns, drawdowns = [], []
            for start, end in blocks:
                result = run_sma_backtest(
                    train_px[start:end], train_dates[start:end], initial_cash=initial_cash,
                    fast_window=fast_window, slow_window=slow_window, fee_rate=fee_rate,
                    slippage_bps=slippage_bps, periods_per_year=periods_per_year,
                    force_close_at_end=True, cash_annual_yield_pct=cash_annual_yield_pct,
                    entry_confirmation_bars=confirm, minimum_holding_bars=minimum_hold,
                )
                returns.append(result.total_return_pct)
                drawdowns.append(result.max_drawdown_pct)
            score = median(returns) - 0.50 * median(drawdowns) - 0.25 * pstdev(returns)
            candidates.append({
                "entry_confirmation_bars": confirm, "minimum_holding_bars": minimum_hold,
                "robust_score": score, "validation_block_returns_pct": returns,
                "median_validation_return_pct": median(returns),
                "median_validation_drawdown_pct": median(drawdowns),
                "validation_return_dispersion_pct": pstdev(returns),
            })
    candidates.sort(key=lambda x: (x["robust_score"], -x["entry_confirmation_bars"], -x["minimum_holding_bars"]), reverse=True)
    selected = candidates[0]

    def evaluate(data_px, data_dates, confirm, minimum_hold):
        return run_sma_backtest(
            data_px, data_dates, initial_cash=initial_cash, fast_window=fast_window,
            slow_window=slow_window, fee_rate=fee_rate, slippage_bps=slippage_bps,
            periods_per_year=periods_per_year, force_close_at_end=True,
            cash_annual_yield_pct=cash_annual_yield_pct,
            entry_confirmation_bars=confirm, minimum_holding_bars=minimum_hold,
        )
    baseline = evaluate(hold_px, hold_dates, 1, 0)
    filtered = evaluate(hold_px, hold_dates, selected["entry_confirmation_bars"], selected["minimum_holding_bars"])
    bars = len(hold_px) - 1
    cash_return = ((1 + cash_annual_yield_pct / 100) ** (bars / periods_per_year) - 1) * 100
    slip = slippage_bps / 10000
    bh_qty = initial_cash / (hold_px[0] * (1 + slip) * (1 + fee_rate))
    bh_final = bh_qty * hold_px[-1] * (1 - slip) * (1 - fee_rate)
    buy_hold_return = (bh_final / initial_cash - 1) * 100

    def row(result):
        return {
            "strategy_return_pct": result.total_return_pct,
            "cash_return_pct": cash_return,
            "buy_hold_return_pct": buy_hold_return,
            "excess_vs_cash_pct": result.total_return_pct - cash_return,
            "excess_vs_buy_hold_pct": result.total_return_pct - buy_hold_return,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio, "trades": result.trades,
            "fees_paid": result.fees_paid, "slippage_paid": result.slippage_paid,
            "final_equity": result.final_equity,
        }
    return {
        "paper_only": True,
        "methodology": "固定原始 SMA 参数；仅在最终留出集之前的三个连续验证块中选择入场连续确认根数与最短持仓根数；留出集只评估一次。信号只使用执行日之前已完成的收盘价。",
        "base_sma_parameters": {"fast_window": fast_window, "slow_window": slow_window},
        "train_end_date": train_dates[-1], "holdout_start_date": hold_dates[0],
        "holdout_end_date": hold_dates[-1], "holdout_bars": len(hold_px),
        "selected_controls": selected,
        "selection_scores": candidates,
        "benchmarks": {"cash_return_pct": cash_return, "buy_hold_return_pct": buy_hold_return},
        "holdout_comparison": {"baseline_sma": row(baseline), "filtered_sma": row(filtered)},
        "trade_frequency_change": {"baseline_round_trips": baseline.trades, "filtered_round_trips": filtered.trades, "round_trips_reduced": baseline.trades - filtered.trades},
    }
