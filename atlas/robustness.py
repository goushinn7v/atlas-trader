"""Additional robustness checks for paper-only strategy research."""
from __future__ import annotations

from typing import Iterable
import math

from atlas.backtest import run_sma_backtest


def _validate(prices: Iterable[float], dates: Iterable[str] | None):
    px = [float(x) for x in prices]
    labels = [str(x) for x in dates] if dates is not None else [str(i) for i in range(len(px))]
    if len(px) != len(labels) or len(px) < 80:
        raise ValueError("需要至少 80 根且日期数量一致的历史数据。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须是有限正数。")
    if any(not x.strip() for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("日期不能为空或重复。")
    if any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须严格按时间递增。")
    return px, labels


def select_parameters(prices: Iterable[float], dates: Iterable[str] | None = None,
                      initial_cash: float = 10_000.0, fee_rate: float = 0.001,
                      slippage_bps: float = 5.0, periods_per_year: int = 252,
                      fast_windows=(3, 5, 8, 10), slow_windows=(15, 20, 30, 40)):
    """Select parameters using training-only risk-adjusted score, not raw return."""
    px, labels = _validate(prices, dates)
    candidates = []
    for fast in fast_windows:
        for slow in slow_windows:
            if 2 <= fast < slow and slow + 2 <= len(px):
                result = run_sma_backtest(px, labels, initial_cash=initial_cash,
                    fast_window=fast, slow_window=slow, fee_rate=fee_rate,
                    slippage_bps=slippage_bps, periods_per_year=periods_per_year)
                # Primary: Sharpe; tie-break: smaller drawdown, then return,
                # then fewer trades and simpler parameters.
                score = (result.sharpe_ratio, -abs(result.max_drawdown_pct),
                         result.total_return_pct, -result.trades, -slow, -fast)
                candidates.append((score, fast, slow, result))
    if not candidates:
        raise ValueError("训练数据不足以评估候选均线组合。")
    score, fast, slow, result = max(candidates, key=lambda x: x[0])
    return {
        "fast_window": fast, "slow_window": slow,
        "selection_score": score[0],
        "training_return_pct": result.total_return_pct,
        "training_max_drawdown_pct": result.max_drawdown_pct,
        "training_sharpe": result.sharpe_ratio,
        "training_trades": result.trades,
        "candidate_count": len(candidates),
        "rule": "训练段优先最大化夏普；并列时依次偏好较小回撤、较高收益、较少交易和较短均线。"
    }


def final_holdout_report(prices: Iterable[float], dates: Iterable[str] | None = None,
                         initial_cash: float = 10_000.0, fee_rate: float = 0.001,
                         slippage_bps: float = 5.0, periods_per_year: int = 252,
                         holdout_fraction: float = 0.20, min_train_bars: int = 180):
    """Reserve the latest contiguous segment; never use it for parameter selection."""
    px, labels = _validate(prices, dates)
    if not 0.10 <= holdout_fraction <= 0.35:
        raise ValueError("最终留出比例必须在 10% 到 35% 之间。")
    split = int(len(px) * (1 - holdout_fraction))
    if split < min_train_bars or len(px) - split < 22:
        raise ValueError("数据不足以同时保留训练段和最终留出段。")
    chosen = select_parameters(px[:split], labels[:split], initial_cash,
        fee_rate, slippage_bps, periods_per_year)
    fast, slow = chosen["fast_window"], chosen["slow_window"]
    hold_prices, hold_dates = px[split:], labels[split:]
    if len(hold_prices) < slow + 2:
        raise ValueError("最终留出段太短，无法完成指标预热。")
    strategy = run_sma_backtest(hold_prices, hold_dates, initial_cash,
        fast, slow, fee_rate, slippage_bps, periods_per_year, force_close_at_end=True)
    # The cash baseline is deliberately zero-yield; no interest-rate assumption
    # is silently introduced. It is a capital-preservation reference, not a deposit quote.
    cash_final = float(initial_cash)
    first_trade_index = slow
    slip = slippage_bps / 10000.0
    buy_price = hold_prices[first_trade_index] * (1 + slip)
    buy_qty = initial_cash / (buy_price * (1 + fee_rate))
    sell_price = hold_prices[-1] * (1 - slip)
    buy_hold_final = buy_qty * sell_price * (1 - fee_rate)
    # Regime labels use only trailing observations available before each bar.
    curve = strategy.equity_curve
    regime = {"趋势偏强": {"bars": 0, "strategy_return_pct": 0.0},
              "趋势偏弱": {"bars": 0, "strategy_return_pct": 0.0}}
    previous_equity = float(initial_cash)
    for offset, point in enumerate(curve):
        absolute_index = split + offset
        if absolute_index < 50:
            previous_equity = float(point["equity"])
            continue
        trailing = px[absolute_index-50:absolute_index]
        label = "趋势偏强" if px[absolute_index-1] >= sum(trailing)/50 else "趋势偏弱"
        bucket = regime[label]
        current_equity = float(point["equity"])
        if previous_equity > 0:
            bucket["strategy_return_pct"] += (current_equity / previous_equity - 1) * 100
        bucket["bars"] += 1
        previous_equity = current_equity
    return {
        "split_index": split, "train_start": labels[0], "train_end": labels[split-1],
        "holdout_start": labels[split], "holdout_end": labels[-1],
        "holdout_bars": len(hold_prices), "selection": chosen,
        "strategy_return_pct": strategy.total_return_pct,
        "strategy_final_equity": strategy.final_equity,
        "strategy_max_drawdown_pct": strategy.max_drawdown_pct,
        "strategy_sharpe": strategy.sharpe_ratio,
        "strategy_fees_paid": strategy.fees_paid,
        "strategy_slippage_paid": strategy.slippage_paid,
        "buy_hold_return_pct": (buy_hold_final / initial_cash - 1) * 100,
        "cash_return_pct": (cash_final / initial_cash - 1) * 100,
        "cash_final_equity": cash_final,
        "regime_performance": regime,
        "methodology": "最后一段数据完全留出；参数只在此前训练段按风险调整后评分选择。现金基准按零利息处理；市场阶段用每根K线之前的50根收盘价分类，避免前视。"
    }
