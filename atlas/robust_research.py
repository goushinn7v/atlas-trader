"""Robust SMA selection and untouched holdout validation.

All parameter selection happens strictly before the final holdout segment.
Paper research only; no live execution.
"""
from __future__ import annotations

import math
from statistics import median, pstdev
from typing import Iterable

from atlas.backtest import run_sma_backtest


def robust_sma_holdout(
    prices: Iterable[float],
    dates: Iterable[str],
    initial_cash: float = 10_000.0,
    fast_windows: Iterable[int] = (3, 5, 8, 10, 15),
    slow_windows: Iterable[int] = (15, 20, 30, 40, 50),
    holdout_fraction: float = 0.20,
    cash_annual_yield_pct: float = 3.5,
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
) -> dict:
    """Choose robust parameters on pre-holdout blocks, then test once on holdout.

    The final chronological holdout is never used in parameter selection.
    Selection rewards median validation return, penalizes median drawdown and
    dispersion across validation blocks. Holdout regimes are labeled from
    trailing-only 50-bar SMA and its prior value.
    """
    px = [float(x) for x in prices]
    labels = [str(x) for x in dates]
    if len(px) != len(labels) or len(px) < 100:
        raise ValueError("至少需要 100 根且日期与价格长度一致的日线数据。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须为有限正数。")
    if any(not x.strip() for x in labels) or len(set(labels)) != len(labels):
        raise ValueError("日期不能为空或重复。")
    if any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须严格按时间递增。")
    if not 0.10 <= holdout_fraction <= 0.40:
        raise ValueError("未触碰留出比例必须在 10% 到 40% 之间。")
    if not math.isfinite(cash_annual_yield_pct) or cash_annual_yield_pct < 0:
        raise ValueError("现金年化收益率必须是非负有限数。")

    split = int(len(px) * (1 - holdout_fraction))
    train_px, train_dates = px[:split], labels[:split]
    hold_px, hold_dates = px[split:], labels[split:]
    fasts = sorted(set(int(x) for x in fast_windows))
    slows = sorted(set(int(x) for x in slow_windows))
    candidates = [(f, s) for f in fasts for s in slows if 2 <= f < s]
    if not candidates:
        raise ValueError("没有合法的快慢均线组合。")

    # Three sequential validation blocks inside the pre-holdout region.
    block_size = len(train_px) // 3
    if block_size < max(slows) + 2:
        raise ValueError("留出前训练数据不足以容纳三个独立验证区间；请增加历史数据或缩小慢均线候选。")
    blocks = []
    for i in range(3):
        start = i * block_size
        end = (i + 1) * block_size if i < 2 else len(train_px)
        blocks.append((start, end))

    scored = []
    for fast, slow in candidates:
        if any(end - start < slow + 2 for start, end in blocks):
            continue
        results = [
            run_sma_backtest(
                train_px[start:end], train_dates[start:end],
                initial_cash=initial_cash, fast_window=fast, slow_window=slow,
                fee_rate=fee_rate, slippage_bps=slippage_bps,
                periods_per_year=periods_per_year, force_close_at_end=True,
                cash_annual_yield_pct=cash_annual_yield_pct,
            )
            for start, end in blocks
        ]
        returns = [r.total_return_pct for r in results]
        drawdowns = [r.max_drawdown_pct for r in results]
        # Robust objective: median return less downside and instability penalties.
        score = median(returns) - 0.50 * median(drawdowns) - 0.25 * pstdev(returns)
        scored.append({
            "fast_window": fast, "slow_window": slow, "robust_score": score,
            "median_validation_return_pct": median(returns),
            "median_validation_drawdown_pct": median(drawdowns),
            "validation_return_dispersion_pct": pstdev(returns),
            "validation_block_returns_pct": returns,
        })
    if not scored:
        raise ValueError("没有参数组合能适配训练验证区间。")
    scored.sort(key=lambda x: (x["robust_score"], -x["slow_window"], -x["fast_window"]), reverse=True)
    selected = scored[0]

    # One untouched final test. Force liquidation so cash and benchmark endpoints match.
    result = run_sma_backtest(
        hold_px, hold_dates, initial_cash=initial_cash,
        fast_window=selected["fast_window"], slow_window=selected["slow_window"],
        fee_rate=fee_rate, slippage_bps=slippage_bps,
        periods_per_year=periods_per_year, force_close_at_end=True,
    )
    bars = len(hold_px) - 1
    cash_final = initial_cash * (1 + cash_annual_yield_pct / 100) ** (bars / periods_per_year)
    cash_return = (cash_final / initial_cash - 1) * 100
    # Matched buy-and-hold: enter on the first holdout close and liquidate
    # on the final close, charging both entry/exit fee and slippage.
    slip = slippage_bps / 10000.0
    bh_buy = hold_px[0] * (1 + slip)
    bh_qty = initial_cash / (bh_buy * (1 + fee_rate))
    bh_sell = hold_px[-1] * (1 - slip)
    bh_final = bh_qty * bh_sell * (1 - fee_rate)
    buy_hold_return = (bh_final / initial_cash - 1) * 100

    # Classify each holdout bar using trailing-only SMA50 and its value 5 bars earlier.
    curve = result.equity_curve
    daily = []
    prior_equity = float(initial_cash)
    for j, point in enumerate(curve):
        equity = float(point["equity"])
        daily_return = equity / prior_equity - 1 if prior_equity else 0.0
        prior_equity = equity
        absolute = split + j
        if absolute < 55:
            regime = "数据不足"
        else:
            sma_now = sum(px[absolute-50:absolute]) / 50
            sma_prev = sum(px[absolute-55:absolute-5]) / 50
            close = px[absolute]
            if close > sma_now and sma_now > sma_prev:
                regime = "上行趋势"
            elif close < sma_now and sma_now < sma_prev:
                regime = "下行趋势"
            else:
                regime = "震荡/混合"
        daily.append((regime, daily_return))
    regime_rows = []
    for regime in ("上行趋势", "下行趋势", "震荡/混合", "数据不足"):
        vals = [ret for name, ret in daily if name == regime]
        if vals:
            growth = math.prod(1 + x for x in vals) - 1
            regime_rows.append({
                "regime": regime, "bars": len(vals),
                "strategy_return_pct": growth * 100,
                "mean_bar_return_pct": sum(vals) / len(vals) * 100,
            })

    return {
        "selected": selected,
        "candidate_scores": scored,
        "train_end_date": train_dates[-1],
        "holdout_start_date": hold_dates[0],
        "holdout_end_date": hold_dates[-1],
        "holdout_bars": len(hold_px),
        "holdout_strategy_return_pct": result.total_return_pct,
        "holdout_max_drawdown_pct": result.max_drawdown_pct,
        "holdout_sharpe_ratio": result.sharpe_ratio,
        "holdout_trades": result.trades,
        "holdout_fees_paid": result.fees_paid,
        "holdout_slippage_paid": result.slippage_paid,
        "cash_annual_yield_pct": cash_annual_yield_pct,
        "cash_return_pct": cash_return,
        "cash_final_equity": cash_final,
        "strategy_excess_vs_cash_pct": result.total_return_pct - cash_return,
        "buy_hold_return_pct": buy_hold_return,
        "strategy_excess_vs_buy_hold_pct": result.total_return_pct - buy_hold_return,
        "regime_performance": regime_rows,
        "methodology": (
            "先按时间顺序保留末段留出集；仅在此前训练区间的三个连续验证块中选择参数。"
            "评分=验证收益中位数−0.5×回撤中位数−0.25×收益离散度；"
            "最终留出集只评估一次。市场阶段按仅使用历史数据的 SMA50 及其 5 根前斜率分类。"
        ),
    }
