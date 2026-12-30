"""Walk-forward and transaction-cost robustness tools for paper research."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import math

from atlas.backtest import run_sma_backtest


@dataclass
class WalkForwardFold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    selected_fast_window: int
    selected_slow_window: int
    train_return_pct: float
    test_return_pct: float
    test_max_drawdown_pct: float
    test_trades: int
    buy_count: int
    sell_count: int
    open_position: bool
    realized_pnl: float
    unrealized_pnl: float
    fees_paid: float
    slippage_paid: float
    total_costs: float
    pnl_contribution: float
    warmup_start: int
    warmup_end: int
    first_tradable_bar: int
    first_tradable_date: str
    forced_exit_return_pct: float
    forced_exit_final_equity: float
    forced_exit_fees_paid: float
    forced_exit_slippage_paid: float
    forced_exit_realized_pnl: float


def walk_forward_sma(
    prices: Iterable[float],
    dates: Iterable[str] | None = None,
    initial_cash: float = 10_000.0,
    train_size: int = 180,
    test_size: int = 60,
    step_size: int | None = None,
    fast_windows: Iterable[int] = (3, 5, 8, 10),
    slow_windows: Iterable[int] = (15, 20, 30, 40),
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
) -> dict:
    """Select SMA parameters on each trailing train window, then test once.

    Each test fold starts with fresh cash. Its first slow_window observations
    are indicator warm-up bars and are not traded by the SMA backtester.
    No test-fold prices are used to select that fold's parameters.
    """
    px = [float(value) for value in prices]
    labels = [str(value) for value in dates] if dates is not None else [str(i) for i in range(len(px))]
    if len(labels) != len(px):
        raise ValueError("Dates and prices must have equal lengths.")
    if train_size < 20 or test_size < 22:
        raise ValueError("Train size must be at least 20 and test size at least 22.")
    step = test_size if step_size is None else step_size
    if step < test_size:
        raise ValueError("Step size must be at least the test size to avoid overlapping out-of-sample folds.")
    fasts = sorted(set(int(x) for x in fast_windows))
    slows = sorted(set(int(x) for x in slow_windows))
    candidates = [(f, s) for f in fasts for s in slows if 2 <= f < s and s + 2 <= train_size and s + 2 <= test_size]
    if not candidates:
        raise ValueError("No valid fast/slow parameter pairs fit both train and test windows.")
    if any(not math.isfinite(value) or value <= 0 for value in px):
        raise ValueError("Prices must be finite positive numbers.")
    if any(not label.strip() for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("Dates must be non-empty and unique.")
    if any(current <= previous for previous, current in zip(labels, labels[1:])):
        raise ValueError("Dates must be in strictly increasing chronological order.")
    folds: list[WalkForwardFold] = []
    start = 0
    while start + train_size + test_size <= len(px):
        train_start, train_end = start, start + train_size
        test_start, test_end = train_end, train_end + test_size
        best = None
        for fast, slow in candidates:
            result = run_sma_backtest(
                px[train_start:train_end], labels[train_start:train_end],
                initial_cash=initial_cash, fast_window=fast, slow_window=slow,
                fee_rate=fee_rate, slippage_bps=slippage_bps,
                periods_per_year=periods_per_year,
            )
            # Tie-break toward simpler (shorter) parameter pairs deterministically.
            score = (result.total_return_pct, -slow, -fast)
            if best is None or score > best[0]:
                best = (score, fast, slow, result.total_return_pct)
        _, chosen_fast, chosen_slow, train_return = best
        test_result = run_sma_backtest(
            px[test_start:test_end], labels[test_start:test_end],
            initial_cash=initial_cash, fast_window=chosen_fast,
            slow_window=chosen_slow, fee_rate=fee_rate,
            slippage_bps=slippage_bps, periods_per_year=periods_per_year,
        )
        forced_result = run_sma_backtest(
            px[test_start:test_end], labels[test_start:test_end],
            initial_cash=initial_cash, fast_window=chosen_fast,
            slow_window=chosen_slow, fee_rate=fee_rate,
            slippage_bps=slippage_bps, periods_per_year=periods_per_year,
            force_close_at_end=True,
        )
        forced_realized_pnl = sum(
            float(trade.get("trade_pnl", 0.0))
            for trade in forced_result.trades_log if trade["side"] == "SELL"
        )
        buys = [trade for trade in test_result.trades_log if trade["side"] == "BUY"]
        sells = [trade for trade in test_result.trades_log if trade["side"] == "SELL"]
        open_position = len(buys) > len(sells)
        realized_pnl = sum(float(trade.get("trade_pnl", 0.0)) for trade in sells)
        unrealized_pnl = 0.0
        if open_position:
            last_buy = buys[-1]
            last_close = float(test_result.equity_curve[-1]["price"])
            unrealized_pnl = float(last_buy["quantity"]) * (last_close - float(last_buy["price"]) * (1 + fee_rate))
        warmup_end = test_start + chosen_slow - 1
        first_tradable = test_start + chosen_slow
        folds.append(WalkForwardFold(
            train_start, train_end - 1, test_start, test_end - 1,
            chosen_fast, chosen_slow, train_return,
            test_result.total_return_pct, test_result.max_drawdown_pct,
            test_result.trades, len(buys), len(sells), open_position,
            realized_pnl, unrealized_pnl, test_result.fees_paid,
            test_result.slippage_paid, test_result.fees_paid + test_result.slippage_paid,
            initial_cash * test_result.total_return_pct / 100,
            test_start, warmup_end, first_tradable, labels[first_tradable],
            forced_result.total_return_pct, forced_result.final_equity,
            forced_result.fees_paid, forced_result.slippage_paid,
            forced_realized_pnl,
        ))
        start += step
    if not folds:
        raise ValueError("Not enough observations for one complete train + test fold.")
    continuous_oos = None
    if step == test_size:
        cash, qty = float(initial_cash), 0.0
        continuous_fees = 0.0
        continuous_slippage = 0.0
        continuous_buys = 0
        continuous_sells = 0
        continuous_log = []
        for fold in folds:
            test_start, test_end = fold.test_start, fold.test_end + 1
            fast, slow = fold.selected_fast_window, fold.selected_slow_window
            for i in range(test_start, test_end):
                if i - test_start < slow:
                    continue
                fast_avg = sum(px[i-fast:i]) / fast
                slow_avg = sum(px[i-slow:i]) / slow
                price = px[i]
                if fast_avg > slow_avg and qty == 0:
                    fill = price * (1 + slippage_bps / 10000)
                    qty = cash / (fill * (1 + fee_rate))
                    notional = qty * fill
                    fee = notional * fee_rate
                    continuous_slippage += qty * (fill - price)
                    continuous_fees += fee
                    cash -= notional + fee
                    continuous_buys += 1
                    continuous_log.append({"date": labels[i], "side": "BUY", "price": fill})
                elif fast_avg <= slow_avg and qty > 0:
                    fill = price * (1 - slippage_bps / 10000)
                    notional = qty * fill
                    fee = notional * fee_rate
                    continuous_slippage += qty * (price - fill)
                    continuous_fees += fee
                    cash += notional - fee
                    qty = 0.0
                    continuous_sells += 1
                    continuous_log.append({"date": labels[i], "side": "SELL", "price": fill})
        if qty > 0:
            price = px[folds[-1].test_end]
            fill = price * (1 - slippage_bps / 10000)
            notional = qty * fill
            fee = notional * fee_rate
            continuous_slippage += qty * (price - fill)
            continuous_fees += fee
            cash += notional - fee
            qty = 0.0
            continuous_sells += 1
            continuous_log.append({"date": labels[folds[-1].test_end], "side": "FORCED_SELL", "price": fill})
        continuous_final = cash
        first_oos = folds[0].test_start
        last_oos = folds[-1].test_end
        slip = slippage_bps / 10000
        bh_buy = px[first_oos] * (1 + slip)
        bh_qty = initial_cash / (bh_buy * (1 + fee_rate))
        bh_sell = px[last_oos] * (1 - slip)
        bh_final = bh_qty * bh_sell * (1 - fee_rate)
        continuous_oos = {
            "final_equity": continuous_final,
            "return_pct": (continuous_final / initial_cash - 1) * 100,
            "buy_count": continuous_buys,
            "sell_count": continuous_sells,
            "fees_paid": continuous_fees,
            "slippage_paid": continuous_slippage,
            "total_costs": continuous_fees + continuous_slippage,
            "buy_hold_final_equity": bh_final,
            "buy_hold_return_pct": (bh_final / initial_cash - 1) * 100,
            "excess_return_pct": (continuous_final / initial_cash - bh_final / initial_cash) * 100,
            "forced_liquidated": True,
            "trades_log": continuous_log,
        }
    compounded = 1.0
    contribution_rows = []
    for fold in folds:
        before = compounded
        compounded *= 1 + fold.test_return_pct / 100
        contribution_rows.append(initial_cash * before * fold.test_return_pct / 100)
    return {
        "folds": [asdict(fold) for fold in folds],
        "audit": {
            "buy_count": sum(f.buy_count for f in folds),
            "sell_count": sum(f.sell_count for f in folds),
            "open_position_folds": sum(f.open_position for f in folds),
            "realized_pnl": sum(f.realized_pnl for f in folds),
            "unrealized_pnl": sum(f.unrealized_pnl for f in folds),
            "fees_paid": sum(f.fees_paid for f in folds),
            "slippage_paid": sum(f.slippage_paid for f in folds),
            "total_costs": sum(f.total_costs for f in folds),
            "net_pnl_sum_independent_folds": sum(f.pnl_contribution for f in folds),
            "compounded_pnl_contribution": sum(contribution_rows),
            "forced_exit_fees_paid": sum(f.forced_exit_fees_paid for f in folds),
            "forced_exit_slippage_paid": sum(f.forced_exit_slippage_paid for f in folds),
            "forced_exit_realized_pnl": sum(f.forced_exit_realized_pnl for f in folds),
        },
        "continuous_oos": continuous_oos,
        "fold_count": len(folds),
        "compounded_oos_return_pct": (compounded - 1) * 100,
        "mean_oos_return_pct": sum(f.test_return_pct for f in folds) / len(folds),
        "positive_oos_folds": sum(f.test_return_pct > 0 for f in folds),
        "methodology": "参数仅在各折训练窗口内按训练总收益选择；测试折独立现金起点，测试窗口前 slow_window 根K线作为不交易预热。",
    }


def fee_sensitivity(
    prices: Iterable[float],
    dates: Iterable[str] | None = None,
    fast_window: int = 5,
    slow_window: int = 20,
    fee_rates: Iterable[float] = (0.0, 0.0005, 0.001, 0.002, 0.005),
    initial_cash: float = 10_000.0,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
) -> list[dict]:
    """Re-run identical strategy parameters under alternative one-way fees."""
    rows = []
    for rate in fee_rates:
        result = run_sma_backtest(
            prices, dates, initial_cash=initial_cash,
            fast_window=fast_window, slow_window=slow_window,
            fee_rate=float(rate), slippage_bps=slippage_bps,
            periods_per_year=periods_per_year,
        )
        rows.append({
            "fee_rate_pct": float(rate) * 100,
            "total_return_pct": result.total_return_pct,
            "max_drawdown_pct": result.max_drawdown_pct,
            "trades": result.trades,
            "fees_paid": result.fees_paid,
            "slippage_paid": result.slippage_paid,
            "sharpe_ratio": result.sharpe_ratio,
        })
    return rows


def compare_strategies(
    prices: Iterable[float],
    dates: Iterable[str] | None = None,
    initial_cash: float = 10_000.0,
    parameter_pairs: Iterable[tuple[int, int]] = ((3, 15), (5, 20), (8, 30), (10, 40)),
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    periods_per_year: int = 252,
) -> dict:
    """Compare fixed SMA configurations with the matched buy-and-hold baseline.

    This is a full-sample descriptive comparison, not an out-of-sample test.
    Use walk_forward_sma for parameter selection and subsequent testing.
    """
    px = [float(value) for value in prices]
    labels = list(dates) if dates is not None else None
    if not px:
        raise ValueError("Prices must not be empty.")
    rows = []
    for fast, slow in parameter_pairs:
        result = run_sma_backtest(
            px, labels, initial_cash=initial_cash,
            fast_window=int(fast), slow_window=int(slow),
            fee_rate=fee_rate, slippage_bps=slippage_bps,
            periods_per_year=periods_per_year,
        )
        rows.append({
            "strategy": f"SMA {fast}/{slow}",
            "fast_window": int(fast),
            "slow_window": int(slow),
            "total_return_pct": result.total_return_pct,
            "max_drawdown_pct": result.max_drawdown_pct,
            "sharpe_ratio": result.sharpe_ratio,
            "trades": result.trades,
            "fees_paid": result.fees_paid,
        })
    # All rows share the same buy-and-hold benchmark convention and data window.
    benchmark = run_sma_backtest(
        px, labels, initial_cash=initial_cash,
        fast_window=5, slow_window=20, fee_rate=fee_rate,
        slippage_bps=slippage_bps, periods_per_year=periods_per_year,
    )
    rows.append({
        "strategy": "Buy and hold",
        "fast_window": None,
        "slow_window": None,
        "total_return_pct": benchmark.buy_hold_return_pct,
        "max_drawdown_pct": None,
        "sharpe_ratio": None,
        "trades": 0,
        "fees_paid": initial_cash * fee_rate / (1 + fee_rate),
    })
    return {
        "rows": sorted(rows, key=lambda row: row["total_return_pct"], reverse=True),
        "note": "全样本对照仅用于描述；买入持有回撤和夏普未在此实现，不应与策略风险指标混为一谈。策略排序不构成未来表现预测。",
    }


def slippage_sensitivity(
    prices: Iterable[float],
    dates: Iterable[str] | None = None,
    fast_window: int = 5,
    slow_window: int = 20,
    slippage_values_bps: Iterable[float] = (0.0, 2.5, 5.0, 10.0, 20.0),
    fee_rate: float = 0.001,
    initial_cash: float = 10_000.0,
    periods_per_year: int = 252,
) -> list[dict]:
    """Re-run identical strategy parameters under alternative one-way slippage."""
    px = [float(value) for value in prices]
    labels = list(dates) if dates is not None else None
    rows = []
    for bps in slippage_values_bps:
        result = run_sma_backtest(
            px, labels, initial_cash=initial_cash,
            fast_window=fast_window, slow_window=slow_window,
            fee_rate=fee_rate, slippage_bps=float(bps),
            periods_per_year=periods_per_year,
        )
        rows.append({
            "slippage_bps_one_way": float(bps),
            "total_return_pct": result.total_return_pct,
            "max_drawdown_pct": result.max_drawdown_pct,
            "trades": result.trades,
            "fees_paid": result.fees_paid,
            "slippage_paid": result.slippage_paid,
            "sharpe_ratio": result.sharpe_ratio,
        })
    return rows
