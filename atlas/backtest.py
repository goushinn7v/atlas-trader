"""Long-only moving-average crossover backtester (paper research only)."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable
import math

@dataclass
class BacktestResult:
    initial_cash: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    trades: int
    win_rate_pct: float
    winning_trades: int
    losing_trades: int
    average_trade_pnl: float
    profit_factor: float | None
    fees_paid: float
    slippage_paid: float
    buy_hold_return_pct: float
    excess_return_pct: float
    annualized_return_pct: float
    annualized_volatility_pct: float
    sharpe_ratio: float
    periods_per_year: int
    equity_curve: list[dict]
    trades_log: list[dict]

    def summary(self):
        return {k: v for k, v in asdict(self).items() if k not in ("equity_curve", "trades_log")}


def run_sma_backtest(prices: Iterable[float], dates: Iterable[str] | None = None,
                     initial_cash: float = 10000.0, fast_window: int = 5,
                     slow_window: int = 20, fee_rate: float = 0.001,
                     slippage_bps: float = 5.0,
                     periods_per_year: int = 252,
                     force_close_at_end: bool = False,
                     cash_annual_yield_pct: float = 0.0,
                     trend_filter_window: int | None = None,
                     entry_confirmation_bars: int = 1,
                     minimum_holding_bars: int = 0) -> BacktestResult:
    px = [float(x) for x in prices]
    if fast_window < 2 or slow_window <= fast_window:
        raise ValueError("Require 2 <= fast_window < slow_window.")
    if len(px) < slow_window + 2:
        raise ValueError(f"Need at least slow_window + 2 prices ({slow_window + 2}).")
    if trend_filter_window is not None and (isinstance(trend_filter_window, bool) or not isinstance(trend_filter_window, int) or trend_filter_window < 2):
        raise ValueError("Trend filter window must be None or an integer >= 2.")
    if isinstance(entry_confirmation_bars, bool) or not isinstance(entry_confirmation_bars, int) or entry_confirmation_bars < 1:
        raise ValueError("Entry confirmation bars must be a positive integer.")
    if isinstance(minimum_holding_bars, bool) or not isinstance(minimum_holding_bars, int) or minimum_holding_bars < 0:
        raise ValueError("Minimum holding bars must be a non-negative integer.")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("Prices must be finite positive numbers.")
    numeric_inputs = {
        "initial_cash": initial_cash,
        "fee_rate": fee_rate,
        "slippage_bps": slippage_bps,
        "cash_annual_yield_pct": cash_annual_yield_pct,
    }
    if any(not math.isfinite(float(value)) for value in numeric_inputs.values()):
        raise ValueError("Initial cash, fee rate, and slippage must be finite numbers.")
    if initial_cash <= 0 or fee_rate < 0 or slippage_bps < 0 or cash_annual_yield_pct < 0:
        raise ValueError("Cash must be positive; fee and slippage cannot be negative.")
    if fee_rate >= 1:
        raise ValueError("Fee rate must be below 1 (100%).")
    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("Periods per year must be a positive integer.")
    if slippage_bps >= 10000:
        raise ValueError("Slippage must be below 10000 basis points to keep sell prices positive.")
    labels = [str(value).strip() for value in dates] if dates is not None else [f"{i:0{len(str(len(px)))}d}" for i in range(len(px))]
    if len(labels) != len(px):
        raise ValueError("Dates and prices must have equal lengths.")
    if any(not label for label in labels):
        raise ValueError("Dates must not contain empty values.")
    if len(set(labels)) != len(labels):
        raise ValueError("Dates must be unique; duplicate observations are not allowed.")
    if any(current <= previous for previous, current in zip(labels, labels[1:])):
        raise ValueError("Dates must be in strictly increasing chronological order.")
    cash, qty, fees, slippage_cost = float(initial_cash), 0.0, 0.0, 0.0
    entry_cost = None
    entry_bar = None
    long_signal_streak = 0
    closed_pnls = []
    log, curve = [], []
    slip = slippage_bps / 10000.0
    for i, price in enumerate(px):
        # Accrue interest only on uninvested cash over each completed bar interval.
        if i > 0 and cash > 0 and cash_annual_yield_pct > 0:
            cash *= (1 + cash_annual_yield_pct / 100) ** (1 / periods_per_year)
        action = None
        if i >= slow_window:
            # Signals use bars strictly before the current bar; fill occurs at current close.
            fast = sum(px[i-fast_window:i]) / fast_window
            slow = sum(px[i-slow_window:i]) / slow_window
            target_long = fast > slow
            if trend_filter_window is not None:
                # Use only completed closes before the current execution bar.
                if i < trend_filter_window + 1:
                    target_long = False
                else:
                    prior_close = px[i - 1]
                    prior_trend_sma = sum(px[i - trend_filter_window - 1:i - 1]) / trend_filter_window
                    target_long = target_long and prior_close > prior_trend_sma
            long_signal_streak = long_signal_streak + 1 if target_long else 0
            confirmed_long = long_signal_streak >= entry_confirmation_bars
            if confirmed_long and qty == 0 and not (force_close_at_end and i == len(px) - 1):
                fill = price * (1 + slip)
                q = cash / (fill * (1 + fee_rate))
                notional = q * fill
                slippage_cost += q * (fill - price)
                fee = notional * fee_rate
                cash -= notional + fee
                qty = q
                entry_cost = fill * (1 + fee_rate)
                entry_bar = i
                fees += fee
                action = "BUY"
                log.append({"date": labels[i], "side": action, "price": fill, "quantity": q, "fee": fee})
            elif not confirmed_long and qty > 0 and (entry_bar is None or i - entry_bar >= minimum_holding_bars):
                fill = price * (1 - slip)
                notional = qty * fill
                slippage_cost += qty * (price - fill)
                fee = notional * fee_rate
                pnl = qty * (fill - entry_cost) - fee
                cash += notional - fee
                closed_pnls.append(pnl)
                fees += fee
                log.append({"date": labels[i], "side": "SELL", "price": fill, "quantity": qty, "fee": fee, "trade_pnl": pnl})
                qty, entry_cost, entry_bar, action = 0.0, None, None, "SELL"
        curve.append({"date": labels[i], "equity": cash + qty * price, "price": price, "action": action or "HOLD"})
    if force_close_at_end and qty > 0:
        price = px[-1]
        fill = price * (1 - slip)
        notional = qty * fill
        slippage_cost += qty * (price - fill)
        fee = notional * fee_rate
        pnl = qty * (fill - entry_cost) - fee
        cash += notional - fee
        closed_pnls.append(pnl)
        fees += fee
        log.append({"date": labels[-1], "side": "SELL", "price": fill,
                    "quantity": qty, "fee": fee, "trade_pnl": pnl,
                    "forced_liquidation": True})
        qty, entry_cost, entry_bar = 0.0, None, None
        curve[-1]["equity"] = cash
        curve[-1]["action"] = "FORCED_SELL"
    final_equity = cash + qty * px[-1]
    peak, max_dd = float(initial_cash), 0.0
    for point in curve:
        peak = max(peak, point["equity"])
        if peak > 0:
            max_dd = max(max_dd, (peak - point["equity"]) / peak)
    # Mark-to-market benchmark: charge entry costs, but no hypothetical exit
    # costs because the strategy equity curve also values open positions at close.
    bh_buy = px[0] * (1 + slip)
    bh_qty = initial_cash / (bh_buy * (1 + fee_rate))
    bh_final = bh_qty * px[-1]
    bh_return = (bh_final / initial_cash - 1) * 100
    strategy_return = (final_equity / initial_cash - 1) * 100
    period_returns = []
    previous_equity = float(initial_cash)
    for point in curve:
        current_equity = float(point["equity"])
        period_returns.append(current_equity / previous_equity - 1)
        previous_equity = current_equity
    annualized_return = ((final_equity / initial_cash) ** (periods_per_year / len(period_returns)) - 1) * 100
    mean_return = sum(period_returns) / len(period_returns)
    variance = sum((value - mean_return) ** 2 for value in period_returns) / (len(period_returns) - 1) if len(period_returns) > 1 else 0.0
    annualized_volatility = math.sqrt(max(0.0, variance)) * math.sqrt(periods_per_year) * 100
    sharpe = (mean_return / math.sqrt(variance) * math.sqrt(periods_per_year)) if variance > 0 else 0.0
    wins = [p for p in closed_pnls if p > 0]
    losses = [p for p in closed_pnls if p < 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else (None if not wins else None)
    average_trade_pnl = sum(closed_pnls) / len(closed_pnls) if closed_pnls else 0.0
    return BacktestResult(float(initial_cash), final_equity,
        strategy_return, max_dd * 100,
        len(closed_pnls), (len(wins) / len(closed_pnls) * 100) if closed_pnls else 0.0,
        len(wins), len(losses), average_trade_pnl, profit_factor,
        fees, slippage_cost, bh_return, strategy_return - bh_return, annualized_return,
        annualized_volatility, sharpe, periods_per_year, curve, log)


def make_demo_prices(n: int = 240) -> tuple[list[str], list[float]]:
    """Deterministic synthetic series. Not historical or live market data."""
    prices, p = [], 100.0
    for i in range(n):
        drift = 0.0012 if (i // 40) % 2 == 0 else -0.00045
        wave = 0.008 * math.sin(i / 7.0) + 0.003 * math.sin(i / 2.9)
        p *= max(0.01, 1 + drift + wave)
        prices.append(round(p, 4))
    return [f"bar-{i+1:03d}" for i in range(n)], prices
