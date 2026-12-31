"""Risk-managed SMA paper backtest using the shared RiskManager.

Stop-loss thresholds generate alerts only, matching the live paper dashboard
semantics; they do not silently liquidate positions.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Iterable

from atlas.models import Asset, AssetClass, OrderRequest, Portfolio, Position, Side
from atlas.risk import RiskConfig, RiskManager


def run_risk_managed_sma_backtest(
    prices: Iterable[float],
    dates: Iterable[str] | None = None,
    initial_cash: float = 10_000.0,
    fast_window: int = 5,
    slow_window: int = 20,
    risk_config: RiskConfig | None = None,
    fee_rate: float = 0.001,
    slippage_bps: float = 5.0,
    asset_class: AssetClass = AssetClass.STOCK,
    symbol: str = "BACKTEST",
) -> dict:
    """Run SMA crossover bars through RiskManager before every simulated fill."""
    px = [float(p) for p in prices]
    labels = list(dates) if dates is not None else [f"bar-{i:04d}" for i in range(len(px))]
    if len(px) < slow_window + 2 or len(labels) != len(px):
        raise ValueError("Insufficient or mismatched price/date history.")
    if initial_cash <= 0 or fee_rate < 0 or slippage_bps < 0:
        raise ValueError("Invalid cash, fee, or slippage input.")
    if any(p <= 0 for p in px):
        raise ValueError("Prices must be positive.")
    config = risk_config or RiskConfig()
    manager = RiskManager(config)
    cash, quantity, average_price = float(initial_cash), 0.0, 0.0
    peak = initial_cash
    curve, trades, stop_alerts, rejected = [], [], [], []
    slip = slippage_bps / 10_000
    fallback_day = date.today()

    def portfolio(mark: float) -> Portfolio:
        pos = []
        if quantity > 0:
            pos = [Position(
                asset=Asset(symbol=symbol, asset_class=asset_class, venue="backtest"),
                quantity=quantity, average_price=average_price, market_price=mark,
            )]
        equity = cash + quantity * mark
        return Portfolio(cash=cash, equity=equity, realized_pnl=0.0,
                         unrealized_pnl=(mark-average_price)*quantity, positions=pos)

    for i, mark in enumerate(px):
        pf = portfolio(mark)
        try:
            session_day = date.fromisoformat(str(labels[i])[:10])
        except (TypeError, ValueError):
            session_day = fallback_day
        # Update each historical bar exactly once. risk_snapshot() also updates
        # state using today's date, which can silently reset historical daily
        # circuit-breaker state when replaying dated bars.
        manager.update_portfolio_state(pf, session_day)
        peak = max(peak, pf.equity)
        alert_rows = manager.stop_loss_breaches(pf)
        for alert in alert_rows:
            stop_alerts.append({"bar": labels[i], **alert})
        action = "HOLD"
        if i >= slow_window:
            fast = sum(px[i-fast_window:i]) / fast_window
            slow = sum(px[i-slow_window:i]) / slow_window
            # Keep the position through an equal-SMA plateau; exit only after
            # the fast average has actually crossed below the slow average.
            # This avoids liquidating on the first bar of a price pullback.
            long_signal = fast >= slow
            side = Side.BUY if long_signal and quantity <= 1e-12 else (
                Side.SELL if not long_signal and quantity > 1e-12 else None
            )
            if side is not None:
                # Position headroom constrains buys only. Sells must remain
                # available to reduce risk even when the position is already
                # above its configured allocation limit.
                notional_cap = (
                    config.max_trade_notional
                    if side == Side.SELL
                    else min(
                        config.max_trade_notional,
                        max(0.0, pf.equity * config.max_position_pct - quantity * mark),
                    )
                )
                if side == Side.BUY:
                    fill_price = mark * (1 + slip)
                    # Leave a small deterministic headroom below the allocation
                    # ceiling. The risk manager values the request at reference
                    # price while the simulator fills at the slipped price.
                    budget = min(notional_cap, cash / (1 + fee_rate))
                    budget *= (1.0 - 1e-8)
                    order_qty = budget / (fill_price * (1 + fee_rate)) if budget > 0 else 0.0
                else:
                    fill_price = mark * (1 - slip)
                    # RiskManager checks quantity * reference_price (mark), not the
                    # slipped execution price. Size against the same reference
                    # price so sell orders stay within max_trade_notional.
                    # Close the full position when its reference notional is
                    # within the cap. Applying the safety haircut to a full exit
                    # leaves tiny residuals that trigger meaningless sell fills
                    # on subsequent bars.
                    if quantity * mark <= notional_cap:
                        order_qty = quantity
                    else:
                        order_qty = (notional_cap / mark) * (1.0 - 1e-8) if mark else 0.0
                if order_qty > 1e-12:
                    request = OrderRequest(
                        asset=Asset(symbol=symbol, asset_class=asset_class, venue="backtest"),
                        side=side, quantity=order_qty, reference_price=mark,
                        signal_engine="sma-backtest", confidence=1.0,
                    )
                    approved, reason = manager.approve(request, pf, session_day)
                    if approved:
                        fee = order_qty * fill_price * fee_rate
                        if side == Side.BUY:
                            cash -= order_qty * fill_price + fee
                            average_price = ((average_price * quantity) + order_qty * fill_price) / (quantity + order_qty)
                            quantity += order_qty
                            action = "BUY"
                        else:
                            cash += order_qty * fill_price - fee
                            quantity -= order_qty
                            if quantity <= 1e-12:
                                quantity, average_price = 0.0, 0.0
                            action = "SELL"
                        trades.append({"date": labels[i], "side": side.value,
                                       "quantity": order_qty, "price": fill_price,
                                       "fee": fee, "risk_approved": True})
                    else:
                        rejected.append({"date": labels[i], "side": side.value, "reason": reason})
        current_equity = cash + quantity * mark
        curve.append({"date": labels[i], "equity": current_equity,
                      "price": mark, "action": action,
                      "stop_loss_alerts": len(alert_rows),
                      "max_drawdown_tripped": manager.max_drawdown_tripped})
    final_equity = cash + quantity * px[-1]
    # Calculate drawdown from the complete mark-to-market equity series,
    # including the final bar, independently of order-generation timing.
    running_peak = initial_cash
    max_dd = 0.0
    for row in curve:
        running_peak = max(running_peak, row["equity"])
        if running_peak > 0:
            max_dd = max(max_dd, (running_peak - row["equity"]) / running_peak)
    max_dd = max(max_dd, (running_peak - final_equity) / running_peak if running_peak > 0 else 0.0)
    return {
        "initial_cash": initial_cash, "final_equity": final_equity,
        "total_return_pct": (final_equity / initial_cash - 1) * 100,
        "max_drawdown_pct": max_dd * 100, "trades": trades,
        "equity_curve": curve, "stop_loss_alerts": stop_alerts,
        "rejected_orders": rejected,
        "max_drawdown_tripped": manager.max_drawdown_tripped,
        "risk_config": config.__dict__.copy(),
    }
