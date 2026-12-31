""""Trade-path and maximum-drawdown regime attribution (paper only)."""
from __future__ import annotations
from atlas.backtest import run_sma_backtest


def _trades(result, dates):
    index = {d: i for i, d in enumerate(dates)}
    out, entry = [], None
    for event in result.trades_log:
        if event["side"] == "BUY":
            entry = event
        elif event["side"] == "SELL" and entry is not None:
            out.append({
                "entry_date": entry["date"], "exit_date": event["date"],
                "holding_bars": index[event["date"]] - index[entry["date"]],
                "net_trade_pnl": float(event.get("trade_pnl") or 0.0),
                "forced_liquidation": bool(event.get("forced_liquidation", False)),
            })
            entry = None
    return out


def _regime(prices, i, window=50):
    if i < window + 5:
        return "历史不足"
    now = sum(prices[i-window:i]) / window
    prev = sum(prices[i-window-5:i-5]) / window
    close = prices[i-1]
    if close > now and now > prev:
        return "上行趋势"
    if close < now and now < prev:
        return "下行趋势"
    return "震荡/混合"


def _drawdown(result, prices, dates):
    curve = result.equity_curve
    peak_value, peak_i = float(result.initial_cash), 0
    worst = (0.0, 0, 0)
    for i, point in enumerate(curve):
        equity = float(point["equity"])
        if equity > peak_value:
            peak_value, peak_i = equity, i
        dd = (peak_value - equity) / peak_value if peak_value else 0.0
        if dd > worst[0]:
            worst = (dd, peak_i, i)
    dd, peak_i, trough_i = worst
    recovery_i = next((i for i in range(trough_i + 1, len(curve))
                       if curve[i]["equity"] >= curve[peak_i]["equity"]), None)
    counts = {"上行趋势": 0, "下行趋势": 0, "震荡/混合": 0, "历史不足": 0}
    for i in range(peak_i, trough_i + 1):
        counts[_regime(prices, i)] += 1
    return {
        "max_drawdown_pct": dd * 100, "peak_date": dates[peak_i],
        "trough_date": dates[trough_i],
        "recovery_date": dates[recovery_i] if recovery_i is not None else None,
        "peak_to_trough_bars": trough_i - peak_i,
        "regime_bars_peak_to_trough": counts,
        "dominant_regime_peak_to_trough": max(counts, key=counts.get),
    }


def compare_trade_management_paths(prices, dates, fast_window, slow_window,
                                   initial_cash=10000.0, cash_annual_yield_pct=3.5,
                                   fee_rate=0.001, slippage_bps=5.0,
                                   entry_confirmation_bars=1, minimum_holding_bars=0):
    """Compare baseline and filtered trade paths on one identical holdout."""
    common = dict(initial_cash=initial_cash, fast_window=fast_window,
                  slow_window=slow_window, fee_rate=fee_rate,
                  slippage_bps=slippage_bps, force_close_at_end=True,
                  cash_annual_yield_pct=cash_annual_yield_pct)
    baseline = run_sma_backtest(prices, dates, **common)
    filtered = run_sma_backtest(prices, dates, **common,
                                entry_confirmation_bars=entry_confirmation_bars,
                                minimum_holding_bars=minimum_holding_bars)
    base, filt = _trades(baseline, dates), _trades(filtered, dates)
    bm = {(x["entry_date"], x["exit_date"]): x for x in base}
    fm = {(x["entry_date"], x["exit_date"]): x for x in filt}
    bk, fk = set(bm), set(fm)
    matched_changes = [{
        "entry_date": k[0], "exit_date": k[1],
        "baseline_net_pnl": bm[k]["net_trade_pnl"],
        "filtered_net_pnl": fm[k]["net_trade_pnl"],
        "pnl_difference": fm[k]["net_trade_pnl"] - bm[k]["net_trade_pnl"],
    } for k in sorted(bk & fk)
      if abs(fm[k]["net_trade_pnl"] - bm[k]["net_trade_pnl"]) > 1e-8]
    return {
        "paths_identical": bk == fk and not matched_changes,
        "baseline_only_trades": [bm[k] for k in sorted(bk - fk)],
        "filtered_only_trades": [fm[k] for k in sorted(fk - bk)],
        "matched_trade_pnl_changes": matched_changes,
        "baseline_trade_count": len(base), "filtered_trade_count": len(filt),
        "baseline_max_drawdown": _drawdown(baseline, prices, dates),
        "filtered_max_drawdown": _drawdown(filtered, prices, dates),
        "drawdown_change_percentage_points": filtered.max_drawdown_pct - baseline.max_drawdown_pct,
        "paper_only": True,
    }
