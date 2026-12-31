"""Trade-loss and churn attribution for paper SMA research."""
from __future__ import annotations
import math
from collections import defaultdict
from typing import Iterable


def trade_loss_attribution(prices: Iterable[float], dates: Iterable[str], trades: Iterable[dict], trend_window: int = 50) -> dict:
    """Group completed trades by holding duration and entry-time market regime."""
    px = [float(x) for x in prices]
    labels = [str(x).strip() for x in dates]
    rows = [dict(x) for x in trades]
    if len(px) != len(labels) or len(px) < trend_window + 2:
        raise ValueError("价格与日期必须对齐，且历史长度必须足够计算趋势状态。")
    if trend_window < 2:
        raise ValueError("trend_window 必须至少为 2。")
    if any(not math.isfinite(x) or x <= 0 for x in px):
        raise ValueError("价格必须为有限正数。")
    if any(not x for x in labels) or any(b <= a for a, b in zip(labels, labels[1:])):
        raise ValueError("日期必须非空且严格递增。")
    index = {day: i for i, day in enumerate(labels)}
    buckets = {"短线（1-5根）": lambda n: 1 <= n <= 5, "偏短（6-20根）": lambda n: 6 <= n <= 20, "中期（21-60根）": lambda n: 21 <= n <= 60, "长线（超过60根）": lambda n: n > 60}
    grouped, regime_groups, enriched = defaultdict(list), defaultdict(list), []
    for trade in rows:
        entry_day, exit_day = trade.get("entry_date"), trade.get("exit_date")
        if entry_day not in index or exit_day not in index:
            raise ValueError("交易日期必须存在于输入价格日期中。")
        entry_i, exit_i = index[entry_day], index[exit_day]
        holding = int(trade.get("holding_bars", exit_i - entry_i))
        if holding != exit_i - entry_i or holding < 1:
            raise ValueError("交易持仓根数与日期索引不一致。")
        qty = float(trade.get("quantity") or 0.0)
        entry_slip = abs(float(trade["entry_fill"]) - float(trade["entry_close"])) * qty
        exit_slip = abs(float(trade["exit_close"]) - float(trade["exit_fill"])) * qty
        fee = float(trade.get("entry_fee") or 0.0) + float(trade.get("exit_fee") or 0.0)
        if entry_i < trend_window + 5:
            regime = "历史不足"
        else:
            sma_now = sum(px[entry_i-trend_window:entry_i]) / trend_window
            sma_prev = sum(px[entry_i-trend_window-5:entry_i-5]) / trend_window
            prior_close = px[entry_i - 1]
            regime = "上行趋势" if prior_close > sma_now and sma_now > sma_prev else ("下行趋势" if prior_close < sma_now and sma_now < sma_prev else "震荡/混合")
        bucket = next(name for name, predicate in buckets.items() if predicate(holding))
        item = {**trade, "holding_bucket": bucket, "entry_regime": regime, "estimated_fees": fee, "estimated_slippage": entry_slip + exit_slip, "estimated_total_cost": fee + entry_slip + exit_slip}
        enriched.append(item)
        grouped[bucket].append(item)
        regime_groups[regime].append(item)

    def summarize(items):
        pnls = [float(x.get("net_trade_pnl") or 0.0) for x in items]
        return {"trades": len(items), "winning_trades": sum(x > 0 for x in pnls), "losing_trades": sum(x < 0 for x in pnls), "win_rate_pct": sum(x > 0 for x in pnls) / len(pnls) * 100 if pnls else 0.0, "net_trade_pnl_sum": sum(pnls), "gross_loss_abs": sum(-x for x in pnls if x < 0), "fees_estimated": sum(x["estimated_fees"] for x in items), "slippage_estimated": sum(x["estimated_slippage"] for x in items), "total_cost_estimated": sum(x["estimated_total_cost"] for x in items)}
    return {"paper_only": True, "classification_note": "入场阶段使用入场日之前已完成收盘价计算；逐笔滑点按成交价与收盘价差估算，并加总手续费。", "trend_window": trend_window, "short_trade_threshold_bars": 5, "overall": summarize(enriched), "by_holding_duration": {name: summarize(grouped.get(name, [])) for name in buckets}, "by_entry_regime": {name: summarize(regime_groups.get(name, [])) for name in ("上行趋势", "下行趋势", "震荡/混合", "历史不足")}, "trades": enriched}
