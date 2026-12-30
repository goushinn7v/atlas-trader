"""Standalone multi-asset holdout and transaction-cost stress research app.

Paper research only. No brokerage connection or order execution.
"""
import sys
from pathlib import Path
from datetime import date, timedelta
import json

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from atlas.market_data import fetch_historical_daily
from atlas.robust_research import robust_sma_holdout
from atlas.cost_sensitivity import fixed_parameter_cost_sensitivity

st.set_page_config(page_title="Atlas Trader · Cross-Asset Research", page_icon="📊", layout="wide")
st.title("Atlas Trader · 跨标的稳健研究")
st.caption("PAPER ONLY · 只读取公开历史行情 · 不连接券商、不提交订单、不读取或修改模拟账户")

st.info("本实验冻结此前 AAPL 留出结果作为参考，不重新运行 AAPL、不用 AAPL 留出集选参。新实验只对 MSFT、SPY 独立选择训练段参数，并在各自末段留出集测试。")
aapl_reference = {
    "symbol": "AAPL", "fast_window": 5, "slow_window": 20,
    "train_end_date": "2026-05-22", "holdout_start_date": "2026-05-26",
    "holdout_end_date": "2026-12-29", "holdout_bars": 151,
    "strategy_return_pct": 7.090361665595846,
    "cash_return_pct": 2.068813268137859,
    "buy_hold_return_pct": 11.040557948976248,
    "max_drawdown_pct": 10.779809042582738,
    "sharpe_ratio": 0.688814545154179,
    "trades": 5,
    "source": "用户上传的 AAPL 冻结报告（2026-12-31）",
}
with st.expander("AAPL 冻结基准（只读，不重新计算）", expanded=True):
    st.write(aapl_reference)
    st.caption("这组数据只作为历史参照；后续研究不会用它来调整参数或重写原报告。")

with st.expander("实验设置", expanded=True):
    c1, c2, c3 = st.columns(3)
    symbols_text = c1.text_input("本轮测试标的（逗号分隔）", value="MSFT,SPY")
    initial_cash = c2.number_input("初始资金", min_value=100.0, value=10000.0, step=1000.0)
    cash_yield = c3.number_input("现金年化收益率假设（%）", min_value=0.0, max_value=20.0, value=3.5, step=0.25)
    c4, c5 = st.columns(2)
    start_date = c4.date_input("历史开始日期（扩大周期）", value=date(2010, 1, 1))
    end_date = c5.date_input("历史结束日期", value=date.today() - timedelta(days=1))
    c6, c7, c8 = st.columns(3)
    holdout_pct = c6.slider("最终留出比例（%）", min_value=10, max_value=40, value=20, step=5)
    fee_pct = c7.number_input("单边基础手续费（%）", min_value=0.0, max_value=2.0, value=0.10, step=0.01)
    slippage = c8.number_input("单边基础滑点（基点）", min_value=0.0, max_value=200.0, value=5.0, step=1.0)

st.caption("成本压力测试固定基础成本下选出的快慢均线参数，再分别测试零成本、基础成本、双倍成本；不会在每种成本情景下重新选参。")
st.caption("每个标的单独进行时间顺序训练/留出切分；默认从 2010 年开始，覆盖多个市场周期。可用数据范围受行情供应商限制。")

if st.button("运行 MSFT / SPY 跨标的独立验证", type="primary", use_container_width=True):
    try:
        symbols = list(dict.fromkeys(x.strip().upper() for x in symbols_text.split(",") if x.strip()))
        if not symbols or any(x not in {"MSFT", "SPY"} for x in symbols):
            raise ValueError("本轮仅允许 MSFT、SPY；请填写 MSFT,SPY。")
        if start_date >= end_date:
            raise ValueError("开始日期必须早于结束日期。")
        all_results = {}
        fee_rate = float(fee_pct) / 100.0
        for symbol in symbols:
            with st.spinner(f"正在获取 {symbol} 历史日线并运行独立验证…"):
                raw = fetch_historical_daily("美股（Stooq）", symbol, start_date, end_date)
                dates = raw["date"].astype(str).tolist()
                prices = pd.to_numeric(raw["close"], errors="raise").astype(float).tolist()
                robust = robust_sma_holdout(
                    prices, dates, initial_cash=float(initial_cash),
                    holdout_fraction=float(holdout_pct) / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=fee_rate, slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                stress = fixed_parameter_cost_sensitivity(
                    prices, dates,
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    holdout_fraction=float(holdout_pct) / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=fee_rate, slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                all_results[symbol] = {
                    "source": raw.attrs.get("source", "数据源未标注"),
                    "first_date": dates[0], "last_date": dates[-1],
                    "bars": len(prices), "robust_holdout": robust,
                    "fixed_parameter_cost_sensitivity": stress,
                }
        st.session_state["cross_asset_payload"] = {
            "aapl_frozen_reference": aapl_reference,
            "settings": {
                "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
                "holdout_fraction": float(holdout_pct) / 100.0,
                "initial_cash": float(initial_cash),
                "cash_annual_yield_pct": float(cash_yield),
                "fee_rate_pct_one_way": float(fee_pct),
                "slippage_bps_one_way": float(slippage),
            },
            "results": all_results,
            "paper_only": True,
        }
    except Exception as exc:
        st.error(f"研究未能完成：{type(exc).__name__}: {exc}")

payload = st.session_state.get("cross_asset_payload")
if payload:
    st.divider()
    st.subheader("跨标的留出结果")
    summary = []
    for symbol, item in payload["results"].items():
        r = item["robust_holdout"]
        summary.append({
            "标的": symbol, "数据源": item["source"],
            "实际区间": f'{item["first_date"]} 至 {item["last_date"]}',
            "日线数": item["bars"],
            "快/慢均线": f'{r["selected"]["fast_window"]}/{r["selected"]["slow_window"]}',
            "训练截止": r["train_end_date"],
            "留出区间": f'{r["holdout_start_date"]} 至 {r["holdout_end_date"]}',
            "策略收益%": round(r["holdout_strategy_return_pct"], 2),
            "现金收益%": round(r["cash_return_pct"], 2),
            "超额现金百分点": round(r["strategy_excess_vs_cash_pct"], 2),
            "买入持有%": round(r["buy_hold_return_pct"], 2),
            "超额买入持有百分点": round(r["strategy_excess_vs_buy_hold_pct"], 2),
            "最大回撤%": round(r["holdout_max_drawdown_pct"], 2),
            "夏普": round(r["holdout_sharpe_ratio"], 3),
        })
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    for symbol, item in payload["results"].items():
        st.subheader(f"{symbol} · 固定参数成本压力测试")
        st.caption(f'行情：{item["first_date"]} 至 {item["last_date"]}；{item["bars"]} 根日线；来源：{item["source"]}')
        stress = item["fixed_parameter_cost_sensitivity"]
        st.caption(f'固定参数 SMA {stress["fast_window"]}/{stress["slow_window"]}；训练截止 {stress["train_end_date"]}；留出 {stress["holdout_start_date"]} 至 {stress["holdout_end_date"]}。')
        st.dataframe(pd.DataFrame(stress["scenarios"]), use_container_width=True, hide_index=True)
        with st.expander(f"{symbol} 训练段参数评分和市场阶段"):
            r = item["robust_holdout"]
            st.dataframe(pd.DataFrame(r["candidate_scores"]).drop(columns=["validation_block_returns_pct"]), use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(r["regime_performance"]), use_container_width=True, hide_index=True)
    export = json.dumps(payload, ensure_ascii=False, indent=2)
    st.download_button(
        "下载跨标的完整 JSON 报告",
        data=export.encode("utf-8"),
        file_name="atlas_cross_asset_cost_stress.json",
        mime="application/json",
        use_container_width=True,
    )
