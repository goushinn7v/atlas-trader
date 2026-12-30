"""Standalone robust-research Streamlit entrypoint.

Paper research only. Does not load or modify the demo brokerage account.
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
from atlas.backtest import run_sma_backtest
from atlas.robust_research import robust_sma_holdout

st.set_page_config(page_title="Atlas Trader · Robust Research", page_icon="📊", layout="wide")
st.title("Atlas Trader · 稳健研究实验室")
st.caption("独立测试入口 · PAPER ONLY · 不连接券商、不提交订单、不读取或修改模拟账户存档")

st.info("本页面只读取公开历史日线行情。Stooq 不可用时，程序会自动尝试 Yahoo Finance，并在结果中明确标注实际来源。")
with st.expander("研究设置", expanded=True):
    c1, c2, c3 = st.columns(3)
    symbol = c1.text_input("美股代码", value="AAPL").strip().upper()
    initial_cash = c2.number_input("初始资金", min_value=100.0, value=10000.0, step=1000.0)
    cash_yield = c3.number_input("现金年化收益率假设（%）", min_value=0.0, max_value=20.0, value=3.5, step=0.25)
    c4, c5 = st.columns(2)
    start_date = c4.date_input("历史开始日期", value=date(2023, 12, 30))
    end_date = c5.date_input("历史结束日期", value=date.today() - timedelta(days=1))
    c6, c7, c8 = st.columns(3)
    holdout_pct = c6.slider("最终留出比例（%）", min_value=10, max_value=40, value=20, step=5)
    fee_pct = c7.number_input("单边手续费（%）", min_value=0.0, max_value=2.0, value=0.10, step=0.01)
    slippage = c8.number_input("单边滑点（基点）", min_value=0.0, max_value=200.0, value=5.0, step=1.0)

st.caption("参数选择：在最终留出集之前的训练区间内，按时间顺序分成三个验证块；枚举快慢均线组合，以验证收益中位数减去回撤与波动惩罚评分。选定后只在最后留出集评估一次。")
st.caption("候选快速均线：3、5、8、10、15；候选慢速均线：15、20、30、40、50。现金年化收益率 3.5% 是可编辑假设，不代表实时无风险利率。")
if st.button("获取 AAPL 历史行情并运行稳健留出验证", type="primary", use_container_width=True):
    try:
        if not symbol or start_date >= end_date:
            raise ValueError("请填写有效股票代码，并确保开始日期早于结束日期。")
        with st.spinner("正在获取公开历史行情并计算验证结果…"):
            raw = fetch_historical_daily("美股（Stooq）", symbol, start_date, end_date)
            dates = raw["date"].astype(str).tolist()
            prices = pd.to_numeric(raw["close"], errors="raise").astype(float).tolist()
            actual_source = raw.attrs.get("source", "数据源未标注")
            fee_rate = float(fee_pct) / 100.0
            baseline = run_sma_backtest(
                prices, dates, initial_cash=float(initial_cash),
                fast_window=5, slow_window=20, fee_rate=fee_rate,
                slippage_bps=float(slippage), periods_per_year=252,
            )
            robust = robust_sma_holdout(
                prices, dates, initial_cash=float(initial_cash),
                holdout_fraction=float(holdout_pct) / 100.0,
                cash_annual_yield_pct=float(cash_yield),
                fee_rate=fee_rate, slippage_bps=float(slippage),
                periods_per_year=252,
            )
        st.session_state["robust_payload"] = {
            "source": actual_source, "symbol": symbol, "first_date": dates[0],
            "last_date": dates[-1], "bars": len(prices), "baseline": baseline,
            "robust": robust, "initial_cash": float(initial_cash),
        }
    except Exception as exc:
        st.error(f"验证未能完成：{type(exc).__name__}: {exc}")

payload = st.session_state.get("robust_payload")
if payload:
    base = payload["baseline"]
    r = payload["robust"]
    st.divider()
    st.subheader("行情数据审计")
    st.write({
        "实际数据源": payload["source"],
        "标的": payload["symbol"],
        "实际首日": payload["first_date"],
        "实际末日": payload["last_date"],
        "日线数量": payload["bars"],
    })
    st.subheader("同一完整样本上的基准策略")
    st.caption("固定 SMA 5/20，使用与本次稳健研究完全相同的行情日期、手续费和滑点；用于与此前普通回测结果对照。")
    a, b, c, d = st.columns(4)
    a.metric("固定 5/20 总收益", f"{base.total_return_pct:.2f}%")
    b.metric("最大回撤", f"{base.max_drawdown_pct:.2f}%")
    c.metric("买入并持有", f"{base.buy_hold_return_pct:.2f}%")
    d.metric("策略超额", f"{base.excess_return_pct:+.2f} 个百分点")
    st.caption(f"此前网页截图记录的普通回测为 +20.84%，买入并持有 +84.70%；本次会按当前实际返回的行情重新计算同口径基准，不将不同样本区间混为一谈。")
    st.divider()
    st.subheader("最终留出集 · 未参与参数选择")
    st.write({
        "训练数据截止": r["train_end_date"],
        "留出集开始": r["holdout_start_date"],
        "留出集结束": r["holdout_end_date"],
        "留出集日线数": r["holdout_bars"],
        "所选快速均线": r["selected"]["fast_window"],
        "所选慢速均线": r["selected"]["slow_window"],
        "稳健评分": round(r["selected"]["robust_score"], 4),
    })
    a, b, c = st.columns(3)
    a.metric("留出集策略收益", f"{r['holdout_strategy_return_pct']:.2f}%")
    b.metric("留出集最大回撤", f"{r['holdout_max_drawdown_pct']:.2f}%")
    c.metric("留出集夏普", f"{r['holdout_sharpe_ratio']:.2f}")
    a, b, c = st.columns(3)
    a.metric("现金基准收益", f"{r['cash_return_pct']:.2f}%")
    b.metric("策略超额现金", f"{r['strategy_excess_vs_cash_pct']:+.2f} 个百分点")
    c.metric("买入持有收益", f"{r['buy_hold_return_pct']:.2f}%")
    st.metric("策略超额买入持有", f"{r['strategy_excess_vs_buy_hold_pct']:+.2f} 个百分点")
    st.caption(f"留出集交易 {r['holdout_trades']} 轮；手续费 {r['holdout_fees_paid']:.2f}；滑点成本估算 {r['holdout_slippage_paid']:.2f}。")
    st.subheader("市场阶段表现（仅使用当时及此前数据分类）")
    st.dataframe(pd.DataFrame(r["regime_performance"]), use_container_width=True, hide_index=True)
    st.subheader("训练区间参数评分排名")
    st.dataframe(pd.DataFrame(r["candidate_scores"]).drop(columns=["validation_block_returns_pct"]), use_container_width=True, hide_index=True)
    st.caption(r["methodology"])
    export = {
        "source": payload["source"], "symbol": payload["symbol"],
        "first_date": payload["first_date"], "last_date": payload["last_date"],
        "bars": payload["bars"],
        "baseline_sma_5_20": {
            "return_pct": base.total_return_pct, "max_drawdown_pct": base.max_drawdown_pct,
            "buy_hold_return_pct": base.buy_hold_return_pct,
            "excess_return_pct": base.excess_return_pct,
        },
        "robust_holdout": r,
    }
    st.download_button(
        "下载完整 JSON 研究报告",
        data=json.dumps(export, ensure_ascii=False, indent=2, default=lambda x: x.__dict__).encode("utf-8"),
        file_name="atlas_robust_holdout_report.json",
        mime="application/json",
        use_container_width=True,
    )
