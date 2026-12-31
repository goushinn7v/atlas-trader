"""Standalone benchmark and regime diagnostic dashboard. Paper research only."""
import sys
from pathlib import Path
from datetime import date, timedelta
import json
import os
import subprocess
import inspect
import importlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from atlas.market_data import fetch_historical_daily
from atlas.robust_research import robust_sma_holdout
from atlas.cost_sensitivity import fixed_parameter_cost_sensitivity
from atlas.benchmark_diagnostics import benchmark_regime_diagnostics
from atlas import trade_audit as trade_audit_module
from atlas import trend_filter_research as trend_filter_module
from atlas import backtest as backtest_module
from atlas import trade_loss_attribution as trade_loss_module
from atlas import short_term_trade_filter as short_term_filter_module
from atlas import trade_path_diagnostics as trade_path_module


def runtime_build_info():
    """Identify the code revision actually running in this Streamlit process."""
    commit = os.environ.get("GIT_COMMIT_HASH") or os.environ.get("COMMIT_SHA") or os.environ.get("SOURCE_VERSION")
    if not commit:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                text=True, timeout=3,
            ).strip()
        except Exception:
            commit = "unavailable"
    source = inspect.getsource(backtest_module.run_sma_backtest)
    fix_marker = "not (force_close_at_end and i == len(px) - 1)"
    return {
        "git_commit_sha": commit,
        "final_bar_entry_guard_present": fix_marker in source,
        "runtime_fingerprint_status": "verified" if commit != "unavailable" else "commit_unavailable",
    }


BUILD_INFO = runtime_build_info()

st.set_page_config(page_title="Atlas Trader · Benchmark Diagnostics", page_icon="📈", layout="wide")
st.title("Atlas Trader · 基准与市场阶段诊断")
st.caption("PAPER ONLY · 公开历史日线 · 不连接券商、不提交订单、不读取或修改模拟账户")
st.info(f"运行版本：{BUILD_INFO['git_commit_sha']} · 期末禁止新开仓修复标记：{'存在' if BUILD_INFO['final_bar_entry_guard_present'] else '缺失'}")
st.warning("本页是独立研究入口，不覆盖旧版页面或历史报告。留出集只评估，不参与参数选择。")

with st.expander("实验设置", expanded=True):
    c1, c2, c3 = st.columns(3)
    symbols_text = c1.text_input("标的（仅 MSFT、SPY）", value="MSFT,SPY")
    initial_cash = c2.number_input("初始资金", min_value=100.0, value=10000.0, step=1000.0)
    cash_yield = c3.number_input("现金年化收益率（%）", min_value=0.0, max_value=20.0, value=3.5, step=0.25)
    c4, c5 = st.columns(2)
    start_date = c4.date_input("开始日期", value=date(2010, 1, 1))
    end_date = c5.date_input("结束日期", value=date.today() - timedelta(days=1))
    c6, c7, c8 = st.columns(3)
    holdout_pct = c6.slider("留出比例（%）", 10, 40, 20, 5)
    fee_pct = c7.number_input("单边手续费（%）", min_value=0.0, max_value=2.0, value=0.10, step=0.01)
    slippage = c8.number_input("单边滑点（基点）", min_value=0.0, max_value=200.0, value=5.0, step=1.0)

st.caption("本轮将同一留出区间内的均线策略、现金和买入持有进行对照；按市场阶段拆分三者日收益；同时展示训练段候选参数的验证块稳定性。")
if st.button("运行基准与阶段诊断", type="primary", use_container_width=True):
    try:
        symbols = list(dict.fromkeys(x.strip().upper() for x in symbols_text.split(",") if x.strip()))
        if not symbols or any(x not in {"MSFT", "SPY"} for x in symbols):
            raise ValueError("仅允许 MSFT、SPY。")
        if start_date >= end_date:
            raise ValueError("开始日期必须早于结束日期。")
        payload = {
            "settings": {
                "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
                "holdout_fraction": holdout_pct / 100.0, "initial_cash": float(initial_cash),
                "cash_annual_yield_pct": float(cash_yield),
                "fee_rate_pct_one_way": float(fee_pct), "slippage_bps_one_way": float(slippage),
            },
            "results": {},
            "paper_only": True,
            "runtime_build": BUILD_INFO,
        }
        for symbol in symbols:
            with st.spinner(f"正在运行 {symbol} 的独立留出诊断…"):
                raw = fetch_historical_daily("美股（Stooq）", symbol, start_date, end_date)
                dates = raw["date"].astype(str).tolist()
                prices = pd.to_numeric(raw["close"], errors="raise").astype(float).tolist()
                robust = robust_sma_holdout(
                    prices, dates, initial_cash=float(initial_cash),
                    holdout_fraction=holdout_pct / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0, slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                diagnostics = benchmark_regime_diagnostics(
                    prices, dates,
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    holdout_fraction=holdout_pct / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0, slippage_bps=float(slippage),
                    periods_per_year=252, candidate_scores=robust["candidate_scores"],
                )
                stress = fixed_parameter_cost_sensitivity(
                    prices, dates, fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash), holdout_fraction=holdout_pct / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0, slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                split = int(len(prices) * (1 - holdout_pct / 100.0))
                # Streamlit may retain imported modules across reruns; refresh this module from the checked-out app source.
                trade_audit_module = importlib.reload(trade_audit_module)
                audit = trade_audit_module.audit_sma_execution(
                    prices[split:], dates[split:],
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    fee_rate=float(fee_pct) / 100.0,
                    slippage_bps=float(slippage),
                    periods_per_year=252, cash_annual_yield_pct=float(cash_yield),
                )
                # Streamlit may retain imported module objects across reruns.
                # Reload the dependency first, then the module that imports it.
                backtest_module = importlib.reload(backtest_module)
                trend_filter_module = importlib.reload(trend_filter_module)
                trend_filter = trend_filter_module.trend_filter_holdout(
                    prices, dates,
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    holdout_fraction=holdout_pct / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0,
                    slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                trade_loss_module = importlib.reload(trade_loss_module)
                loss_attribution = trade_loss_module.trade_loss_attribution(prices[split:], dates[split:], audit["trades"], trend_window=50)
                short_term_filter_module = importlib.reload(short_term_filter_module)
                trade_management = short_term_filter_module.short_term_trade_filter_holdout(
                    prices, dates,
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    holdout_fraction=holdout_pct / 100.0,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0,
                    slippage_bps=float(slippage),
                    periods_per_year=252,
                )
                trade_path_module = importlib.reload(trade_path_module)
                split_prices, split_dates = prices[split:], dates[split:]
                trade_path_diagnostics = trade_path_module.compare_trade_management_paths(
                    split_prices, split_dates,
                    fast_window=robust["selected"]["fast_window"],
                    slow_window=robust["selected"]["slow_window"],
                    initial_cash=float(initial_cash),
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=float(fee_pct) / 100.0,
                    slippage_bps=float(slippage),
                    entry_confirmation_bars=trade_management["selected_controls"]["entry_confirmation_bars"],
                    minimum_holding_bars=trade_management["selected_controls"]["minimum_holding_bars"],
                )
                trade_management["path_diagnostics"] = trade_path_diagnostics
                payload["results"][symbol] = {
                    "source": raw.attrs.get("source", "数据源未标注"),
                    "first_date": dates[0], "last_date": dates[-1], "bars": len(prices),
                    "selected_parameters": robust["selected"],
                    "benchmark_diagnostics": diagnostics,
                    "cost_sensitivity": stress,
                    "trade_execution_audit": audit,
                    "trade_loss_attribution": loss_attribution,
                    "short_term_trade_filter": trade_management,
                    "trend_filter_research": trend_filter,
                }
        st.session_state["benchmark_diagnostics_payload"] = payload
    except Exception as exc:
        st.error(f"研究未能完成：{type(exc).__name__}: {exc}")

payload = st.session_state.get("benchmark_diagnostics_payload")
if payload:
    st.divider()
    st.subheader("同一留出集：策略 / 现金 / 买入持有")
    summary = []
    for symbol, item in payload["results"].items():
        d = item["benchmark_diagnostics"]
        o = d["overall"]
        summary.append({
            "标的": symbol, "数据源": item["source"],
            "参数": f'{d["parameters"]["fast_window"]}/{d["parameters"]["slow_window"]}',
            "留出区间": f'{d["holdout"]["start_date"]} 至 {d["holdout"]["end_date"]}',
            "策略收益%": round(o["strategy_return_pct"], 2),
            "现金收益%": round(o["cash_return_pct"], 2),
            "买入持有%": round(o["buy_hold_return_pct"], 2),
            "超额现金百分点": round(o["strategy_excess_vs_cash_pct"], 2),
            "超额买入持有百分点": round(o["strategy_excess_vs_buy_hold_pct"], 2),
            "最大回撤%": round(o["strategy_max_drawdown_pct"], 2),
            "夏普": round(o["strategy_sharpe_ratio"], 3),
            "交易次数": o["trades"],
            "费用+滑点/初始资金%": round(o["fees_plus_slippage_pct_initial_cash"], 2),
        })
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    for symbol, item in payload["results"].items():
        d = item["benchmark_diagnostics"]
        st.subheader(f"{symbol} · 市场阶段三方对照")
        st.dataframe(pd.DataFrame(d["regime_comparison"]), use_container_width=True, hide_index=True)
        st.caption(d["regime_return_note"])
        with st.expander(f"{symbol} · 参数稳定性"):
            st.write({
                "训练验证块收益": d["parameter_stability"]["selected_validation_block_returns_pct"],
                "正收益验证块数": d["parameter_stability"]["selected_positive_validation_blocks"],
                "验证块收益区间": d["parameter_stability"]["selected_validation_block_range_pct"],
                "候选参数数": d["parameter_stability"]["candidate_count"],
            })
            st.dataframe(pd.DataFrame(d["parameter_stability"]["top_candidates"]), use_container_width=True, hide_index=True)
        with st.expander(f"{symbol} · 固定参数成本压力测试"):
            st.dataframe(pd.DataFrame(item["cost_sensitivity"]["scenarios"]), use_container_width=True, hide_index=True)
    st.download_button(
        "下载完整诊断 JSON", data=json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="atlas_benchmark_regime_diagnostics.json", mime="application/json",
        use_container_width=True,
    )

    st.subheader("趋势过滤研究：原始 SMA 对照（独立留出集）")
    for symbol, item in payload["results"].items():
        research = item["trend_filter_research"]
        st.markdown(f"**{symbol} · 训练段选择的趋势过滤窗口：{research['selected_filter_window'] if research['selected_filter_window'] is not None else '不启用过滤'}**")
        comparison = []
        for name, row in research["holdout_comparison"].items():
            comparison.append({
                "模型": "原始 SMA" if name == "original_sma" else "趋势过滤 SMA",
                "过滤窗口": row["trend_filter_window"] if row["trend_filter_window"] is not None else "无",
                "留出收益%": round(row["strategy_return_pct"], 2),
                "现金基准%": round(row["cash_return_pct"], 2),
                "买入持有%": round(row["buy_hold_return_pct"], 2),
                "超额现金百分点": round(row["excess_vs_cash_pct"], 2),
                "超额买入持有百分点": round(row["excess_vs_buy_hold_pct"], 2),
                "最大回撤%": round(row["max_drawdown_pct"], 2),
                "交易笔数": row["round_trips"],
                "费用+滑点": round(row["cost_drag_pct_initial_cash"], 2),
            })
        st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
        st.caption(f"交易笔数变化：{research['trade_frequency_change']['original_round_trips']} → {research['trade_frequency_change']['filtered_round_trips']}；训练段只用来选择过滤窗口。")
        with st.expander(f"{symbol} · 趋势过滤训练段评分"):
            st.dataframe(pd.DataFrame(research["selection_scores"]), use_container_width=True, hide_index=True)

    st.subheader("交易损耗归因：持仓周期与入场市场阶段")
    st.caption("短线定义为持仓 1–5 根日线；入场阶段仅使用入场日之前的已完成收盘价。逐笔滑点按成交价与收盘价差估算。")
    for symbol, item in payload["results"].items():
        attribution = item["trade_loss_attribution"]
        st.markdown("**" + symbol + " · 按持仓周期汇总**")
        st.dataframe(pd.DataFrame.from_dict(attribution["by_holding_duration"], orient="index").rename_axis("持仓周期").reset_index(), use_container_width=True, hide_index=True)
        st.markdown("**" + symbol + " · 按入场市场阶段汇总**")
        st.dataframe(pd.DataFrame.from_dict(attribution["by_entry_regime"], orient="index").rename_axis("入场阶段").reset_index(), use_container_width=True, hide_index=True)
        with st.expander(symbol + " · 逐笔损耗归因"):
            st.dataframe(pd.DataFrame(attribution["trades"]), use_container_width=True, hide_index=True)

    st.subheader("短周期交易过滤与持仓管理实验（独立留出集）")
    st.caption("固定原始 SMA 参数；入场连续确认与最短持仓参数仅在留出集之前的三个验证块中选择。")
    for symbol, item in payload["results"].items():
        research = item["short_term_trade_filter"]
        st.markdown(f"**{symbol} · 训练验证选择：连续确认 {research['selected_controls']['entry_confirmation_bars']} 根；最短持仓 {research['selected_controls']['minimum_holding_bars']} 根**")
        comparison = []
        for name, row in research["holdout_comparison"].items():
            comparison.append({
                "模型": "原始 SMA 基准" if name == "baseline_sma" else "过滤与持仓管理",
                "留出收益%": round(row["strategy_return_pct"], 2),
                "现金基准%": round(row["cash_return_pct"], 2),
                "买入持有%": round(row["buy_hold_return_pct"], 2),
                "超额现金百分点": round(row["excess_vs_cash_pct"], 2),
                "超额买入持有百分点": round(row["excess_vs_buy_hold_pct"], 2),
                "最大回撤%": round(row["max_drawdown_pct"], 2),
                "交易次数": row["trades"],
                "费用+滑点": round(row["fees_paid"] + row["slippage_paid"], 2),
            })
        st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)
        st.caption(f"交易次数变化：{research['trade_frequency_change']['baseline_round_trips']} → {research['trade_frequency_change']['filtered_round_trips']}")
        paths = research["path_diagnostics"]
        if paths["paths_identical"]:
            st.warning("过滤策略与原始 SMA 的逐笔进出场日期及盈亏完全相同；本轮参数没有改变实际交易路径。")
        else:
            st.markdown("**逐笔交易变化归因**")
            for label, key in (("原策略独有交易", "baseline_only_trades"),
                               ("过滤策略新增交易", "filtered_only_trades"),
                               ("共同交易盈亏变化", "matched_trade_pnl_changes")):
                st.markdown(f"**{label}（{len(paths[key])} 笔）**")
                if paths[key]:
                    st.dataframe(pd.DataFrame(paths[key]), use_container_width=True, hide_index=True)
                else:
                    st.caption("本次留出集没有该类交易变化（0 笔）。")
        st.markdown("**最大回撤区间归因**")
        dd_rows = []
        for model, key in (("原始 SMA", "baseline_max_drawdown"), ("过滤策略", "filtered_max_drawdown")):
            dd = paths[key]
            dd_rows.append({
                "模型": model, "峰值日期": dd["peak_date"], "谷底日期": dd["trough_date"],
                "恢复日期": dd["recovery_date"] or "截至期末未恢复",
                "最大回撤%": round(dd["max_drawdown_pct"], 2),
                "峰值至谷底交易日数": dd["peak_to_trough_bars"],
                "主要市场阶段": dd["dominant_regime_peak_to_trough"],
                "区间阶段分布": dd["regime_bars_peak_to_trough"],
            })
        st.dataframe(pd.DataFrame(dd_rows), use_container_width=True, hide_index=True)
        with st.expander(f"{symbol} · 训练验证参数评分"):
            st.dataframe(pd.DataFrame(research["selection_scores"]), use_container_width=True, hide_index=True)

    st.subheader("逐笔交易与信号时点审计（留出集）")
    for symbol, item in payload["results"].items():
        audit = item["trade_execution_audit"]
        status = "通过" if audit["signal_timing_audit"]["passed"] else "未通过"
        st.markdown(f"**{symbol} · 信号时点检查：{status}**")
        st.json(audit["summary"])
        if audit["signal_timing_audit"]["timing_mismatches"]:
            st.error("发现信号时点异常，请检查审计明细。")
            st.dataframe(pd.DataFrame(audit["signal_timing_audit"]["timing_mismatches"]), use_container_width=True, hide_index=True)
        else:
            st.success("没有发现成交动作与前序收盘价信号不一致的情况。")
        st.dataframe(pd.DataFrame(audit["trades"]), use_container_width=True, hide_index=True)
    path_diagnostics_payload = {
        "paper_only": True,
        "runtime_build": BUILD_INFO,
        "note": "基准与过滤策略在相同独立留出集、相同原始 SMA 参数和成本假设下逐笔比较；不构成实盘建议。",
        "results": {
            symbol: {
                "selected_controls": item["short_term_trade_filter"]["selected_controls"],
                **item["short_term_trade_filter"]["path_diagnostics"],
            }
            for symbol, item in payload["results"].items()
        },
    }
    st.download_button(
        "下载交易路径与最大回撤归因 JSON",
        data=json.dumps(path_diagnostics_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="atlas_trade_path_drawdown_attribution.json",
        mime="application/json",
        use_container_width=True,
    )
    path_rows = []
    for symbol, result in path_diagnostics_payload["results"].items():
        for category, key in (("原策略独有交易", "baseline_only_trades"),
                              ("过滤策略新增交易", "filtered_only_trades"),
                              ("共同交易盈亏变化", "matched_trade_pnl_changes")):
            for trade in result[key]:
                path_rows.append({"symbol": symbol, "category": category, **trade})
    path_columns = ["symbol", "category", "entry_date", "exit_date", "holding_bars",
                    "net_trade_pnl", "forced_liquidation", "baseline_net_pnl",
                    "filtered_net_pnl", "pnl_difference"]
    path_csv = pd.DataFrame(path_rows, columns=path_columns).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "下载逐笔交易变化 CSV（含类别标记）",
        data=path_csv,
        file_name="atlas_trade_path_changes.csv",
        mime="text/csv",
        use_container_width=True,
    )
    audit_payload = {
        "paper_only": True,
        "runtime_build": BUILD_INFO,
        "note": "仅审计独立留出集；信号只使用成交日之前的收盘价，按当日收盘价加减滑点成交。",
        "results": {symbol: item["trade_execution_audit"] for symbol, item in payload["results"].items()},
    }
    st.download_button(
        "下载逐笔交易审计 JSON",
        data=json.dumps(audit_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="atlas_trade_execution_audit.json",
        mime="application/json",
        use_container_width=True,
    )
