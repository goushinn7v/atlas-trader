import sys
from pathlib import Path

# Streamlit Cloud may launch this file with dashboard/ as the import root.
# Add the repository root so the sibling atlas/ package is always importable.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import pandas as pd
from atlas.paper_broker import PaperBroker
from atlas.demo import run_demo
from atlas.risk import RiskManager, RiskConfig

st.set_page_config(page_title="Atlas Trader", page_icon="📈", layout="wide")
st.title("Atlas Trader")
st.caption("跨市场量化交易台 · 免费云端演示版 · PAPER ONLY")

if "broker" not in st.session_state:
    st.session_state.broker = PaperBroker(starting_cash=100000, slippage_bps=5, fee_rate=0.001)
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "risk_manager" not in st.session_state:
    st.session_state.risk_manager = RiskManager(RiskConfig(
        max_trade_notional=500, max_gross_exposure=5000, max_open_positions=5,
        min_confidence=0.20, max_daily_loss_pct=0.02))

broker = st.session_state.broker

st.warning("当前使用合成演示行情，不是实时市场数据。所有订单均为模拟订单，不会连接券商或交易所。")

c1, c2, c3 = st.columns(3)
c1.metric("账户权益", f"{broker.portfolio().equity:,.2f}")
c2.metric("可用现金", f"{broker.portfolio().cash:,.2f}")
c3.metric("累计已实现盈亏", f"{broker.portfolio().realized_pnl:,.2f}")

left, right = st.columns([1, 1])
with left:
    if st.button("运行一轮六引擎分析", type="primary", use_container_width=True):
        st.session_state.last_result = run_demo(broker, st.session_state.risk_manager)
        st.rerun()
with right:
    if st.button("重置模拟账户", use_container_width=True):
        st.session_state.broker = PaperBroker(starting_cash=100000, slippage_bps=5, fee_rate=0.001)
        st.session_state.last_result = None
        st.session_state.risk_manager = RiskManager(RiskConfig(
            max_trade_notional=500, max_gross_exposure=5000, max_open_positions=5,
            min_confidence=0.20, max_daily_loss_pct=0.02))
        st.rerun()

result = st.session_state.last_result
if result:
    st.subheader("信号引擎")
    rows = []
    for name in ["order_flow", "momentum", "volatility", "whale_flow", "arbitrage"]:
        count = sum(1 for s in result["signals"] if s.engine == name)
        rows.append({"引擎": name, "本轮信号数": count, "状态": "已运行"})
    rows.append({"引擎": "signal_router", "本轮信号数": len(result["approved"]), "状态": "已运行"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("本轮信号")
    sig_rows = [{
        "引擎": s.engine, "资产": s.asset.symbol, "市场": s.asset.asset_class.value,
        "方向": s.side.value, "置信度": round(s.confidence, 3),
        "强度": round(s.strength, 3), "理由": s.rationale
    } for s in result["signals"]]
    st.dataframe(pd.DataFrame(sig_rows), use_container_width=True, hide_index=True)

    st.subheader("风控与订单拦截")
    st.write({"每日亏损熔断": "已触发" if result.get("circuit_breaker_tripped") else "未触发",
              "被拒绝订单数": len(result.get("rejected", []))})
    if result.get("rejected"):
        st.dataframe(pd.DataFrame(result["rejected"]), use_container_width=True, hide_index=True)

    st.subheader("模拟成交")
    fill_rows = [{
        "订单": f.order_id[:8], "资产": f.asset.symbol, "方向": f.side.value,
        "数量": f.quantity, "成交价": f.price, "手续费": f.fee, "模式": f.mode
    } for f in broker.fills]
    st.dataframe(pd.DataFrame(fill_rows), use_container_width=True, hide_index=True)

portfolio = broker.portfolio()
st.subheader("当前持仓")
pos_rows = [{
    "资产": p.asset.symbol, "类别": p.asset.asset_class.value,
    "数量": p.quantity, "均价": p.average_price, "演示标记价格": p.market_price
} for p in portfolio.positions]
if pos_rows:
    st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)
else:
    st.info("暂无持仓。点击“运行一轮六引擎分析”开始模拟。")

st.caption("免费部署版说明：Streamlit Community Cloud 在应用长时间无人访问时会休眠；应用重启后，内存中的模拟账户可能重置。此版本不适合 7×24 小时运行。")
