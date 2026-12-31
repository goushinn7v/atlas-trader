"""Read-only paper-account dashboard. No live account or order connectivity."""
import json
import sys
from pathlib import Path
from datetime import date, timedelta

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from atlas.paper_broker import PaperBroker
from atlas.market_feed import MarketDataHub, daily_bar_quality
from atlas.models import AssetClass
from atlas import paper_state


def load_snapshot_read_only():
    """Load an existing snapshot without invoking migration or save paths."""
    payload = paper_state._remote_load()
    if payload is None and paper_state.STATE_PATH.exists():
        payload = json.loads(paper_state.STATE_PATH.read_text(encoding="utf-8"))
    if payload is None:
        return PaperBroker(), False, "未找到已保存快照；以下为未持久化的空白模拟账户。"
    broker, completed = paper_state._restore(
        payload, lambda **kwargs: PaperBroker(**kwargs)
    )
    return broker, completed, "已只读加载现有模拟账户快照。"


st.set_page_config(page_title="Atlas Trader · Paper Dashboard", page_icon="📊", layout="wide")
st.title("Atlas Trader · 模拟账户仪表盘")
st.caption("STEP 5 · PAPER ONLY · 只读视图 · 不连接券商或交易所账户，不提交订单")
st.warning("本页只读取已有模拟账户快照。若无历史净值快照，不会伪造权益曲线；市场基准仅作价格指数参考。")

try:
    broker, demo_done, snapshot_note = load_snapshot_read_only()
except Exception as exc:
    st.error("模拟账户快照读取失败；本页已停止，不会重置或覆盖账户数据。")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()

portfolio = broker.portfolio()
st.info(snapshot_note)
storage = paper_state.storage_status()
if storage["durable"]:
    st.success(f"账户存储：检测到 {storage['backend']} 配置；此页面只读，未执行写入自检。")
else:
    st.warning("账户存储：尚未配置持久化数据库。" + storage["message"])
c1, c2, c3, c4 = st.columns(4)
c1.metric("模拟账户权益", f"{portfolio.equity:,.2f}")
c2.metric("可用现金", f"{portfolio.cash:,.2f}")
c3.metric("已实现盈亏", f"{portfolio.realized_pnl:,.2f}")
c4.metric("未实现盈亏", f"{portfolio.unrealized_pnl:,.2f}")

st.subheader("账户权益与持仓")
st.caption("当前权益是模拟账户快照中的估值；历史权益曲线需要逐日净值快照，目前不以成交记录冒充完整净值。")
positions = [{
    "资产": p.asset.symbol, "类别": p.asset.asset_class.value,
    "数量": p.quantity, "持仓均价": p.average_price,
    "模拟标记价": p.market_price,
    "市值": p.quantity * p.market_price,
    "未实现盈亏": (p.market_price - p.average_price) * p.quantity,
} for p in portfolio.positions]
if positions:
    st.dataframe(pd.DataFrame(positions), use_container_width=True, hide_index=True)
else:
    st.info("当前没有模拟持仓。")

st.subheader("成交与盈亏记录")
fills = list(broker.fills)
if fills:
    rows = [{
        "时间": f.timestamp.isoformat(), "资产": f.asset.symbol,
        "市场": f.asset.asset_class.value, "方向": f.side.value,
        "数量": f.quantity, "成交价": f.price, "手续费": f.fee,
        "模式": f.mode,
    } for f in fills]
    st.dataframe(pd.DataFrame(rows).sort_values("时间", ascending=False),
                 use_container_width=True, hide_index=True)
    st.metric("累计模拟成交笔数", len(fills))
else:
    st.info("暂无模拟成交记录。")

st.subheader("模块状态与市场覆盖")
module_names = [
    "订单流", "动量", "波动率", "巨鲸追踪", "套利", "信号路由",
    "统一行情标准化", "纸面执行协调器",
]
module_rows = [{"模块": name, "代码状态": "已纳入项目",
                "本页运行状态": "未实例化（本页为只读仪表盘）"} for name in module_names]
st.dataframe(pd.DataFrame(module_rows), use_container_width=True, hide_index=True)
hub = MarketDataHub()
coverage = [{
    "资产类别": asset_class.value,
    "可用数据适配器": ", ".join(p.name for p in hub.providers if p.asset_class == asset_class) or "无",
    "数据类型": "历史日线（非实时）",
} for asset_class in (AssetClass.STOCK, AssetClass.CRYPTO)]
st.dataframe(pd.DataFrame(coverage), use_container_width=True, hide_index=True)

st.subheader("基准比较（价格指数）")
st.caption("将所选公开市场标的归一化为起点 100；这不是模拟账户收益，也不代表策略超额收益。")
symbol = st.selectbox("基准标的", ["SPY", "BTCUSDT"], index=0)
asset_class = AssetClass.STOCK if symbol == "SPY" else AssetClass.CRYPTO
end = date.today() - timedelta(days=1)
start = end - timedelta(days=365)
if st.button("读取近一年公开历史基准", use_container_width=True):
    try:
        bars = hub.fetch_daily(asset_class, symbol, start, end)
        quality = daily_bar_quality(bars, asset_class)
        frame = pd.DataFrame([{"日期": b.timestamp, "收盘价": b.close}
                              for b in bars]).set_index("日期")
        if asset_class == AssetClass.CRYPTO and not frame.empty:
            # Reindex to calendar days so missing Binance candles remain visible gaps.
            calendar = pd.date_range(frame.index.min(), frame.index.max(), freq="D", tz="UTC")
            frame = frame.reindex(calendar)
        frame["指数（起点=100）"] = frame["收盘价"] / frame["收盘价"].dropna().iloc[0] * 100
        st.line_chart(frame["指数（起点=100）"])
        st.caption(f"数据源：{bars[-1].source} · {len(bars)} 根日线 · 区间：{start} 至 {end}")
        if quality["duplicate_dates"] or quality["out_of_order"]:
            st.error("行情质量检查未通过：存在重复日期或日期乱序；请勿将此曲线用于策略判断。")
        elif quality["missing_calendar_dates"]:
            st.warning(f"行情存在 {len(quality['missing_calendar_dates'])} 个缺失自然日。图表保留空档，不插值、不伪造价格。")
            st.dataframe(pd.DataFrame({"缺失日期": quality["missing_calendar_dates"]}),
                         use_container_width=True, hide_index=True)
        else:
            st.success("行情日期连续性检查通过（股票按交易日判断；加密货币按自然日判断）。")
        if hub.last_provider_errors:
            st.caption("此前置数据源失败记录：" + "；".join(
                f"{item['provider']}: {item['error']}" for item in hub.last_provider_errors
            ))
    except Exception as exc:
        st.error(f"公开历史基准读取失败：{type(exc).__name__}: {exc}")

st.subheader("运行与安全状态")
st.write({
    "账户快照读取": "只读",
    "模拟演示是否已运行": bool(demo_done),
    "成交记录": len(fills),
    "持仓数量": len(portfolio.positions),
    "真实账户连接": "未连接",
    "真实订单提交": "禁用",
    "实时行情": "本页未启用",
})
