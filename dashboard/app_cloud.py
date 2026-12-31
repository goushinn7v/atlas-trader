import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st
import pandas as pd
import altair as alt
import importlib
from atlas.paper_broker import PaperBroker
from atlas.orders import PaperOrderManager
from atlas.demo import run_demo
import atlas.risk as risk_module
# Streamlit Cloud can retain imported Python modules across reruns/deploys.
# Reload the risk implementation first, then reload its backtest consumer so
# newly created managers always expose the current risk-state API.
risk_module = importlib.reload(risk_module)
RiskManager, RiskConfig = risk_module.RiskManager, risk_module.RiskConfig
import atlas.risk_backtest as risk_backtest_module
risk_backtest_module = importlib.reload(risk_backtest_module)
run_risk_managed_sma_backtest = risk_backtest_module.run_risk_managed_sma_backtest
from atlas.models import AssetClass
from atlas.core import EngineConfig, PaperTradingEngine
from atlas.execution import PaperExecutionCoordinator
from atlas.engines.order_flow import OrderFlowEngine
from atlas.engines.momentum import MomentumEngine
from atlas.engines.volatility import VolatilityEngine
from atlas.engines.whale import WhaleFlowEngine
from atlas.engines.arbitrage import ArbitrageEngine
# Streamlit Cloud can retain old module objects across hot deployments.
# Reload the router before importing its class or the public-feed consumers.
import atlas.engines.router as router_module
router_module = importlib.reload(router_module)
SignalRouter = router_module.SignalRouter
import atlas.public_market as public_market_module
import atlas.public_websocket as public_websocket_module
public_websocket_module = importlib.reload(public_websocket_module)
run_binance_websocket_paper_cycles = public_websocket_module.run_binance_websocket_paper_cycles
import atlas.public_coinbase as public_coinbase_module
public_coinbase_module = importlib.reload(public_coinbase_module)
run_coinbase_websocket_paper_cycles = public_coinbase_module.run_coinbase_websocket_paper_cycles
# Streamlit Cloud may retain an older public_market module after a deploy.
# Reload the module before binding the function so per-engine diagnostics
# from the deployed source are present in each public validation cycle.
public_market_module = importlib.reload(public_market_module)
run_binance_spot_paper_cycles = public_market_module.run_binance_spot_paper_cycles
from atlas.backtest import run_sma_backtest, make_demo_prices
import inspect
from datetime import date, timedelta
import atlas.market_data as market_data
from atlas.research import walk_forward_sma, fee_sensitivity, compare_strategies


def build_risk_manager():
    """Build risk config compatibly across cloud module versions."""
    values = {
        "max_trade_notional": 500,
        "max_gross_exposure": 5000,
        "max_open_positions": 5,
        "min_confidence": 0.20,
        "max_daily_loss_pct": 0.02,
        "max_position_pct": 0.25,
        "stop_loss_pct": 0.05,
        "max_drawdown_pct": 0.10,
    }
    supported = inspect.signature(RiskConfig).parameters
    config = RiskConfig(**{k: v for k, v in values.items() if k in supported})
    if not hasattr(config, "max_daily_loss_pct"):
        config.max_daily_loss_pct = 0.02
    return RiskManager(config)


st.set_page_config(page_title="Atlas Trader", page_icon="📈", layout="wide")
st.title("Atlas Trader")
st.caption("跨市场量化交易台 · 免费云端演示版 · PAPER ONLY · build research-reload-r1")

try:
    # Import the module as a whole and reload it to avoid stale attributes
    # after Streamlit hot-reloads a deployment.
    import importlib
    paper_state = importlib.import_module("atlas.paper_state")
    paper_state = importlib.reload(paper_state)
    load_state = paper_state.load_state
    save_state = paper_state.save_state
    storage_status = getattr(
        paper_state,
        "storage_status",
        lambda: {
            "durable": False,
            "backend": "临时本地文件",
            "message": "当前部署未加载到存储状态检查函数；请检查应用部署版本。",
        },
    )
except Exception as exc:
    import traceback
    st.error("Atlas Trader 启动诊断：持久化模块加载失败")
    st.code(f"{type(exc).__name__}: {exc}")
    st.code(traceback.format_exc())
    st.stop()

if "broker" not in st.session_state:
    try:
        restored_broker, restored_demo_done = load_state(
            lambda **kwargs: PaperBroker(**kwargs)
        )
    except Exception as exc:
        # Render a safe, actionable storage diagnostic in the app instead of
        # allowing Streamlit Cloud to redact the useful exception.
        st.error("模拟账户云端存储连接失败。未重置或覆盖账户数据。")
        st.code(f"{type(exc).__name__}: {exc}")
        st.stop()
    st.session_state.broker = restored_broker
    st.session_state.demo_run_completed = restored_demo_done
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "demo_run_completed" not in st.session_state:
    st.session_state.demo_run_completed = False
if "reset_requested" not in st.session_state:
    st.session_state.reset_requested = False
if "risk_manager" not in st.session_state:
    st.session_state.risk_manager = build_risk_manager()

# Streamlit retains session_state objects across deployments. Migrate a manager
# created by pre-PR-38 code to the current classes without touching paper data.
_existing_manager = st.session_state.risk_manager
_existing_config = getattr(_existing_manager, "config", None)
_risk_defaults = {
    "max_trade_notional": 500.0,
    "max_gross_exposure": 5000.0,
    "max_open_positions": 5,
    "min_confidence": 0.20,
    "max_daily_loss_pct": 0.02,
    "max_position_pct": 0.25,
    "stop_loss_pct": 0.05,
    "max_drawdown_pct": 0.10,
}
_risk_values = {name: getattr(_existing_config, name, default) for name, default in _risk_defaults.items()}
if (
    not isinstance(_existing_manager, RiskManager)
    or _existing_config is None
    or any(not hasattr(_existing_config, name) for name in _risk_defaults)
    # Streamlit sessions can retain a RiskManager instance from an older
    # deployed module version. Migrate it if the backtest API is missing.
    or not callable(getattr(_existing_manager, "update_portfolio_state", None))
):
    _current_config = RiskConfig(**{
        name: value
        for name, value in _risk_values.items()
        if name in inspect.signature(RiskConfig).parameters
    })
    _migrated_manager = RiskManager(_current_config)
    for _state_name in (
        "_session_day", "_session_start_equity", "_circuit_breaker_tripped",
        "_peak_equity", "_max_drawdown_tripped",
    ):
        if hasattr(_existing_manager, _state_name):
            setattr(_migrated_manager, _state_name, getattr(_existing_manager, _state_name))
    st.session_state.risk_manager = _migrated_manager

if "backtest_result" not in st.session_state:
    st.session_state.backtest_result = None
if "risk_backtest_result" not in st.session_state:
    st.session_state.risk_backtest_result = None

broker = st.session_state.broker
# Attach durable persistence to every order transition, including restored managers.
order_manager = getattr(broker, "_paper_order_manager", None)
if order_manager is None:
    order_manager = PaperOrderManager(broker)
order_manager._on_change = lambda changed_broker: save_state(
    changed_broker, st.session_state.demo_run_completed
)
st.session_state.paper_order_manager = order_manager

integrity = paper_state.account_integrity_report(
    broker, st.session_state.demo_run_completed
)
st.subheader("交易前账户完整性检查")
if integrity["passed"]:
    st.success("账户检查通过：可以继续进行模拟分析。")
else:
    st.error("账户检查未通过：已阻止新一轮模拟分析，请先检查异常。")
st.dataframe(
    pd.DataFrame(integrity["checks"]),
    use_container_width=True,
    hide_index=True,
)
if integrity.get("diagnostics"):
    with st.expander("查看只读异常明细", expanded=True):
        st.caption("以下仅展示用于定位问题的成交/订单元数据；不会修改、删除或补造任何记录。")
        st.dataframe(
            pd.DataFrame(integrity["diagnostics"]),
            use_container_width=True,
            hide_index=True,
        )
if st.button("重新执行账户完整性检查", use_container_width=True):
    st.rerun()
st.warning("模拟交易专用。演示模块使用合成行情；公开行情验证仅读取交易所公开市场数据，不连接账户、不调用下单接口、不执行实盘交易。")

st.subheader("公开行情接入验证 · PAPER ONLY")
st.caption("使用 Binance 无需密钥的公开行情，通过独立临时模拟账本验证；不会触碰当前模拟账户，也不会调用交易所下单接口或自动成交。")
public_symbol = st.text_input("公开现货交易对", value="BTCUSDT", key="public_market_symbol")
public_feed_mode = st.radio("行情接入方式", ["Coinbase WebSocket：完整 level2 更新 + 公开成交", "Binance WebSocket：前五档深度 + 公开成交", "Binance REST：最优买卖价 + 最新价格"], horizontal=False, key="public_feed_mode")
if st.button("运行 10 轮公开行情验证", use_container_width=True, disabled=not integrity["passed"]):
    try:
        # Use a disposable in-memory paper ledger for public-feed validation.
        # Never attach this check to the user's persistent paper account.
        validation_broker = PaperBroker(
            starting_cash=10000.0, slippage_bps=0.0, fee_rate=0.0
        )
        validation_order_manager = PaperOrderManager(validation_broker)
        validation_risk_manager = build_risk_manager()
        public_engine = PaperTradingEngine(
            validation_order_manager,
            validation_risk_manager,
            router=SignalRouter(min_confidence=0.55, min_engines=2),
            config=EngineConfig(default_quantity=1, auto_fill_paper_orders=False),
        )
        for signal_engine in (
            OrderFlowEngine(), MomentumEngine(), VolatilityEngine(),
            WhaleFlowEngine(), ArbitrageEngine(),
        ):
            public_engine.register_signal_engine(signal_engine)
        public_coordinator = PaperExecutionCoordinator(public_engine)
        if public_feed_mode.startswith("Coinbase"):
            public_result = run_coinbase_websocket_paper_cycles(
                public_coordinator, symbol=public_symbol, count=10,
                sample_interval_seconds=1.0,
            )
        elif public_feed_mode.startswith("Binance WebSocket"):
            public_result = run_binance_websocket_paper_cycles(
                public_coordinator, symbol=public_symbol, count=10
            )
        else:
            public_result = run_binance_spot_paper_cycles(
                public_coordinator, symbol=public_symbol, count=10, interval_seconds=1.0
            )
        st.session_state.public_market_result = public_result
        st.success("公开行情已逐条送入模拟执行器。")
    except Exception as exc:
        st.error(f"公开行情验证失败；未执行任何交易所订单：{type(exc).__name__}: {exc}")
public_result = st.session_state.get("public_market_result")
if public_result:
    monitor = public_result["monitor"]
    quality = monitor["market_data_quality"]
    pc1, pc2, pc3, pc4 = st.columns(4)
    pc1.metric("完成模拟周期", str(monitor["cycles_completed"]))
    pc2.metric("行情通过", str(quality["accepted_count"]))
    pc3.metric("行情拒绝", str(quality["rejected_count"]))
    pc4.metric("账本核对", "通过" if monitor["reconciliation"]["matches"] else "异常")
    cycle_rows = [{
        "轮次": index + 1,
        "接收时间": result["timestamp"],
        "行情数": result["quotes_received"],
        "信号数": result["signals_count"],
        "提交模拟订单": result["submitted_count"],
        "模拟成交": result["fills_count"],
        "状态": result["status"],
    } for index, result in enumerate(public_result["cycles"])]
    st.dataframe(pd.DataFrame(cycle_rows), use_container_width=True, hide_index=True)
    st.caption(
        f"数据源：{public_result['source']}；交易对：{public_result['symbol']}。"
        "序号是本地轮询计数，不是交易所推送序号；REST 轮询快照不等同于 WebSocket 实时逐笔行情。"
    )
    st.subheader("策略引擎信号诊断")
    st.caption("逐轮显示五个引擎的信号结果、结构化未触发原因及路由共识；原因是基于本轮输入和引擎门槛的诊断，不改变策略决策。")
    diagnostic_rows = []
    raw_total = 0
    consensus_total = 0
    for cycle_index, cycle in enumerate(public_result["cycles"], start=1):
        diagnostic = cycle.get("signal_diagnostics", {})
        raw_count = diagnostic.get("raw_signal_count", 0)
        consensus_count = diagnostic.get("consensus_signal_count", 0)
        raw_total += raw_count
        consensus_total += consensus_count
        with st.expander(
            f"第 {cycle_index} 轮 · 原始信号 {raw_count} · 共识信号 {consensus_count}",
            expanded=(cycle_index == 1),
        ):
            engine_rows = []
            for engine in diagnostic.get("engines", []):
                signals = engine.get("signals", [])
                if not signals:
                    engine_rows.append({
                        "策略引擎": engine.get("engine", "unknown"),
                        "状态": "未产生信号",
                        "方向": "—",
                        "置信度": "—",
                        "强度": "—",
                        "说明": engine.get("no_signal_reason") or "本轮未触发；暂无结构化原因",
                    })
                else:
                    for signal in signals:
                        engine_rows.append({
                            "策略引擎": engine.get("engine", "unknown"),
                            "状态": "产生信号",
                            "方向": signal.get("side", "—"),
                            "置信度": f"{signal.get('confidence', 0):.3f}",
                            "强度": f"{signal.get('strength', 0):.3f}",
                            "说明": signal.get("rationale", ""),
                        })
            if engine_rows:
                st.dataframe(pd.DataFrame(engine_rows), use_container_width=True, hide_index=True)
            else:
                st.info("此轮没有可用的引擎诊断记录。")
            st.write(
                f"路由共识引擎：{', '.join(diagnostic.get('consensus_engines', [])) or '无'}"
            )
            router_rows = diagnostic.get("router_diagnostics", [])
            if router_rows:
                reason_labels = {
                    "approved": "通过共识",
                    "insufficient_independent_engines": "独立引擎数量不足",
                    "consensus_score_below_threshold": "共识评分低于门槛",
                    "direction_conflict": "买卖方向冲突",
                    "ignored_non_actionable_or_non_finite_signals": "信号不可执行或数值无效",
                }
                st.dataframe(pd.DataFrame([{
                    "资产": f"{item.get('asset_class') or '—'}:{item.get('symbol') or '—'}",
                    "方向": item.get("side") or "—",
                    "参与引擎": ", ".join(item.get("engines", [])) or "—",
                    "引擎数": item.get("engine_count", 0),
                    "实际评分": "—" if item.get("score") is None else f"{item['score']:.3f}",
                    "要求引擎数": item.get("required_engines", "—"),
                    "要求评分": item.get("required_score", "—"),
                    "路由结果": reason_labels.get(item.get("reason"), item.get("reason", "未知")),
                } for item in router_rows]), use_container_width=True, hide_index=True)
            diagnostic_rows.append({
                "轮次": cycle_index,
                "原始信号": raw_count,
                "共识信号": consensus_count,
                "共识引擎": ", ".join(diagnostic.get("consensus_engines", [])) or "无",
            })
    dc1, dc2 = st.columns(2)
    dc1.metric("10 轮原始信号合计", str(raw_total))
    dc2.metric("10 轮路由共识合计", str(consensus_total))
    if diagnostic_rows:
        st.dataframe(pd.DataFrame(diagnostic_rows), use_container_width=True, hide_index=True)
    coverage = public_result.get("signal_input_coverage", {})
    if coverage:
        with st.expander("查看行情输入覆盖范围", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [{"输入项": key, "当前状态": value} for key, value in coverage.items()]
                ),
                use_container_width=True,
                hide_index=True,
            )
_persist = storage_status()
if _persist["durable"]:
    st.success("账户存储：已检测到 Supabase 配置。")
    if st.button("测试 Supabase 云端读写（不影响模拟账户）"):
        try:
            paper_state.healthcheck()
            st.success("云端读写自检通过：测试记录已写入、读取并清理。模拟账户数据未改动。")
        except Exception as exc:
            st.error(f"云端读写自检失败：{exc}")
    if st.button("核对模拟账户云端存档（只读）"):
        try:
            check = paper_state.verify_account_state(
                broker, st.session_state.demo_run_completed
            )
            if not check["exists"]:
                st.error("Supabase 中暂未找到 default 模拟账户存档。")
            elif check["matches"]:
                st.success("模拟账户云端存档与当前账户完全一致。")
                st.caption(
                    f"云端更新时间：{check['updated_at'] or '数据库未提供'} · "
                    f"持仓：{check['remote_positions']} 项 · 成交：{check['remote_fills']} 笔"
                )
                if check.get("schema_version_differs"):
                    st.info(
                        f"账户内容一致；仅存档格式版本不同（云端 v{check['remote_version']} / "
                        f"当前 v{check['current_version']}）。旧版本受兼容支持，无需重置账户。"
                    )
            else:
                st.warning("云端存档与当前页面账户存在差异。此次检查只读，未修改任何数据。")
                st.caption(
                    f"云端更新时间：{check['updated_at'] or '数据库未提供'} · "
                    f"云端持仓：{check['remote_positions']} 项 · 云端成交：{check['remote_fills']} 笔"
                )
                if check.get("differences"):
                    st.caption("以下为只读字段差异摘要，不包含密钥，也不会修改账户：")
                    st.dataframe(
                        pd.DataFrame(check["differences"]),
                        use_container_width=True,
                        hide_index=True,
                    )
        except Exception as exc:
            st.error(f"模拟账户存档核对失败：{exc}")
else:
    st.error("账户存储尚未持久化：" + _persist["message"])
c1, c2, c3 = st.columns(3)
c1.metric("账户权益", f"{broker.portfolio().equity:,.2f}")
c2.metric("可用现金", f"{broker.portfolio().cash:,.2f}")
c3.metric("累计已实现盈亏", f"{broker.portfolio().realized_pnl:,.2f}")

st.subheader("历史权益与每日盈亏（成交事件重建）")
st.caption("根据当前快照中的模拟成交按时间顺序重建；不是逐日持久化的历史净值，也不代表真实市场表现。未发生成交的日期不补造数据。")
if broker.fills:
    ordered_fills = sorted(broker.fills, key=lambda fill: fill.timestamp)
    net_cash_change = sum(
        (fill.price * fill.quantity - fill.fee)
        if fill.side.value == "sell"
        else -(fill.price * fill.quantity + fill.fee)
        for fill in ordered_fills
    )
    replay_cash = float(broker.cash) - net_cash_change
    replay_starting_cash = replay_cash
    replay_positions = {}
    replay_marks = {}
    equity_points = [{
        "时间": ordered_fills[0].timestamp,
        "权益": replay_cash,
        "现金": replay_cash,
        "累计已实现盈亏": 0.0,
    }]
    replay_realized = 0.0
    for fill in ordered_fills:
        key = f"{fill.asset.asset_class.value}:{fill.asset.symbol}"
        position = replay_positions.get(key, {"quantity": 0.0, "average_price": 0.0})
        if fill.side.value == "buy":
            total_qty = position["quantity"] + fill.quantity
            total_cost = position["average_price"] * position["quantity"] + fill.price * fill.quantity
            position = {"quantity": total_qty, "average_price": total_cost / total_qty}
            replay_cash -= fill.price * fill.quantity + fill.fee
        else:
            replay_realized += (fill.price - position["average_price"]) * fill.quantity - fill.fee
            position["quantity"] -= fill.quantity
            replay_cash += fill.price * fill.quantity - fill.fee
        if position["quantity"] <= 1e-12:
            replay_positions.pop(key, None)
        else:
            replay_positions[key] = position
        replay_marks[key] = fill.price
        replay_equity = replay_cash + sum(
            item["quantity"] * replay_marks.get(pos_key, item["average_price"])
            for pos_key, item in replay_positions.items()
        )
        equity_points.append({
            "时间": fill.timestamp,
            "权益": replay_equity,
            "现金": replay_cash,
            "累计已实现盈亏": replay_realized,
        })
    # Append the authoritative current portfolio snapshot so the reconstructed
    # curve closes at the same marked equity shown by the account summary.
    current_portfolio = broker.portfolio()
    equity_points.append({
        "时间": max(fill.timestamp for fill in ordered_fills),
        "权益": float(current_portfolio.equity),
        "现金": float(current_portfolio.cash),
        "累计已实现盈亏": float(current_portfolio.realized_pnl),
    })
    equity_frame = pd.DataFrame(equity_points)
    equity_frame["时间"] = pd.to_datetime(equity_frame["时间"], utc=True)
    # Keep every fill event, including fills sharing the same timestamp.
    # Dropping duplicate timestamps would hide intermediate equity changes.
    equity_frame = equity_frame.sort_values("时间", kind="stable").reset_index(drop=True)
    # Use a monotonic event index for plotting: multiple fills can share the
    # same timestamp, which can collapse the datetime x-axis in Streamlit.
    equity_frame["事件序号"] = range(len(equity_frame))
    equity_min = float(equity_frame["权益"].min())
    equity_max = float(equity_frame["权益"].max())
    equity_span = equity_max - equity_min
    scale_padding = equity_span * 0.2 if equity_span > 0 else max(abs(equity_min) * 1e-6, 0.01)
    equity_chart = (
        alt.Chart(equity_frame)
        .mark_line(point=True)
        .encode(
            x=alt.X("事件序号:Q", title="成交事件顺序", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y(
                "权益:Q",
                title="账户权益",
                scale=alt.Scale(
                    domain=[equity_min - scale_padding, equity_max + scale_padding],
                    zero=False,
                ),
            ),
            tooltip=[
                alt.Tooltip("事件序号:Q", title="成交事件"),
                alt.Tooltip("时间:T", title="时间"),
                alt.Tooltip("权益:Q", title="账户权益", format=",.4f"),
            ],
        )
        .properties(height=360)
    )
    st.altair_chart(equity_chart, use_container_width=True)
    daily = equity_frame.copy()
    daily["日期"] = daily["时间"].dt.strftime("%Y-%m-%d")
    daily_summary = daily.groupby("日期", as_index=False).agg(
        日末权益=("权益", "last"),
        日末现金=("现金", "last"),
        累计已实现盈亏=("累计已实现盈亏", "last"),
    )
    daily_summary["当日权益变化"] = daily_summary["日末权益"].diff()
    if not daily_summary.empty:
        daily_summary.loc[daily_summary.index[0], "当日权益变化"] = (
            daily_summary.loc[daily_summary.index[0], "日末权益"] - replay_starting_cash
        )
    st.dataframe(daily_summary, use_container_width=True, hide_index=True)
    st.caption("提示：当前成交记录集中在同一时段时，曲线会很短；要获得可靠的逐日权益历史，需要后续增加每次账户变更时的持久化快照。")
else:
    st.info("当前快照没有成交记录，暂时无法从成交事件重建权益曲线。")

st.subheader("账户备份")
st.caption("导出当前模拟账户完整 JSON 快照，包含现金、持仓、成交记录和演示运行锁；不会包含 Supabase 密钥。")
st.download_button(
    "下载模拟账户 JSON 备份",
    data=paper_state.export_state(broker, st.session_state.demo_run_completed),
    file_name="atlas_trader_paper_backup.json",
    mime="application/json",
    use_container_width=True,
)

with st.expander("模拟风控配置与账户风险", expanded=True):
    risk_config = st.session_state.risk_manager.config
    with st.form("paper_risk_configuration"):
        c1, c2 = st.columns(2)
        max_trade = c1.number_input("单笔金额上限", min_value=1.0, value=float(risk_config.max_trade_notional), step=100.0)
        max_gross = c2.number_input("总持仓敞口上限", min_value=1.0, value=float(risk_config.max_gross_exposure), step=500.0)
        max_positions = c1.number_input("最大持仓标的数", min_value=1, max_value=100, value=int(risk_config.max_open_positions), step=1)
        max_position_pct = c2.slider("单一标的仓位上限", min_value=0.01, max_value=1.0, value=float(risk_config.max_position_pct), step=0.01, format="%.0f%%")
        stop_loss_pct = c1.slider("单仓止损提醒阈值", min_value=0.01, max_value=0.50, value=float(risk_config.stop_loss_pct), step=0.01, format="%.0f%%")
        max_daily_loss_pct = c2.slider("每日亏损熔断", min_value=0.001, max_value=0.20, value=float(risk_config.max_daily_loss_pct), step=0.001, format="%.1f%%")
        max_drawdown_pct = c1.slider("账户最大回撤熔断", min_value=0.01, max_value=0.50, value=float(risk_config.max_drawdown_pct), step=0.01, format="%.0f%%")
        min_confidence = c2.slider("最低信号置信度", min_value=0.0, max_value=1.0, value=float(risk_config.min_confidence), step=0.01)
        apply_risk = st.form_submit_button("应用模拟风控参数", use_container_width=True)
    if apply_risk:
        risk_config.max_trade_notional = max_trade
        risk_config.max_gross_exposure = max_gross
        risk_config.max_open_positions = int(max_positions)
        risk_config.max_position_pct = max_position_pct
        risk_config.stop_loss_pct = stop_loss_pct
        risk_config.max_daily_loss_pct = max_daily_loss_pct
        risk_config.max_drawdown_pct = max_drawdown_pct
        risk_config.min_confidence = min_confidence
        st.success("模拟风控参数已应用到当前会话。")
        st.rerun()
    risk_report = st.session_state.risk_manager.risk_snapshot(broker.portfolio())
    st.write({
        "账户权益": f"{risk_report['equity']:,.2f}",
        "当前总敞口": f"{risk_report['gross_exposure']:,.2f}",
        "总敞口占权益比例": f"{risk_report['gross_exposure_pct']:.1%}",
        "账户历史峰值权益（本会话）": f"{risk_report['peak_equity']:,.2f}",
        "当前回撤（相对本会话峰值）": f"{risk_report['drawdown_pct']:.2%}",
        "最大回撤熔断": "已触发" if risk_report["max_drawdown_tripped"] else "未触发",
    })
    breaches = risk_report["stop_loss_breaches"]
    if breaches:
        st.warning("发现达到止损提醒阈值的持仓。当前仅报警，不会自动卖出。")
        st.dataframe(pd.DataFrame(breaches), use_container_width=True, hide_index=True)
    else:
        st.success("当前没有持仓触发止损提醒。")
    st.caption("止损阈值用于提示，不自动提交卖单；每日亏损和最大回撤熔断会阻止新增买入。账户峰值回撤从本会话开始跟踪。")

left, right = st.columns(2)
with left:
    if st.button("运行一轮六引擎分析", type="primary", use_container_width=True, disabled=st.session_state.demo_run_completed or not integrity["passed"]):
        # Use the named parameter only when the deployed demo module supports it.
        # This avoids positional-argument mismatches during Streamlit Cloud rollouts.
        demo_params = inspect.signature(run_demo).parameters
        if "risk_manager" in demo_params:
            st.session_state.last_result = run_demo(broker, risk_manager=st.session_state.risk_manager)
        else:
            st.session_state.last_result = run_demo(broker)
        st.session_state.demo_run_completed = True
        save_state(broker, True)
        st.rerun()
with right:
    if st.button("申请重置模拟账户", use_container_width=True):
        st.session_state.reset_requested = True
if st.session_state.reset_requested:
    st.warning("确认后将清空当前模拟账户的现金变化、持仓、成交记录和演示运行锁。此操作不可撤销。")
    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        if st.button("确认清空并重置", type="primary", use_container_width=True):
            st.session_state.broker = PaperBroker(starting_cash=100000, slippage_bps=5, fee_rate=0.001)
            st.session_state.last_result = None
            st.session_state.demo_run_completed = False
            st.session_state.reset_requested = False
            st.session_state.risk_manager = build_risk_manager()
            save_state(st.session_state.broker, False)
            st.rerun()
    with cancel_col:
        if st.button("取消", use_container_width=True):
            st.session_state.reset_requested = False
            st.rerun()

result = st.session_state.last_result
if result:
    st.subheader("信号引擎")
    rows = []
    for name in ["order_flow", "momentum", "volatility", "whale_flow", "arbitrage"]:
        rows.append({"引擎": name, "本轮信号数": sum(1 for s in result["signals"] if s.engine == name), "状态": "已运行"})
    rows.append({"引擎": "signal_router", "本轮信号数": len(result["approved"]), "状态": "已运行"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.subheader("本轮信号")
    st.dataframe(pd.DataFrame([{
        "引擎": s.engine, "资产": s.asset.symbol, "市场": s.asset.asset_class.value,
        "方向": s.side.value, "置信度": round(s.confidence, 3),
        "强度": round(s.strength, 3), "理由": s.rationale
    } for s in result["signals"]]), use_container_width=True, hide_index=True)
    st.subheader("风控与订单拦截")
    st.write({"每日亏损熔断": "已触发" if result.get("circuit_breaker_tripped") else "未触发",
              "被拒绝订单数": len(result.get("rejected", []))})
    if result.get("rejected"):
        st.dataframe(pd.DataFrame(result["rejected"]), use_container_width=True, hide_index=True)
    st.subheader("模拟成交")
    st.dataframe(pd.DataFrame([{
        "订单": f.order_id[:8], "资产": f.asset.symbol, "方向": f.side.value,
        "数量": f.quantity, "成交价": f.price, "手续费": f.fee, "模式": f.mode
    } for f in broker.fills]), use_container_width=True, hide_index=True)

portfolio = broker.portfolio()
st.subheader("当前持仓")
pos_rows = [{"资产": p.asset.symbol, "类别": p.asset.asset_class.value,
             "数量": p.quantity, "均价": p.average_price, "演示标记价格": p.market_price}
            for p in portfolio.positions]
if pos_rows:
    st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)
else:
    st.info("暂无持仓。点击“运行一轮六引擎分析”开始模拟。")

# Always show the complete persisted paper-fill ledger, not only the latest cycle.
st.subheader("全部模拟成交记录（只读）")
st.caption("以下记录来自当前模拟账户快照；仅展示，不会修改或补造成交。")
all_fills = list(broker.fills)
if all_fills:
    fill_rows = [{
        "成交时间": f.timestamp.isoformat(),
        "订单编号": f.order_id,
        "资产": f.asset.symbol,
        "市场": f.asset.asset_class.value,
        "方向": f.side.value,
        "数量": f.quantity,
        "成交价格": f.price,
        "手续费": f.fee,
        "模式": f.mode,
    } for f in all_fills]
    st.dataframe(
        pd.DataFrame(fill_rows).sort_values("成交时间", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    st.metric("累计模拟成交笔数", len(all_fills))
else:
    st.info("当前模拟账户没有成交记录。")

st.divider()
st.header("策略回测 · PAPER RESEARCH")
st.caption("可选择免费公开历史日线（美股 Stooq / 加密货币 Binance），也可使用合成演示数据或上传 CSV。仅读取公开行情，不需要账户或 API 密钥。")
with st.expander("回测参数", expanded=True):
    a, b, c = st.columns(3)
    initial_cash = a.number_input("初始资金", min_value=100.0, value=10000.0, step=1000.0, key="bt_cash")
    fast_window = b.number_input("快速均线窗口", min_value=2, max_value=50, value=5, step=1, key="bt_fast")
    slow_window = c.number_input("慢速均线窗口", min_value=3, max_value=200, value=20, step=1, key="bt_slow")
    d, e = st.columns(2)
    fee_pct = d.number_input("单边手续费（%）", min_value=0.0, max_value=2.0, value=0.10, step=0.01, key="bt_fee")
    slippage = e.number_input("单边滑点（基点）", min_value=0.0, max_value=200.0, value=5.0, step=1.0, key="bt_slip")
    data_mode = st.selectbox("行情来源", [
        "免费历史行情：美股（日线 / Stooq）",
        "免费历史行情：加密货币（日线 / Binance）",
        "合成演示数据（非真实行情）",
        "上传 CSV 文件"
    ], key="bt_data_mode")
    market = "美股（Stooq）" if data_mode.startswith("免费历史行情：美股") else "加密货币现货（Binance 公共数据）"
    symbol_default = "AAPL" if market.startswith("美股") else "BTCUSDT"
    symbol = st.text_input("代码 / 交易对", value=symbol_default, key="bt_symbol")
    date_col1, date_col2 = st.columns(2)
    end_default = date.today() - timedelta(days=1)
    start_default = end_default - timedelta(days=365 * 3)
    start_date = date_col1.date_input("历史开始日期", value=start_default, key="bt_start")
    end_date = date_col2.date_input("历史结束日期", value=end_default, key="bt_end")
    periods_per_year = st.number_input(
        "每年数据周期数（美股日线通常 252；加密货币日线通常 365）",
        min_value=1, max_value=366,
        value=365 if data_mode.startswith("免费历史行情：加密货币") else 252,
        step=1, key="bt_periods_per_year")
    uploaded = st.file_uploader("CSV 文件（date,close）", type=["csv"], key="bt_csv") if data_mode == "上传 CSV 文件" else None

if st.button("运行策略回测", type="primary", use_container_width=True):
    try:
        if data_mode.startswith("免费历史行情"):
            importlib.reload(market_data)
            raw = market_data.fetch_historical_daily(market, symbol, start_date, end_date)
            bt_dates = raw["date"].astype(str).tolist()
            bt_prices = pd.to_numeric(raw["close"], errors="raise").tolist()
            data_label = f"{raw.attrs.get('source', market)} · {symbol.upper()} · {bt_dates[0]} 至 {bt_dates[-1]} · {len(raw)} 根日线"
        elif data_mode == "上传 CSV 文件":
            if uploaded is None:
                raise ValueError("请先上传 CSV 文件。")
            raw = pd.read_csv(uploaded)
            if not {"date", "close"}.issubset(raw.columns):
                raise ValueError("CSV 必须包含 date 和 close 两列。")
            bt_dates = raw["date"].astype(str).tolist()
            bt_prices = pd.to_numeric(raw["close"], errors="raise").tolist()
            data_label = "用户上传 CSV"
        else:
            bt_dates, bt_prices = make_demo_prices(240)
            data_label = "合成演示数据（非真实行情）"
        st.session_state.backtest_result = run_sma_backtest(
            bt_prices, bt_dates, initial_cash=float(initial_cash),
            fast_window=int(fast_window), slow_window=int(slow_window),
            fee_rate=float(fee_pct) / 100, slippage_bps=float(slippage),
            periods_per_year=int(periods_per_year))
        st.session_state.backtest_data_label = data_label
        st.session_state.backtest_prices = list(bt_prices)
        st.session_state.backtest_dates = list(bt_dates)
        st.session_state.backtest_research_params = {
            "initial_cash": float(initial_cash),
            "fee_rate": float(fee_pct) / 100,
            "slippage_bps": float(slippage),
            "periods_per_year": int(periods_per_year),
        }
    except Exception as exc:
        st.error(f"回测未能运行：{exc}")

if st.session_state.backtest_result is not None:
    bt = st.session_state.backtest_result
    st.caption(f"数据来源：{st.session_state.backtest_data_label}")
    x, y, z = st.columns(3)
    x.metric("总收益率", f"{bt.total_return_pct:.2f}%")
    y.metric("最大回撤", f"{bt.max_drawdown_pct:.2f}%")
    z.metric("最终权益", f"{bt.final_equity:,.2f}")
    x, y, z = st.columns(3)
    x.metric("已完成交易轮次", str(bt.trades))
    y.metric("胜率", f"{bt.win_rate_pct:.1f}%")
    z.metric("累计手续费", f"{bt.fees_paid:,.2f}")
    st.subheader("风险调整后表现")
    x, y, z = st.columns(3)
    x.metric("年化收益率（估算）", f"{bt.annualized_return_pct:.2f}%")
    y.metric("年化波动率", f"{bt.annualized_volatility_pct:.2f}%")
    z.metric("夏普比率（无风险利率按 0）", f"{bt.sharpe_ratio:.2f}")
    st.caption(f"年化按每年 {bt.periods_per_year} 个数据周期估算；夏普比率采用样本标准差、无风险利率 0，短样本结果仅供参考。")
    st.subheader("交易质量")
    x, y, z = st.columns(3)
    x.metric("盈利 / 亏损交易", f"{bt.winning_trades} / {bt.losing_trades}")
    y.metric("平均每轮盈亏", f"{bt.average_trade_pnl:,.2f}")
    z.metric("盈亏因子", f"{bt.profit_factor:.2f}" if bt.profit_factor is not None else "暂无可计算值")
    st.subheader("基准对比（买入并持有）")
    bx, by = st.columns(2)
    bx.metric("买入并持有收益率", f"{bt.buy_hold_return_pct:.2f}%")
    by.metric("策略超额收益", f"{bt.excess_return_pct:+.2f} 个百分点")
    st.subheader("权益曲线")
    st.line_chart(pd.DataFrame(bt.equity_curve).set_index("date")[[ "equity" ]], use_container_width=True)
    st.subheader("交易明细")
    if bt.trades_log:
        st.dataframe(pd.DataFrame(bt.trades_log), use_container_width=True, hide_index=True)
    else:
        st.info("该参数和数据组合没有产生交易。")
    st.download_button("下载回测权益曲线 CSV",
        pd.DataFrame(bt.equity_curve).to_csv(index=False).encode("utf-8-sig"),
        file_name="atlas_backtest_equity.csv", mime="text/csv", use_container_width=True)

if st.session_state.get("backtest_prices") is not None:
    st.divider()
    st.header("账户风控约束回测 · PAPER ONLY")
    st.caption("使用当前模拟风控配置重新运行独立历史回测；不会读取、修改或写入模拟账户持仓、现金和成交记录。止损阈值只产生提醒，不自动平仓。")
    if st.button("运行账户风控约束回测", use_container_width=True, key="run_risk_managed_backtest"):
        try:
            active = st.session_state.risk_manager.config
            risk_config_copy = RiskConfig(**{
                name: getattr(active, name)
                for name in inspect.signature(RiskConfig).parameters
                if hasattr(active, name)
            })
            st.session_state.risk_backtest_result = run_risk_managed_sma_backtest(
                st.session_state.backtest_prices,
                st.session_state.backtest_dates,
                initial_cash=st.session_state.backtest_research_params["initial_cash"],
                fast_window=int(st.session_state.get("bt_fast", 5)),
                slow_window=int(st.session_state.get("bt_slow", 20)),
                risk_config=risk_config_copy,
                fee_rate=st.session_state.backtest_research_params["fee_rate"],
                slippage_bps=st.session_state.backtest_research_params["slippage_bps"],
                asset_class=AssetClass.CRYPTO if str(st.session_state.get("bt_data_mode", "")).startswith("免费历史行情：加密货币") else AssetClass.STOCK,
                symbol=str(st.session_state.get("bt_symbol", "BACKTEST")).upper(),
            )
        except Exception as exc:
            st.error(f"风控约束回测未能运行：{exc}")
    risk_bt = st.session_state.get("risk_backtest_result")
    if risk_bt:
        rc = st.columns(3)
        rc[0].metric("风控回测收益率", f"{risk_bt['total_return_pct']:.2f}%")
        rc[1].metric("最大回撤", f"{risk_bt['max_drawdown_pct']:.2f}%")
        rc[2].metric("最终权益", f"{risk_bt['final_equity']:,.2f}")
        rc = st.columns(3)
        rc[0].metric("模拟成交笔数", str(len(risk_bt["trades"])))
        rc[1].metric("风控拒单数", str(len(risk_bt["rejected_orders"])))
        rc[2].metric("止损提醒数", str(len(risk_bt["stop_loss_alerts"])))
        st.metric("最大回撤熔断", "已触发" if risk_bt["max_drawdown_tripped"] else "未触发")
        st.line_chart(pd.DataFrame(risk_bt["equity_curve"]).set_index("date")[["equity"]], use_container_width=True)
        if risk_bt["rejected_orders"]:
            st.subheader("风控拒单明细")
            st.dataframe(pd.DataFrame(risk_bt["rejected_orders"]), use_container_width=True, hide_index=True)
        if risk_bt["stop_loss_alerts"]:
            st.subheader("止损提醒（不自动平仓）")
            st.dataframe(pd.DataFrame(risk_bt["stop_loss_alerts"]), use_container_width=True, hide_index=True)
        if risk_bt["trades"]:
            st.subheader("风控回测成交明细")
            st.dataframe(pd.DataFrame(risk_bt["trades"]), use_container_width=True, hide_index=True)
        st.download_button(
            "下载风控回测 JSON",
            data=__import__("json").dumps(risk_bt, ensure_ascii=False, indent=2),
            file_name="atlas_risk_managed_backtest.json",
            mime="application/json",
            use_container_width=True,
        )

    st.divider()
    st.header("样本外验证与成本敏感性 · PAPER RESEARCH")
    st.caption("滚动窗口内只用训练段选择均线参数，再在后续测试段独立评估；手续费敏感性固定策略参数，仅改变单边手续费。")
    research_params = st.session_state.backtest_research_params
    with st.expander("滚动样本外验证", expanded=False):
        wf1, wf2, wf3 = st.columns(3)
        total_bars = len(st.session_state.backtest_prices)
        train_default = min(180, max(60, total_bars - 60))
        train_size = wf1.number_input("训练窗口长度（根）", min_value=60, max_value=max(60, total_bars-22), value=train_default, step=20, key="wf_train")
        test_default = min(60, max(22, total_bars-int(train_size)))
        test_size = wf2.number_input("测试窗口长度（根）", min_value=22, max_value=max(22, total_bars-60), value=test_default, step=10, key="wf_test")
        step_size = wf3.number_input("滚动步长（根；不得小于测试窗口）", min_value=int(test_size), max_value=max(int(test_size), total_bars), value=int(test_size), step=1, key="wf_step")
        if st.button("运行滚动样本外验证", use_container_width=True):
            try:
                # Refresh the dependency and research module in order so the
                # current session cannot call a stale walk_forward_sma object.
                backtest_module = importlib.import_module("atlas.backtest")
                importlib.reload(backtest_module)
                research_module = importlib.import_module("atlas.research")
                research_module = importlib.reload(research_module)
                wf = research_module.walk_forward_sma(
                    st.session_state.backtest_prices, st.session_state.backtest_dates,
                    initial_cash=research_params["initial_cash"],
                    train_size=int(train_size), test_size=int(test_size), step_size=int(step_size),
                    fee_rate=research_params["fee_rate"],
                    slippage_bps=research_params["slippage_bps"],
                    periods_per_year=research_params["periods_per_year"])
                if "audit" not in wf or not isinstance(wf.get("audit"), dict):
                    raise RuntimeError("当前研究模块未返回交易审计字段；请稍后重新加载应用。")
                st.session_state.walk_forward_result = wf
                st.session_state.walk_forward_result_version = "oos-liquidation-r1"
            except Exception as exc:
                st.error(f"样本外验证未能运行：{exc}")
        wf = st.session_state.get("walk_forward_result")
        if wf and ("audit" not in wf or st.session_state.get("walk_forward_result_version") != "oos-liquidation-r1"):
            st.session_state.pop("walk_forward_result", None)
            st.session_state.pop("walk_forward_result_version", None)
            wf = None
            st.warning("检测到旧版样本外验证缓存，已安全丢弃旧分析结果（未影响模拟账户）。请重新点击“运行滚动样本外验证”生成包含交易审计的新结果。")
        if wf:
            m1, m2, m3 = st.columns(3)
            m1.metric("测试折数", str(wf["fold_count"]))
            m2.metric("累计样本外收益", f"{wf['compounded_oos_return_pct']:.2f}%")
            m3.metric("盈利测试折", f"{wf['positive_oos_folds']} / {wf['fold_count']}")
            audit = wf["audit"]
            st.subheader("逐折交易与成本汇总")
            ac = st.columns(4)
            ac[0].metric("买入次数", str(audit["buy_count"]))
            ac[1].metric("卖出次数", str(audit["sell_count"]))
            ac[2].metric("期末仍持仓折数", str(audit["open_position_folds"]))
            ac[3].metric("总交易成本", f"{audit['total_costs']:,.2f}")
            audit_rows = [
                {"项目": "已实现盈亏（卖出平仓，含交易手续费）", "金额": audit["realized_pnl"]},
                {"项目": "未实现盈亏（未平仓按期末收盘估值，含买入手续费）", "金额": audit["unrealized_pnl"]},
                {"项目": "累计手续费", "金额": audit["fees_paid"]},
                {"项目": "累计滑点损失", "金额": audit["slippage_paid"]},
                {"项目": "各折独立初始资金口径净盈亏合计", "金额": audit["net_pnl_sum_independent_folds"]},
                {"项目": "复合收益逐折贡献金额", "金额": audit["compounded_pnl_contribution"]},
                {"项目": "强制平仓后累计已实现盈亏", "金额": audit["forced_exit_realized_pnl"]},
                {"项目": "强制平仓手续费", "金额": audit["forced_exit_fees_paid"]},
                {"项目": "强制平仓滑点损失", "金额": audit["forced_exit_slippage_paid"]},
            ]
            st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)
            fold_display = pd.DataFrame(wf["folds"]).rename(columns={
                "train_start": "训练起始索引", "train_end": "训练结束索引",
                "test_start": "测试起始索引", "test_end": "测试结束索引",
                "selected_fast_window": "快速均线", "selected_slow_window": "慢速均线",
                "train_return_pct": "训练收益(%)", "test_return_pct": "测试收益(%)",
                "test_max_drawdown_pct": "测试最大回撤(%)", "test_trades": "完成交易轮次",
                "buy_count": "买入次数", "sell_count": "卖出次数", "open_position": "期末仍持仓",
                "realized_pnl": "已实现盈亏", "unrealized_pnl": "未实现盈亏",
                "fees_paid": "手续费", "slippage_paid": "滑点损失", "total_costs": "总成本",
                "pnl_contribution": "本折净盈亏", "warmup_start": "预热起始索引",
                "warmup_end": "预热结束索引", "first_tradable_bar": "首个可交易索引",
                "first_tradable_date": "首个可交易日期",
                "forced_exit_return_pct": "强制平仓收益(%)",
                "forced_exit_final_equity": "强制平仓期末权益",
                "forced_exit_fees_paid": "强制平仓手续费",
                "forced_exit_slippage_paid": "强制平仓滑点损失",
                "forced_exit_realized_pnl": "强制平仓已实现盈亏"})
            st.subheader("逐折明细与预热边界核对")
            st.dataframe(fold_display, use_container_width=True, hide_index=True)
            st.caption(wf["methodology"] + " 已实现盈亏按卖出成交记录统计；未实现盈亏按未平仓买入价（含买入手续费）与测试期末收盘价估值，不含假设卖出手续费。强制平仓对照在每折最后一根收盘价计入卖出手续费和滑点。")
            continuous = wf.get("continuous_oos")
            if continuous is None:
                st.info("当前滚动步长大于测试窗口，测试折之间存在空档，因此不计算连续账户结果。将滚动步长设为等于测试窗口后重新运行。")
            else:
                st.subheader("连续九折账户与同期买入持有对照")
                cc = st.columns(3)
                cc[0].metric("连续账户收益", f"{continuous['return_pct']:.2f}%")
                cc[1].metric("AAPL 买入持有收益", f"{continuous['buy_hold_return_pct']:.2f}%")
                cc[2].metric("超额收益", f"{continuous['excess_return_pct']:+.2f} 个百分点")
                st.dataframe(pd.DataFrame([{
                    "期末权益": continuous["final_equity"],
                    "买入次数": continuous["buy_count"],
                    "卖出次数（含期末强平）": continuous["sell_count"],
                    "手续费": continuous["fees_paid"],
                    "滑点损失": continuous["slippage_paid"],
                    "总成本": continuous["total_costs"],
                    "期末强制平仓": continuous["forced_liquidated"],
                }]), use_container_width=True, hide_index=True)
                st.caption("连续账户跨相邻测试折保留现金与持仓；每折边界只更新训练期选出的均线参数。买入持有在首个样本外交易日买入、末日卖出，双方均计入手续费与滑点。")

    with st.expander("手续费敏感性分析", expanded=False):
        fee_values = st.multiselect("测试单边手续费（%）", [0.0, 0.025, 0.05, 0.1, 0.2, 0.5], default=[0.0, 0.05, 0.1, 0.2, 0.5], key="fee_sensitivity_values")
        if st.button("运行手续费敏感性分析", use_container_width=True, disabled=not fee_values):
            try:
                rows = fee_sensitivity(
                    st.session_state.backtest_prices, st.session_state.backtest_dates,
                    fast_window=int(fast_window), slow_window=int(slow_window),
                    fee_rates=[v / 100 for v in fee_values],
                    initial_cash=research_params["initial_cash"],
                    slippage_bps=research_params["slippage_bps"],
                    periods_per_year=research_params["periods_per_year"])
                st.session_state.fee_sensitivity_result = rows
            except Exception as exc:
                st.error(f"手续费敏感性分析未能运行：{exc}")
        fee_rows = st.session_state.get("fee_sensitivity_result")
        if fee_rows:
            st.dataframe(pd.DataFrame(fee_rows), use_container_width=True, hide_index=True)

    with st.expander("滑点敏感性分析", expanded=False):
        slip_values = st.multiselect("测试单边滑点（基点）", [0.0, 2.5, 5.0, 10.0, 20.0, 50.0], default=[0.0, 2.5, 5.0, 10.0, 20.0], key="slippage_sensitivity_values")
        if st.button("运行滑点敏感性分析", use_container_width=True, disabled=not slip_values):
            try:
                # Refresh both dependencies in order: research imports run_sma_backtest
                # from backtest, whose result schema now includes slippage_paid.
                backtest_module = importlib.import_module("atlas.backtest")
                importlib.reload(backtest_module)
                research_module = importlib.import_module("atlas.research")
                research_module = importlib.reload(research_module)
                rows = research_module.slippage_sensitivity(
                    st.session_state.backtest_prices, st.session_state.backtest_dates,
                    fast_window=int(fast_window), slow_window=int(slow_window),
                    slippage_values_bps=slip_values,
                    fee_rate=research_params["fee_rate"],
                    initial_cash=research_params["initial_cash"],
                    periods_per_year=research_params["periods_per_year"])
                st.session_state.slippage_sensitivity_result = rows
            except Exception as exc:
                st.error(f"滑点敏感性分析未能运行：{exc}")
        slip_rows = st.session_state.get("slippage_sensitivity_result")
        if slip_rows:
            slip_display = pd.DataFrame(slip_rows).rename(columns={
                "slippage_bps_one_way": "单边滑点(bps)",
                "total_return_pct": "总收益率(%)",
                "max_drawdown_pct": "最大回撤(%)",
                "trades": "完成交易轮次",
                "fees_paid": "手续费",
                "slippage_paid": "滑点损失",
                "sharpe_ratio": "夏普比率",
            })
            st.dataframe(slip_display, use_container_width=True, hide_index=True)
            st.caption("手续费按实际成交额计提；滑点损失按成交价相对信号日收盘价的差额单独统计。两者分开显示，不应只看手续费判断交易成本。")

    with st.expander("多策略对照（全样本描述性比较）", expanded=False):
        st.caption("比较固定参数的 SMA 组合与买入持有基准。全样本排名不等于样本外表现；买入持有的回撤和夏普暂不显示，避免指标口径不一致。")
        if st.button("运行多策略对照", use_container_width=True):
            try:
                comparison = compare_strategies(
                    st.session_state.backtest_prices, st.session_state.backtest_dates,
                    initial_cash=research_params["initial_cash"],
                    parameter_pairs=((3, 15), (5, 20), (8, 30), (10, 40)),
                    fee_rate=research_params["fee_rate"],
                    slippage_bps=research_params["slippage_bps"],
                    periods_per_year=research_params["periods_per_year"])
                st.session_state.strategy_comparison_result = comparison
            except Exception as exc:
                st.error(f"多策略对照未能运行：{exc}")
        comparison = st.session_state.get("strategy_comparison_result")
        if comparison:
            st.dataframe(pd.DataFrame(comparison["rows"]), use_container_width=True, hide_index=True)
            st.caption(comparison["note"])


    with st.expander("稳健均线选择 + 现金基准 + 未触碰留出验证", expanded=True):
        st.caption("末段留出数据完全不参与均线选择；参数只在前段训练数据的三个连续验证块中按稳健评分选择。现金年化收益率是可编辑假设，不代表实时存款/国债报价。")
        hc1, hc2 = st.columns(2)
        holdout_pct = hc1.slider("最终未触碰留出比例（%）", 10, 40, 20, 5, key="robust_holdout_pct")
        cash_yield = hc2.number_input("现金基准年化收益率（%）", min_value=0.0, max_value=20.0, value=3.5, step=0.25, key="robust_cash_yield")
        if st.button("运行稳健选择与全新留出验证", use_container_width=True, key="run_robust_holdout"):
            try:
                from atlas.robust_research import robust_sma_holdout
                robust_result = robust_sma_holdout(
                    st.session_state.backtest_prices,
                    st.session_state.backtest_dates,
                    initial_cash=research_params["initial_cash"],
                    holdout_fraction=holdout_pct / 100,
                    cash_annual_yield_pct=float(cash_yield),
                    fee_rate=research_params["fee_rate"],
                    slippage_bps=research_params["slippage_bps"],
                    periods_per_year=research_params["periods_per_year"],
                )
                st.session_state.robust_holdout_result = robust_result
                st.session_state.robust_holdout_result_version = "robust-holdout-r1"
            except Exception as exc:
                st.error(f"稳健留出验证未能运行：{exc}")
        robust = st.session_state.get("robust_holdout_result")
        if robust and st.session_state.get("robust_holdout_result_version") == "robust-holdout-r1":
            st.write(f"参数选择区间截至：{robust['train_end_date']}；完全未触碰测试区间：{robust['holdout_start_date']} 至 {robust['holdout_end_date']}（{robust['holdout_bars']} 根）")
            st.write(f"选中参数：SMA {robust['selected']['fast_window']}/{robust['selected']['slow_window']}；稳健评分：{robust['selected']['robust_score']:.3f}")
            bm = st.columns(3)
            bm[0].metric("留出集策略收益", f"{robust['holdout_strategy_return_pct']:.2f}%")
            bm[1].metric("现金基准收益", f"{robust['cash_return_pct']:.2f}%")
            bm[2].metric("相对现金超额", f"{robust['strategy_excess_vs_cash_pct']:+.2f} 个百分点")
            bm2 = st.columns(3)
            bm2[0].metric("同期买入持有", f"{robust['buy_hold_return_pct']:.2f}%")
            bm2[1].metric("策略最大回撤", f"{robust['holdout_max_drawdown_pct']:.2f}%")
            bm2[2].metric("策略夏普比率", f"{robust['holdout_sharpe_ratio']:.2f}")
            st.subheader("不同市场阶段")
            st.dataframe(pd.DataFrame(robust["regime_performance"]).rename(columns={
                "regime": "市场阶段", "bars": "样本根数",
                "strategy_return_pct": "策略阶段收益(%)",
                "mean_bar_return_pct": "平均单根收益(%)",
            }), use_container_width=True, hide_index=True)
            st.subheader("训练区间内的参数稳健性评分")
            st.dataframe(pd.DataFrame(robust["candidate_scores"]), use_container_width=True, hide_index=True)
            st.caption(robust["methodology"])
            st.caption(f"留出集交易 {robust['holdout_trades']} 轮；手续费 {robust['holdout_fees_paid']:.2f}；滑点 {robust['holdout_slippage_paid']:.2f}。现金收益按 {robust['cash_annual_yield_pct']:.2f}% 年化假设、{research_params['periods_per_year']} 个周期/年复利估算。")
            st.download_button("下载稳健选择与留出验证 JSON", data=__import__("json").dumps(robust, ensure_ascii=False, indent=2), file_name="atlas_robust_holdout_report.json", mime="application/json", use_container_width=True)

st.caption("历史数据来自第三方免费公开接口，可能延迟、缺失或受服务条款/访问限制影响。美股 Stooq 和 Binance 日线仅供研究；Binance 数据不代表所有交易所价格。免费部署版可能休眠。PAPER ONLY，不连接真实账户或执行实盘订单。")
