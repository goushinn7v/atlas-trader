"""Best-effort local persistence for the paper-only dashboard.

Streamlit Community Cloud local storage is ephemeral; this survives reruns and
ordinary process restarts on the same filesystem, but is not a durable database.
"""
import json
import os
from pathlib import Path
from atlas.models import Fill, Position

STATE_PATH = Path(os.environ.get("ATLAS_PAPER_STATE_PATH", "/tmp/atlas_trader_paper_state.json"))


def save_state(broker, demo_run_completed: bool) -> None:
    payload = {
        "version": 1,
        "cash": broker.cash,
        "slippage_bps": broker.slippage_bps,
        "fee_rate": broker.fee_rate,
        "realized_pnl": broker.realized_pnl,
        "positions": {k: v.model_dump(mode="json") for k, v in broker.positions.items()},
        "fills": [f.model_dump(mode="json") for f in broker.fills],
        "idempotency_keys": {k: v.order_id for k, v in broker._idempotency_keys.items()},
        "demo_run_completed": bool(demo_run_completed),
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp.replace(STATE_PATH)


def load_state(broker_factory):
    if not STATE_PATH.exists():
        return broker_factory(), False
    try:
        payload = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError("Unsupported paper state version")
        broker = broker_factory(
            starting_cash=float(payload["cash"]),
            slippage_bps=float(payload["slippage_bps"]),
            fee_rate=float(payload["fee_rate"]),
        )
        broker.realized_pnl = float(payload["realized_pnl"])
        broker.positions = {k: Position.model_validate(v) for k, v in payload["positions"].items()}
        broker.fills = [Fill.model_validate(v) for v in payload["fills"]]
        fills_by_id = {f.order_id: f for f in broker.fills}
        broker._idempotency_keys = {
            k: fills_by_id[v] for k, v in payload["idempotency_keys"].items() if v in fills_by_id
        }
        return broker, bool(payload.get("demo_run_completed", False))
    except Exception:
        # Fail closed: do not silently overwrite a corrupt state or create new fills.
        raise RuntimeError(f"模拟账户持久化文件损坏或无法读取：{STATE_PATH}。请先备份后再手动处理。")
