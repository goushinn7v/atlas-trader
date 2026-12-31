"""Paper-account persistence.

Supabase is the durable backend. Local JSON is only a best-effort fallback on
Streamlit Community Cloud and must never be presented as durable storage.
Configure ATLAS_SUPABASE_URL and ATLAS_SUPABASE_SERVICE_ROLE_KEY in Streamlit
Secrets, and create the table described in README.md.
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st

STATE_PATH = Path(os.environ.get("ATLAS_PAPER_STATE_PATH", "/tmp/atlas_trader_paper_state.json"))
ACCOUNT_ID = "default"
TIMEOUT = 15


def _secrets():
    try:
        return st.secrets
    except Exception:
        return {}


def _supabase_config():
    secrets = _secrets()
    url = str(secrets.get("ATLAS_SUPABASE_URL", os.environ.get("ATLAS_SUPABASE_URL", ""))).strip().rstrip("/")
    # Accept either the project root URL or a URL accidentally saved with /rest/v1.
    # REST paths are appended by this module, so keeping that suffix would create
    # /rest/v1/rest/v1/... and Supabase responds with "Invalid path specified".
    if url.lower().endswith("/rest/v1"):
        url = url[:-len("/rest/v1")].rstrip("/")
    key = str(secrets.get("ATLAS_SUPABASE_SERVICE_ROLE_KEY", os.environ.get("ATLAS_SUPABASE_SERVICE_ROLE_KEY", ""))).strip()
    return url, key


def storage_status():
    url, key = _supabase_config()
    if url and key:
        return {"durable": True, "backend": "Supabase", "message": "已检测到 Supabase 配置；实际读写仍需通过连接测试确认。"}
    return {"durable": False, "backend": "临时本地文件", "message": "尚未配置 Supabase；当前仅使用云端临时文件，容器重启/重新部署可能丢失账户。请先配置数据库后再把此账户用于长期模拟记录。"}


def _headers(key):
    return {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates,return=minimal"}


def _remote_load():
    url, key = _supabase_config()
    if not (url and key):
        return None
    response = requests.get(
        f"{url}/rest/v1/atlas_paper_state",
        params={"account_id": f"eq.{ACCOUNT_ID}", "select": "state", "limit": "1"},
        headers=_headers(key), timeout=TIMEOUT,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        # Surface a safe diagnostic without exposing request headers or secrets.
        detail = ""
        try:
            body = response.json()
            detail = str(body.get("message") or body.get("hint") or body.get("code") or "")
        except Exception:
            detail = ""
        detail = " ".join(detail.split())[:240]
        raise RuntimeError(
            f"Supabase 读取失败（HTTP {response.status_code}）"
            + (f"：{detail}" if detail else "。请检查 Project URL、Secret key 和 atlas_paper_state 表。")
        ) from exc
    rows = response.json()
    return rows[0]["state"] if rows else None



def _state_diff_summary(remote, current):
    """Return bounded, non-secret field-level diagnostics for a read-only snapshot diff."""
    differences = []
    for field in ("version", "cash", "slippage_bps", "fee_rate", "realized_pnl", "demo_run_completed"):
        if (remote or {}).get(field) != (current or {}).get(field):
            differences.append({
                "area": "账户参数",
                "field": field,
                "cloud": str((remote or {}).get(field))[:100],
                "current": str((current or {}).get(field))[:100],
            })

    for field, area in (("positions", "持仓"), ("idempotency_keys", "幂等记录")):
        left, right = (remote or {}).get(field, {}), (current or {}).get(field, {})
        if left != right:
            differences.append({
                "area": area,
                "field": "内容或键值不同",
                "cloud": f"{len(left)} 项",
                "current": f"{len(right)} 项",
            })

    def keyed(items, key):
        return {str(item.get(key)): item for item in (items or [])}
    remote_fills = keyed((remote or {}).get("fills", []), "order_id")
    current_fills = keyed((current or {}).get("fills", []), "order_id")
    if remote_fills.keys() != current_fills.keys():
        differences.append({
            "area": "成交",
            "field": "成交编号集合",
            "cloud": f"{len(remote_fills)} 笔",
            "current": f"{len(current_fills)} 笔",
        })
    else:
        changed = sum(remote_fills[k] != current_fills[k] for k in remote_fills)
        if changed:
            differences.append({
                "area": "成交",
                "field": "成交字段不同",
                "cloud": f"{changed} 笔存在差异",
                "current": "按成交编号逐笔比较",
            })

    remote_orders = (remote or {}).get("orders", [])
    current_orders = (current or {}).get("orders", [])
    if remote_orders != current_orders:
        differences.append({
            "area": "订单账本",
            "field": "订单状态或审计事件不同",
            "cloud": f"{len(remote_orders)} 项",
            "current": f"{len(current_orders)} 项",
        })
    if isinstance(remote, dict) and isinstance(current, dict):
        known = {"version", "cash", "slippage_bps", "fee_rate", "realized_pnl", "demo_run_completed", "positions", "idempotency_keys", "fills", "orders"}
        for field in sorted((set(remote) | set(current)) - known):
            if remote.get(field) != current.get(field):
                differences.append({
                    "area": "其他字段", "field": field,
                    "cloud": f"{type(remote.get(field)).__name__}（存在）" if field in remote else "缺失",
                    "current": f"{type(current.get(field)).__name__}（存在）" if field in current else "缺失",
                })
    return differences


def _normalize_snapshot_for_compare(payload):
    """Normalize supported paper snapshot versions without changing stored data."""
    normalized = dict(payload)
    version = normalized.get("version")
    if version not in (1, 2, 3):
        return None
    # Fields introduced by later schema versions have safe empty/default values.
    normalized.setdefault("idempotency_keys", {})
    normalized.setdefault("orders", [])
    normalized.setdefault("demo_run_completed", False)
    normalized.setdefault("equity_history", [])
    normalized.pop("version", None)
    return normalized


def _states_match_ignoring_compatible_version(remote, current):
    """Compare account content while allowing supported v1-v3 schema-version drift."""
    if not isinstance(remote, dict) or not isinstance(current, dict):
        return False
    remote_content = _normalize_snapshot_for_compare(remote)
    current_content = _normalize_snapshot_for_compare(current)
    return remote_content is not None and current_content is not None and remote_content == current_content


def verify_account_state(broker, demo_run_completed: bool):
    """Read-only comparison of the live paper account with its Supabase snapshot."""
    url, key = _supabase_config()
    if not (url and key):
        raise RuntimeError("未检测到 Supabase URL 或 Secret key。")
    response = requests.get(
        f"{url}/rest/v1/atlas_paper_state",
        params={"account_id": f"eq.{ACCOUNT_ID}", "select": "state,updated_at", "limit": "1"},
        headers=_headers(key), timeout=TIMEOUT,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = ""
        try:
            body = response.json()
            detail = str(body.get("message") or body.get("hint") or body.get("code") or "")
        except Exception:
            pass
        detail = " ".join(detail.split())[:240]
        raise RuntimeError(f"模拟账户云端读取失败（HTTP {response.status_code}）" + (f"：{detail}" if detail else "")) from exc
    rows = response.json()
    if not rows:
        return {"exists": False, "matches": False, "updated_at": None}
    remote = rows[0].get("state")
    current = _serialize(broker, demo_run_completed)
    return {
        "exists": True,
        "matches": _states_match_ignoring_compatible_version(remote, current),
        "schema_version_differs": (remote or {}).get("version") != current.get("version"),
        "remote_version": (remote or {}).get("version"),
        "current_version": current.get("version"),
        "updated_at": rows[0].get("updated_at"),
        "remote_positions": len((remote or {}).get("positions", {})),
        "remote_fills": len((remote or {}).get("fills", [])),
        "differences": _state_diff_summary(remote, current),
    }


def _remote_save(payload):
    url, key = _supabase_config()
    if not (url and key):
        return False
    response = requests.post(
        f"{url}/rest/v1/atlas_paper_state?on_conflict=account_id",
        json={"account_id": ACCOUNT_ID, "state": payload},
        headers=_headers(key), timeout=TIMEOUT,
    )
    response.raise_for_status()
    return True



def healthcheck():
    """Verify Supabase write/read/delete using an isolated health-check row."""
    import uuid

    url, key = _supabase_config()
    if not (url and key):
        raise RuntimeError("未检测到 Supabase URL 或 Secret key。")

    test_id = "__healthcheck__"
    token = uuid.uuid4().hex
    endpoint = f"{url}/rest/v1/atlas_paper_state"
    headers = _headers(key)
    test_state = {"healthcheck_token": token, "purpose": "connection_test"}
    try:
        write = requests.post(
            f"{endpoint}?on_conflict=account_id",
            json={"account_id": test_id, "state": test_state},
            headers=headers, timeout=TIMEOUT,
        )
        write.raise_for_status()
        read = requests.get(
            endpoint,
            params={"account_id": f"eq.{test_id}", "select": "state", "limit": "1"},
            headers=headers, timeout=TIMEOUT,
        )
        read.raise_for_status()
        rows = read.json()
        if not rows or rows[0].get("state", {}).get("healthcheck_token") != token:
            raise RuntimeError("云端写入已返回成功，但读取校验内容不一致。")
        return True
    except requests.HTTPError as exc:
        response = exc.response
        detail = ""
        if response is not None:
            try:
                body = response.json()
                detail = str(body.get("message") or body.get("hint") or body.get("code") or "")
            except Exception:
                pass
        detail = " ".join(detail.split())[:240]
        status = response.status_code if response is not None else "未知"
        raise RuntimeError(f"Supabase 自检失败（HTTP {status}）" + (f"：{detail}" if detail else "")) from exc
    finally:
        try:
            requests.delete(
                endpoint,
                params={"account_id": f"eq.{test_id}"},
                headers={**headers, "Prefer": "return=minimal"},
                timeout=TIMEOUT,
            ).raise_for_status()
        except Exception:
            pass


def _serialize(broker, demo_run_completed):
    return {
        "version": 3,
        "cash": broker.cash,
        "slippage_bps": broker.slippage_bps,
        "fee_rate": broker.fee_rate,
        "realized_pnl": broker.realized_pnl,
        "positions": {k: v.model_dump(mode="json") for k, v in broker.positions.items()},
        "fills": [f.model_dump(mode="json") for f in broker.fills],
        "idempotency_keys": {k: v.order_id for k, v in getattr(broker, "_idempotency_keys", {}).items()},
        "demo_run_completed": bool(demo_run_completed),
        "orders": getattr(getattr(broker, "_paper_order_manager", None), "export_state", lambda: [])(),
        "equity_history": list(getattr(broker, "_equity_history", [])),
    }




def account_integrity_report(broker, demo_run_completed: bool = False):
    """Return a read-only pre-operation integrity report for the paper account."""
    checks = []
    account_diagnostics = []
    try:
        _validate_restored_account(broker, _serialize(broker, demo_run_completed))
        checks.append({"check": "账户数值与持仓", "passed": True, "detail": "现金、参数和持仓字段有效。"})
    except Exception as exc:
        checks.append({"check": "账户数值与持仓", "passed": False, "detail": str(exc)})
        account_diagnostics.append({"area": "账户校验", "detail": str(exc)})

    manager = getattr(broker, "_paper_order_manager", None)
    if manager is not None:
        # Do not call a potentially stale manager.reconcile method: Streamlit
        # hot reload can retain an instance whose class method predates this fix.
        reconciliation = _reconcile_paper_ledger_readonly(broker)

        checks.append({
            "check": "订单与成交账本",
            "passed": reconciliation["matches"],
            "detail": "订单成交与模拟券商账本一致。" if reconciliation["matches"]
                      else "发现不一致：" + ", ".join(sorted({i["code"] for i in reconciliation["issues"]})),
        })
        # Read-only metadata for diagnosing orphaned fills; never expose secrets.
        for issue in reconciliation.get("issues", []):
            item = {"area": "订单与成交账本", "code": issue.get("code", "unknown")}
            if issue.get("fill_id"):
                item["fill_id"] = issue["fill_id"]
            if issue.get("client_order_id"):
                item["client_order_id"] = issue["client_order_id"]
            account_diagnostics.append(item)
        if not reconciliation["matches"]:
            unmatched_ids = {
                issue.get("fill_id") for issue in reconciliation.get("issues", [])
                if issue.get("code") == "unmatched_broker_fill" and issue.get("fill_id")
            }
            for fill in broker.fills:
                if fill.order_id in unmatched_ids:
                    account_diagnostics.append({
                        "area": "未匹配成交详情",
                        "fill_id": fill.order_id,
                        "symbol": fill.asset.symbol,
                        "venue": getattr(fill.asset, "venue", "unknown"),
                        "asset_class": fill.asset.asset_class.value,
                        "side": fill.side.value,
                        "quantity": fill.quantity,
                        "price": fill.price,
                        "fee": fill.fee,
                        "mode": getattr(fill, "mode", "unknown"),
                    })
    else:
        checks.append({"check": "订单与成交账本", "passed": True, "detail": "尚无订单管理器，暂无订单需要核对。"})

    return {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "diagnostics": account_diagnostics,
    }

def export_state(broker, demo_run_completed: bool) -> str:
    """Return a portable JSON backup of the current paper account."""
    from datetime import datetime, timezone

    document = {
        "format": "atlas-trader-paper-backup",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "state": _serialize(broker, demo_run_completed),
    }
    return json.dumps(document, ensure_ascii=False, indent=2)


def _reconcile_paper_ledger_readonly(broker):
    """Version-independent read-only reconciliation for Streamlit hot reloads."""
    manager = getattr(broker, "_paper_order_manager", None)
    if manager is None:
        return {"matches": True, "issues": []}
    broker_fills = list(broker.fills)
    broker_by_id = {fill.order_id: fill for fill in broker_fills}
    issues = []
    if len(broker_by_id) != len(broker_fills):
        issues.append({"code": "duplicate_broker_fill_id"})
    referenced = {}
    try:
        orders = manager.list_orders()
        for order in orders:
            total_qty = 0.0
            notional = 0.0
            for fill in order.fills:
                fill_id = fill.order_id
                if fill_id in referenced:
                    issues.append({"code": "fill_referenced_by_multiple_orders", "fill_id": fill_id})
                referenced[fill_id] = order.client_order_id
                broker_fill = broker_by_id.get(fill_id)
                if broker_fill is None:
                    issues.append({"code": "order_fill_missing_from_broker",
                                   "client_order_id": order.client_order_id, "fill_id": fill_id})
                elif broker_fill.model_dump(mode="json") != fill.model_dump(mode="json"):
                    issues.append({"code": "order_broker_fill_mismatch",
                                   "client_order_id": order.client_order_id, "fill_id": fill_id})
                total_qty += fill.quantity
                notional += fill.quantity * fill.price
            if abs(total_qty - order.filled_quantity) > 1e-9:
                issues.append({"code": "filled_quantity_mismatch",
                               "client_order_id": order.client_order_id})
            if (total_qty > 0 and order.average_fill_price is not None
                    and abs(notional / total_qty - order.average_fill_price) > 1e-8):
                issues.append({"code": "average_fill_price_mismatch",
                               "client_order_id": order.client_order_id})
            if order.status.value == "filled" and order.remaining_quantity > 1e-9:
                issues.append({"code": "filled_order_has_remaining_quantity",
                               "client_order_id": order.client_order_id})
            if order.filled_quantity > 0 and order.status.value in {
                "created", "submitted", "rejected", "expired"
            }:
                issues.append({"code": "filled_order_status_inconsistent",
                               "client_order_id": order.client_order_id})
    except Exception as exc:
        return {"matches": False, "issues": [
            {"code": f"readonly_reconcile_unavailable:{type(exc).__name__}"}
        ]}
    # Only explicitly marked synthetic demo fills are exempt from managed-order
    # matching. Every other unreferenced broker fill remains a hard failure.
    demo_fill_ids = {
        fill.order_id for fill in broker_fills
        if getattr(fill.asset, "venue", None) == "demo"
        or fill.asset.symbol in {"DEMO_STOCK", "DEMO_COIN"}
    }
    demo_fill_ids.update(
        fill.order_id for key, fill in getattr(broker, "_idempotency_keys", {}).items()
        if isinstance(key, str) and key.startswith("demo:")
    )
    for fill_id in broker_by_id:
        if fill_id not in referenced and fill_id not in demo_fill_ids:
            issues.append({"code": "unmatched_broker_fill", "fill_id": fill_id})
    return {"matches": not issues, "issues": issues,
            "legacy_demo_fills": len(demo_fill_ids)}


def _validate_restored_account(broker, payload):
    """Fail closed when a restored paper account contains inconsistent ledgers."""
    import math

    numeric_values = {
        "cash": broker.cash,
        "realized_pnl": broker.realized_pnl,
        "slippage_bps": broker.slippage_bps,
        "fee_rate": broker.fee_rate,
    }
    for name, value in numeric_values.items():
        if not math.isfinite(value):
            raise ValueError(f"Persisted account field {name} is not finite.")
    if broker.cash < -1e-9 or broker.slippage_bps < 0 or broker.fee_rate < 0:
        raise ValueError("Persisted account cash or execution costs are invalid.")

    for key, position in broker.positions.items():
        expected_key = f"{position.asset.asset_class.value}:{position.asset.symbol}"
        if key != expected_key:
            raise ValueError(f"Persisted position key mismatch: {key}.")
        values = (position.quantity, position.average_price, position.market_price)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Persisted position {key} contains non-finite values.")
        if position.quantity <= 0 or position.average_price <= 0 or position.market_price <= 0:
            raise ValueError(f"Persisted position {key} contains non-positive values.")

    fill_ids = [fill.order_id for fill in broker.fills]
    if any(not fill_id for fill_id in fill_ids) or len(fill_ids) != len(set(fill_ids)):
        raise ValueError("Persisted broker fills contain missing or duplicate IDs.")
    for fill in broker.fills:
        if not all(math.isfinite(value) for value in (fill.quantity, fill.price, fill.fee)):
            raise ValueError("Persisted broker fill contains non-finite values.")
        if fill.quantity <= 0 or fill.price <= 0 or fill.fee < 0:
            raise ValueError("Persisted broker fill contains invalid quantity, price, or fee.")

    for idempotency_key, fill in broker._idempotency_keys.items():
        if not idempotency_key or fill.order_id not in set(fill_ids):
            raise ValueError("Persisted idempotency key references a missing fill.")

    report = _reconcile_paper_ledger_readonly(broker)
    if not report["matches"]:
        codes = sorted({issue["code"] for issue in report["issues"]})
        raise ValueError("Persisted order/fill ledgers do not reconcile: " + ", ".join(codes))


def _restore(payload, broker_factory):
    # Import models lazily to avoid package initialization cycles in cloud reloads.
    from atlas.models import Fill, Position
    if payload.get("version") not in (1, 2, 3):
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
        k: fills_by_id[v] for k, v in payload.get("idempotency_keys", {}).items() if v in fills_by_id
    }
    if payload.get("orders"):
        from atlas.orders import PaperOrderManager
        manager = PaperOrderManager(broker)
        manager.restore_state(payload["orders"])
    history = payload.get("equity_history", [])
    if not isinstance(history, list):
        raise ValueError("Invalid equity history")
    broker._equity_history = history
    _validate_restored_account(broker, payload)
    return broker, bool(payload.get("demo_run_completed", False))


def _record_equity_snapshot(broker):
    """Append a real paper-account valuation only when account state changes."""
    from datetime import datetime, timezone
    portfolio = broker.portfolio()
    history = list(getattr(broker, "_equity_history", []))
    snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cash": float(portfolio.cash),
        "equity": float(portfolio.equity),
        "realized_pnl": float(portfolio.realized_pnl),
        "unrealized_pnl": float(portfolio.unrealized_pnl),
        "positions": len(portfolio.positions),
        "fills": len(broker.fills),
    }
    if not history or any(
        history[-1].get(key) != snapshot[key]
        for key in ("cash", "equity", "realized_pnl", "unrealized_pnl", "positions", "fills")
    ):
        history.append(snapshot)
        broker._equity_history = history[-5000:]


def save_state(broker, demo_run_completed: bool) -> None:
    _record_equity_snapshot(broker)
    payload = _serialize(broker, demo_run_completed)
    if _remote_save(payload):
        return
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = STATE_PATH.with_suffix(STATE_PATH.suffix + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    temp.replace(STATE_PATH)


def load_state(broker_factory):
    try:
        payload = _remote_load()
        if payload is not None:
            return _restore(payload, broker_factory)
        # If remote storage is configured but empty, migrate the current local
        # snapshot first when available; never overwrite it with a fresh account.
        if storage_status()["durable"]:
            if STATE_PATH.exists():
                payload = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                broker, completed = _restore(payload, broker_factory)
            else:
                broker, completed = broker_factory(), False
            save_state(broker, completed)
            return broker, completed
        if not STATE_PATH.exists():
            return broker_factory(), False
        payload = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return _restore(payload, broker_factory)
    except Exception as exc:
        raise RuntimeError(f"模拟账户读取/保存失败，已停止加载以避免覆盖数据：{exc}") from exc
