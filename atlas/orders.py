"""Deterministic paper-order lifecycle manager; never routes live orders."""
from dataclasses import dataclass, field
from copy import deepcopy
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from uuid import uuid4

from atlas.models import Fill, OrderRequest
from atlas.paper_broker import PaperBroker


def _now() -> datetime:
    return datetime.now(timezone.utc)


class OrderStatus(str, Enum):
    CREATED = "created"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCEL_PENDING = "cancel_pending"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


TERMINAL_STATUSES = {OrderStatus.FILLED, OrderStatus.CANCELLED,
                     OrderStatus.REJECTED, OrderStatus.EXPIRED}


@dataclass
class PaperOrder:
    client_order_id: str
    request: OrderRequest
    status: OrderStatus = OrderStatus.CREATED
    broker_order_id: str | None = None
    created_at: datetime = field(default_factory=_now)
    updated_at: datetime = field(default_factory=_now)
    filled_quantity: float = 0.0
    average_fill_price: float | None = None
    reject_reason: str | None = None
    fills: list[Fill] = field(default_factory=list)
    audit_events: list[dict] = field(default_factory=list)

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.request.quantity - self.filled_quantity)


class PaperOrderManager:
    """In-memory order state machine backed exclusively by PaperBroker."""
    def __init__(self, broker: PaperBroker, on_change=None):
        self.broker = broker
        self._on_change = on_change
        self._orders: dict[str, PaperOrder] = {}
        self._lock = RLock()
        broker._paper_order_manager = self

    def _commit(self, client_order_id: str, mutation):
        """Apply one state transition and persist it; roll back memory on failure."""
        order_refs_before = dict(self._orders)
        orders_before = deepcopy(self._orders)
        broker_before = {
            "cash": self.broker.cash,
            "positions": deepcopy(self.broker.positions),
            "realized_pnl": self.broker.realized_pnl,
            "fills": deepcopy(self.broker.fills),
            "idempotency_keys": deepcopy(self.broker._idempotency_keys),
        }
        def rollback():
            restored_orders = {}
            for key, original in order_refs_before.items():
                snapshot = orders_before[key]
                original.__dict__.clear()
                original.__dict__.update(deepcopy(snapshot.__dict__))
                restored_orders[key] = original
            self._orders = restored_orders
            self.broker.cash = broker_before["cash"]
            self.broker.positions = broker_before["positions"]
            self.broker.realized_pnl = broker_before["realized_pnl"]
            self.broker.fills = broker_before["fills"]
            self.broker._idempotency_keys = broker_before["idempotency_keys"]

        try:
            order = mutation()
        except Exception:
            rollback()
            raise
        try:
            if self._on_change is not None:
                self._on_change(self.broker)
        except Exception as exc:
            rollback()
            raise RuntimeError(
                f"订单 {client_order_id} 状态变更未能可靠存档，已回滚本次内存变更。"
            ) from exc
        return order

    def _record_event(self, order: PaperOrder, event_type: str, details: dict | None = None) -> None:
        order.audit_events.append({
            "event_id": str(uuid4()),
            "event_type": event_type,
            "status": order.status.value,
            "timestamp": order.updated_at.isoformat(),
            "details": details or {},
        })

    def submit(self, request: OrderRequest, client_order_id: str) -> PaperOrder:
        if not client_order_id or not client_order_id.strip():
            raise ValueError("client_order_id is required.")
        with self._lock:
            existing = self._orders.get(client_order_id)
            if existing:
                if existing.request.model_dump() != request.model_dump():
                    raise ValueError("client_order_id already exists for a different order.")
                return existing
            def mutation():
                order = PaperOrder(client_order_id=client_order_id, request=request,
                                   broker_order_id=f"paper-{uuid4()}")
                order.status = OrderStatus.SUBMITTED
                order.updated_at = _now()
                self._record_event(order, "submitted", {"quantity": request.quantity, "reference_price": request.reference_price})
                self._orders[client_order_id] = order
                return order
            return self._commit(client_order_id, mutation)

    def apply_fill(self, client_order_id: str, quantity: float,
                   price: float | None = None) -> PaperOrder:
        with self._lock:
            def mutation():
                order = self._get(client_order_id)
                if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
                    raise ValueError(f"Cannot fill order in {order.status.value} state.")
                if quantity <= 0 or quantity > order.remaining_quantity + 1e-12:
                    raise ValueError("Fill quantity must be positive and no greater than remaining quantity.")
                req = order.request
                fill_request = req.model_copy(update={
                    "quantity": quantity,
                    "reference_price": price if price is not None else req.reference_price,
                })
                fill = self.broker.execute(
                    fill_request,
                    idempotency_key=f"paper-order:{client_order_id}:fill:{len(order.fills) + 1}",
                )
                old_notional = (order.average_fill_price or 0.0) * order.filled_quantity
                order.filled_quantity += fill.quantity
                order.average_fill_price = (old_notional + fill.quantity * fill.price) / order.filled_quantity
                order.fills.append(fill)
                order.status = (OrderStatus.FILLED if order.remaining_quantity <= 1e-12
                                else OrderStatus.PARTIALLY_FILLED)
                order.updated_at = _now()
                self._record_event(order, "fill_applied", {"quantity": fill.quantity, "price": fill.price, "fill_id": fill.order_id})
                return order

            return self._commit(client_order_id, mutation)
    def request_cancel(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            def mutation():
                order = self._get(client_order_id)
                if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
                    raise ValueError(f"Cannot cancel order in {order.status.value} state.")
                order.status = OrderStatus.CANCEL_PENDING
                order.updated_at = _now()
                self._record_event(order, "cancel_requested")
                return order

            return self._commit(client_order_id, mutation)
    def confirm_cancel(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            def mutation():
                order = self._get(client_order_id)
                if order.status != OrderStatus.CANCEL_PENDING:
                    raise ValueError("Order is not awaiting cancellation.")
                order.status = OrderStatus.CANCELLED
                order.updated_at = _now()
                self._record_event(order, "cancel_confirmed")
                return order

            return self._commit(client_order_id, mutation)
    def reject(self, client_order_id: str, reason: str) -> PaperOrder:
        with self._lock:
            def mutation():
                order = self._get(client_order_id)
                if order.status != OrderStatus.SUBMITTED:
                    raise ValueError(f"Cannot reject order in {order.status.value} state.")
                order.status = OrderStatus.REJECTED
                order.reject_reason = reason.strip() or "Rejected by paper simulator."
                order.updated_at = _now()
                self._record_event(order, "rejected", {"reason": order.reject_reason})
                return order

            return self._commit(client_order_id, mutation)
    def expire(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            def mutation():
                order = self._get(client_order_id)
                if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
                    raise ValueError(f"Cannot expire order in {order.status.value} state.")
                order.status = OrderStatus.EXPIRED
                order.updated_at = _now()
                self._record_event(order, "expired")
                return order

            return self._commit(client_order_id, mutation)
    def get(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            return self._get(client_order_id)

    def list_orders(self) -> list[PaperOrder]:
        with self._lock:
            return list(self._orders.values())

    def export_state(self) -> list[dict]:
        with self._lock:
            return [{
                "client_order_id": o.client_order_id,
                "request": o.request.model_dump(mode="json"),
                "status": o.status.value,
                "broker_order_id": o.broker_order_id,
                "created_at": o.created_at.isoformat(),
                "updated_at": o.updated_at.isoformat(),
                "filled_quantity": o.filled_quantity,
                "average_fill_price": o.average_fill_price,
                "reject_reason": o.reject_reason,
                "fills": [f.model_dump(mode="json") for f in o.fills],
                "audit_events": deepcopy(o.audit_events),
            } for o in self._orders.values()]

    def restore_state(self, rows: list[dict]) -> None:
        from datetime import datetime
        from atlas.models import Fill
        with self._lock:
            restored = {}
            for row in rows:
                order = PaperOrder(
                    client_order_id=row["client_order_id"],
                    request=OrderRequest.model_validate(row["request"]),
                    status=OrderStatus(row["status"]),
                    broker_order_id=row.get("broker_order_id"),
                    created_at=datetime.fromisoformat(row["created_at"]),
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                    filled_quantity=float(row.get("filled_quantity", 0)),
                    average_fill_price=row.get("average_fill_price"),
                    reject_reason=row.get("reject_reason"),
                    fills=[Fill.model_validate(f) for f in row.get("fills", [])],
                    audit_events=deepcopy(row.get("audit_events", [])),
                )
                if order.filled_quantity < 0 or order.remaining_quantity < -1e-12:
                    raise ValueError("Persisted order quantities are invalid.")
                restored[order.client_order_id] = order
            self._orders = restored

    def reconcile(self) -> dict:
        """Read-only reconciliation of order fills against the broker fill ledger."""
        with self._lock:
            broker_fills = list(self.broker.fills)
            broker_by_id = {fill.order_id: fill for fill in broker_fills}
            issues: list[dict] = []
            if len(broker_by_id) != len(broker_fills):
                issues.append({"code": "duplicate_broker_fill_id"})
            referenced: dict[str, str] = {}
            for order in self._orders.values():
                total_qty = 0.0
                notional = 0.0
                for fill in order.fills:
                    fill_id = fill.order_id
                    if fill_id in referenced:
                        issues.append({"code": "fill_referenced_by_multiple_orders", "fill_id": fill_id})
                    referenced[fill_id] = order.client_order_id
                    broker_fill = broker_by_id.get(fill_id)
                    if broker_fill is None:
                        issues.append({"code": "order_fill_missing_from_broker", "client_order_id": order.client_order_id, "fill_id": fill_id})
                    elif broker_fill.model_dump(mode="json") != fill.model_dump(mode="json"):
                        issues.append({"code": "order_broker_fill_mismatch", "client_order_id": order.client_order_id, "fill_id": fill_id})
                    total_qty += fill.quantity
                    notional += fill.quantity * fill.price
                if abs(total_qty - order.filled_quantity) > 1e-9:
                    issues.append({"code": "filled_quantity_mismatch", "client_order_id": order.client_order_id})
                if total_qty > 0 and order.average_fill_price is not None and abs(notional / total_qty - order.average_fill_price) > 1e-8:
                    issues.append({"code": "average_fill_price_mismatch", "client_order_id": order.client_order_id})
                if order.status == OrderStatus.FILLED and order.remaining_quantity > 1e-9:
                    issues.append({"code": "filled_order_has_remaining_quantity", "client_order_id": order.client_order_id})
                if order.filled_quantity > 0 and order.status in {OrderStatus.CREATED, OrderStatus.SUBMITTED, OrderStatus.REJECTED, OrderStatus.EXPIRED}:
                    issues.append({"code": "filled_order_status_inconsistent", "client_order_id": order.client_order_id})
            # Legacy synthetic demo runs execute directly through PaperBroker
            # and use stable "demo:" idempotency keys rather than managed orders.
            # Treat those fills as a separately identifiable demo ledger, not as
            # corrupt/orphaned order fills. All other unreferenced fills still fail.
            # The demo runner uses two fixed synthetic instruments. Some
            # older persisted snapshots may have lost the venue field/defaulted
            # it to "unknown"; identify only these exact demo symbols as legacy.
            demo_fill_ids = {
                fill.order_id
                for fill in broker_fills
                if (
                    getattr(fill.asset, "venue", None) == "demo"
                    or fill.asset.symbol in {"DEMO_STOCK", "DEMO_COIN"}
                )
            }
            demo_fill_ids.update(
                fill.order_id
                for key, fill in self.broker._idempotency_keys.items()
                if isinstance(key, str) and key.startswith("demo:")
            )
            for fill_id in broker_by_id:
                if fill_id not in referenced and fill_id not in demo_fill_ids:
                    issues.append({"code": "unmatched_broker_fill", "fill_id": fill_id})
            return {"matches": not issues, "orders_checked": len(self._orders),
                    "broker_fills_checked": len(broker_fills),
                    "legacy_demo_fills": len(demo_fill_ids), "issues": issues}

    def _get(self, client_order_id: str) -> PaperOrder:
        try:
            return self._orders[client_order_id]
        except KeyError:
            raise KeyError(f"Unknown client_order_id: {client_order_id}") from None
