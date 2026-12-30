"""Deterministic paper-order lifecycle manager; never routes live orders."""
from dataclasses import dataclass, field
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

    @property
    def remaining_quantity(self) -> float:
        return max(0.0, self.request.quantity - self.filled_quantity)


class PaperOrderManager:
    """In-memory order state machine backed exclusively by PaperBroker."""
    def __init__(self, broker: PaperBroker):
        self.broker = broker
        self._orders: dict[str, PaperOrder] = {}
        self._lock = RLock()

    def submit(self, request: OrderRequest, client_order_id: str) -> PaperOrder:
        if not client_order_id or not client_order_id.strip():
            raise ValueError("client_order_id is required.")
        with self._lock:
            existing = self._orders.get(client_order_id)
            if existing:
                if existing.request.model_dump() != request.model_dump():
                    raise ValueError("client_order_id already exists for a different order.")
                return existing
            order = PaperOrder(client_order_id=client_order_id, request=request,
                               broker_order_id=f"paper-{uuid4()}")
            order.status = OrderStatus.SUBMITTED
            order.updated_at = _now()
            self._orders[client_order_id] = order
            return order

    def apply_fill(self, client_order_id: str, quantity: float,
                   price: float | None = None) -> PaperOrder:
        with self._lock:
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
            return order

    def request_cancel(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            order = self._get(client_order_id)
            if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
                raise ValueError(f"Cannot cancel order in {order.status.value} state.")
            order.status = OrderStatus.CANCEL_PENDING
            order.updated_at = _now()
            return order

    def confirm_cancel(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            order = self._get(client_order_id)
            if order.status != OrderStatus.CANCEL_PENDING:
                raise ValueError("Order is not awaiting cancellation.")
            order.status = OrderStatus.CANCELLED
            order.updated_at = _now()
            return order

    def reject(self, client_order_id: str, reason: str) -> PaperOrder:
        with self._lock:
            order = self._get(client_order_id)
            if order.status != OrderStatus.SUBMITTED:
                raise ValueError(f"Cannot reject order in {order.status.value} state.")
            order.status = OrderStatus.REJECTED
            order.reject_reason = reason.strip() or "Rejected by paper simulator."
            order.updated_at = _now()
            return order

    def expire(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            order = self._get(client_order_id)
            if order.status not in {OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED}:
                raise ValueError(f"Cannot expire order in {order.status.value} state.")
            order.status = OrderStatus.EXPIRED
            order.updated_at = _now()
            return order

    def get(self, client_order_id: str) -> PaperOrder:
        with self._lock:
            return self._get(client_order_id)

    def list_orders(self) -> list[PaperOrder]:
        with self._lock:
            return list(self._orders.values())

    def _get(self, client_order_id: str) -> PaperOrder:
        try:
            return self._orders[client_order_id]
        except KeyError:
            raise KeyError(f"Unknown client_order_id: {client_order_id}") from None
