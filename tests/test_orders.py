import pytest

from atlas.models import Asset, AssetClass, OrderRequest, Side
from atlas.orders import OrderStatus, PaperOrderManager
from atlas.paper_broker import PaperBroker


def make_request(quantity=5):
    return OrderRequest(
        asset=Asset(symbol="TEST", asset_class=AssetClass.STOCK, venue="paper"),
        side=Side.BUY, quantity=quantity, reference_price=100,
        signal_engine="test", confidence=0.95,
    )


def test_submit_is_idempotent_and_rejects_conflicting_reuse():
    manager = PaperOrderManager(PaperBroker(slippage_bps=0, fee_rate=0))
    first = manager.submit(make_request(), "client-1")
    assert manager.submit(make_request(), "client-1") is first
    with pytest.raises(ValueError, match="different order"):
        manager.submit(make_request(quantity=4), "client-1")
    assert len(manager.list_orders()) == 1


def test_partial_fill_then_filled_tracks_weighted_average_and_remaining():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    order = manager.submit(make_request(), "client-2")
    assert order.status == OrderStatus.SUBMITTED
    manager.apply_fill("client-2", 2, 100)
    assert order.status == OrderStatus.PARTIALLY_FILLED
    assert order.filled_quantity == 2
    assert order.remaining_quantity == 3
    manager.apply_fill("client-2", 3, 110)
    assert order.status == OrderStatus.FILLED
    assert order.filled_quantity == 5
    assert order.remaining_quantity == 0
    assert order.average_fill_price == pytest.approx(106)
    assert len(broker.fills) == 2


def test_invalid_fill_and_terminal_transition_are_blocked():
    manager = PaperOrderManager(PaperBroker())
    order = manager.submit(make_request(), "client-3")
    with pytest.raises(ValueError, match="no greater"):
        manager.apply_fill("client-3", 6)
    manager.apply_fill("client-3", 5)
    assert order.status == OrderStatus.FILLED
    with pytest.raises(ValueError, match="Cannot fill"):
        manager.apply_fill("client-3", 1)
    with pytest.raises(ValueError, match="Cannot cancel"):
        manager.request_cancel("client-3")


def test_cancel_requires_pending_confirmation_and_preserves_partial_fill():
    manager = PaperOrderManager(PaperBroker(slippage_bps=0, fee_rate=0))
    order = manager.submit(make_request(), "client-4")
    manager.apply_fill("client-4", 1)
    manager.request_cancel("client-4")
    assert order.status == OrderStatus.CANCEL_PENDING
    assert order.remaining_quantity == 4
    manager.confirm_cancel("client-4")
    assert order.status == OrderStatus.CANCELLED
    with pytest.raises(ValueError, match="awaiting cancellation"):
        manager.confirm_cancel("client-4")


def test_reject_expire_and_unknown_order():
    manager = PaperOrderManager(PaperBroker())
    manager.submit(make_request(), "reject-me")
    rejected = manager.reject("reject-me", "paper risk check failed")
    assert rejected.status == OrderStatus.REJECTED
    assert rejected.reject_reason == "paper risk check failed"
    manager.submit(make_request(), "expire-me")
    assert manager.expire("expire-me").status == OrderStatus.EXPIRED
    with pytest.raises(KeyError, match="Unknown"):
        manager.get("missing")



def test_every_order_transition_invokes_persistence_callback():
    events = []
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker, on_change=lambda changed: events.append(
        (len(changed.fills), changed.cash)
    ))
    manager.submit(make_request(), "auto-save")
    manager.apply_fill("auto-save", 1)
    manager.request_cancel("auto-save")
    manager.confirm_cancel("auto-save")
    assert len(events) == 4
    assert events[0][0] == 0
    assert events[1][0] == 1


def test_failed_persistence_rolls_back_order_and_broker():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker, on_change=lambda _: (_ for _ in ()).throw(
        OSError("storage unavailable")
    ))
    with pytest.raises(RuntimeError, match="已回滚"):
        manager.submit(make_request(), "not-saved")
    assert manager.list_orders() == []
    assert broker.cash == 10000
    assert broker.fills == []



def test_order_audit_events_record_each_lifecycle_transition():
    manager = PaperOrderManager(PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0))
    order = manager.submit(make_request(), "audit-order")
    assert [event["event_type"] for event in order.audit_events] == ["submitted"]

    manager.apply_fill("audit-order", 2, 100)
    manager.request_cancel("audit-order")
    manager.confirm_cancel("audit-order")

    events = order.audit_events
    assert [event["event_type"] for event in events] == [
        "submitted", "fill_applied", "cancel_requested", "cancel_confirmed"
    ]
    assert events[1]["details"]["quantity"] == 2
    assert events[1]["details"]["price"] == 100
    assert all(event["event_id"] and event["timestamp"] for event in events)
    assert all(event["status"] for event in events)


def test_reconcile_matches_order_fills_to_broker_ledger_read_only():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    manager.submit(make_request(), "reconcile-ok")
    manager.apply_fill("reconcile-ok", 2, 100)
    before = (broker.cash, len(broker.fills), manager.get("reconcile-ok").filled_quantity)
    report = manager.reconcile()
    after = (broker.cash, len(broker.fills), manager.get("reconcile-ok").filled_quantity)
    assert report["matches"] is True
    assert report["orders_checked"] == 1
    assert report["broker_fills_checked"] == 1
    assert report["issues"] == []
    assert before == after


def test_reconcile_reports_unmatched_broker_fill():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    broker.execute(make_request(quantity=1), idempotency_key="orphan-fill")
    report = manager.reconcile()
    assert report["matches"] is False
    assert report["issues"][0]["code"] == "unmatched_broker_fill"


def test_reconcile_accepts_legacy_synthetic_demo_fills_separately():
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    broker.execute(make_request(quantity=1), idempotency_key="demo:legacy:stock:TEST:buy")
    before = (broker.cash, len(broker.fills))
    report = manager.reconcile()
    after = (broker.cash, len(broker.fills))
    assert report["matches"] is True
    assert report["legacy_demo_fills"] == 1
    assert report["issues"] == []
    assert before == after
