import json
from atlas.models import Asset, AssetClass, Side, OrderRequest
from atlas.paper_broker import PaperBroker
from atlas.paper_state import load_state, save_state


def test_paper_state_round_trip_and_run_lock(tmp_path, monkeypatch):
    state_file = tmp_path / "paper.json"
    monkeypatch.setattr("atlas.paper_state.STATE_PATH", state_file)
    # Keep this filesystem round-trip test isolated from any real cloud secrets.
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    asset = Asset(symbol="PERSIST", asset_class=AssetClass.STOCK, venue="paper")
    order = OrderRequest(asset=asset, side=Side.BUY, quantity=2,
                         reference_price=100, signal_engine="test", confidence=0.9)
    fill = broker.execute(order, idempotency_key="one-run")
    save_state(broker, True)

    restored, run_done = load_state(lambda **kw: PaperBroker(**kw))
    assert run_done is True
    assert restored.cash == 9800
    assert restored.positions["stock:PERSIST"].quantity == 2
    assert len(restored.fills) == 1
    try:
        restored.execute(order, idempotency_key="one-run")
    except ValueError as exc:
        assert "Duplicate order" in str(exc)
    else:
        raise AssertionError("persisted idempotency key did not block duplicate")

    save_state(PaperBroker(starting_cash=10000), False)
    reset_broker, reset_done = load_state(lambda **kw: PaperBroker(**kw))
    assert reset_done is False
    assert reset_broker.cash == 10000
    assert not reset_broker.positions
    assert not reset_broker.fills



def test_order_lifecycle_persists_with_paper_account(tmp_path, monkeypatch):
    from atlas.orders import OrderStatus, PaperOrderManager

    state_file = tmp_path / "paper-orders.json"
    monkeypatch.setattr("atlas.paper_state.STATE_PATH", state_file)
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    asset = Asset(symbol="ORDERSTATE", asset_class=AssetClass.STOCK, venue="paper")
    request = OrderRequest(asset=asset, side=Side.BUY, quantity=5,
                           reference_price=100, signal_engine="test", confidence=0.9)
    manager.submit(request, "persisted-order")
    manager.apply_fill("persisted-order", 2)
    save_state(broker, False)

    restored, _ = load_state(lambda **kw: PaperBroker(**kw))
    restored_manager = restored._paper_order_manager
    order = restored_manager.get("persisted-order")
    assert order.status == OrderStatus.PARTIALLY_FILLED
    assert order.filled_quantity == 2
    assert order.remaining_quantity == 3
    assert len(order.fills) == 1
    assert [event["event_type"] for event in order.audit_events] == ["submitted", "fill_applied"]
    assert restored.cash == 9800



def test_order_retry_after_restart_returns_existing_order_without_duplicate_fill(tmp_path, monkeypatch):
    from atlas.orders import PaperOrderManager, OrderStatus

    monkeypatch.setattr("atlas.paper_state.STATE_PATH", tmp_path / "restart.json")
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    asset = Asset(symbol="RESTART", asset_class=AssetClass.STOCK, venue="paper")
    request = OrderRequest(asset=asset, side=Side.BUY, quantity=2,
                           reference_price=100, signal_engine="test", confidence=0.9)
    manager.submit(request, "restart-order")
    manager.apply_fill("restart-order", 1)
    save_state(broker, False)

    restored, _ = load_state(lambda **kw: PaperBroker(**kw))
    restored_manager = restored._paper_order_manager
    same = restored_manager.submit(request, "restart-order")
    assert same.status == OrderStatus.PARTIALLY_FILLED
    assert same.filled_quantity == 1
    assert [event["event_type"] for event in same.audit_events] == ["submitted", "fill_applied"]
    assert len(restored.fills) == 1
    assert restored.cash == 9900


def test_restore_rejects_non_finite_account_cash(tmp_path, monkeypatch):
    state_file = tmp_path / "invalid-cash.json"
    monkeypatch.setattr("atlas.paper_state.STATE_PATH", state_file)
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    save_state(PaperBroker(starting_cash=10000), False)
    payload = json.loads(state_file.read_text(encoding="utf-8"))
    payload["cash"] = float("nan")
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    import pytest
    with pytest.raises(RuntimeError, match="cash is not finite"):
        load_state(lambda **kw: PaperBroker(**kw))


def test_restore_rejects_order_and_broker_fill_ledger_mismatch(tmp_path, monkeypatch):
    from atlas.orders import PaperOrderManager

    state_file = tmp_path / "invalid-ledger.json"
    monkeypatch.setattr("atlas.paper_state.STATE_PATH", state_file)
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    request = OrderRequest(
        asset=Asset(symbol="LEDGER", asset_class=AssetClass.STOCK, venue="paper"),
        side=Side.BUY, quantity=2, reference_price=100,
        signal_engine="test", confidence=0.9,
    )
    manager.submit(request, "ledger-order")
    manager.apply_fill("ledger-order", 1)
    save_state(broker, False)

    payload = json.loads(state_file.read_text(encoding="utf-8"))
    payload["orders"][0]["fills"] = []
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    import pytest
    with pytest.raises(RuntimeError, match="do not reconcile"):
        load_state(lambda **kw: PaperBroker(**kw))


def test_restore_rejects_position_key_mismatch(tmp_path, monkeypatch):
    state_file = tmp_path / "invalid-position.json"
    monkeypatch.setattr("atlas.paper_state.STATE_PATH", state_file)
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    request = OrderRequest(
        asset=Asset(symbol="POSITION", asset_class=AssetClass.STOCK, venue="paper"),
        side=Side.BUY, quantity=1, reference_price=100,
        signal_engine="test", confidence=0.9,
    )
    broker.execute(request)
    save_state(broker, False)

    payload = json.loads(state_file.read_text(encoding="utf-8"))
    payload["positions"]["wrong-key"] = payload["positions"].pop("stock:POSITION")
    state_file.write_text(json.dumps(payload), encoding="utf-8")

    import pytest
    with pytest.raises(RuntimeError, match="position key mismatch"):
        load_state(lambda **kw: PaperBroker(**kw))


def test_account_integrity_report_passes_for_consistent_paper_account():
    from atlas.paper_state import account_integrity_report
    from atlas.orders import PaperOrderManager

    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    manager = PaperOrderManager(broker)
    request = OrderRequest(
        asset=Asset(symbol="REPORT", asset_class=AssetClass.STOCK, venue="paper"),
        side=Side.BUY, quantity=1, reference_price=100,
        signal_engine="test", confidence=0.9,
    )
    manager.submit(request, "report-order")
    manager.apply_fill("report-order", 1)
    report = account_integrity_report(broker)
    assert report["passed"] is True
    assert all(check["passed"] for check in report["checks"])


def test_account_integrity_report_blocks_inconsistent_account():
    from atlas.paper_state import account_integrity_report

    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    broker.cash = float("inf")
    report = account_integrity_report(broker)
    assert report["passed"] is False
    assert report["checks"][0]["passed"] is False


def test_account_integrity_report_supports_stale_manager_without_reconcile():
    from atlas.paper_state import account_integrity_report

    class LegacyManager:
        def list_orders(self):
            return []

    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)
    broker._paper_order_manager = LegacyManager()
    report = account_integrity_report(broker)
    assert report["passed"] is True
    assert report["checks"][1]["passed"] is True


def test_compatible_paper_state_versions_match_when_content_is_identical():
    from atlas.paper_state import _states_match_ignoring_compatible_version

    remote = {
        "version": 2, "cash": 9500.0, "realized_pnl": 0.0,
        "positions": {"stock:ABC": {"quantity": 5}},
        "fills": [{"order_id": "fill-1", "quantity": 5}],
        "idempotency_keys": {}, "demo_run_completed": True, "orders": [],
        "slippage_bps": 0.0, "fee_rate": 0.0,
    }
    current = {**remote, "version": 3}
    assert _states_match_ignoring_compatible_version(remote, current) is True


def test_compatible_paper_state_versions_do_not_hide_account_content_changes():
    from atlas.paper_state import _states_match_ignoring_compatible_version

    remote = {"version": 2, "cash": 9500.0, "positions": {}, "fills": []}
    current = {**remote, "version": 3, "cash": 9400.0}
    assert _states_match_ignoring_compatible_version(remote, current) is False


def test_unknown_paper_state_versions_do_not_match():
    from atlas.paper_state import _states_match_ignoring_compatible_version

    assert _states_match_ignoring_compatible_version({"version": 4}, {"version": 3}) is False


def test_legacy_v2_snapshot_missing_v3_default_fields_matches_current_v3():
    from atlas.paper_state import _states_match_ignoring_compatible_version

    remote_v2 = {
        "version": 2, "cash": 9500.0, "slippage_bps": 0.0, "fee_rate": 0.0,
        "realized_pnl": 0.0, "positions": {}, "fills": [],
    }
    current_v3 = {
        **remote_v2, "version": 3, "idempotency_keys": {},
        "orders": [], "demo_run_completed": False,
    }
    assert _states_match_ignoring_compatible_version(remote_v2, current_v3) is True


def test_legacy_v2_snapshot_still_detects_real_cash_difference():
    from atlas.paper_state import _states_match_ignoring_compatible_version

    remote_v2 = {
        "version": 2, "cash": 9500.0, "slippage_bps": 0.0, "fee_rate": 0.0,
        "realized_pnl": 0.0, "positions": {}, "fills": [],
    }
    current_v3 = {
        **remote_v2, "version": 3, "cash": 9400.0,
        "idempotency_keys": {}, "orders": [], "demo_run_completed": False,
    }
    assert _states_match_ignoring_compatible_version(remote_v2, current_v3) is False


def test_equity_history_persists_and_records_only_account_changes(tmp_path, monkeypatch):
    from atlas.models import Asset, AssetClass, Side, OrderRequest
    from atlas.paper_state import _record_equity_snapshot

    monkeypatch.setattr("atlas.paper_state.STATE_PATH", tmp_path / "equity-history.json")
    monkeypatch.setattr("atlas.paper_state._supabase_config", lambda: ("", ""))
    broker = PaperBroker(starting_cash=10000, slippage_bps=0, fee_rate=0)

    save_state(broker, False)
    assert len(broker._equity_history) == 1
    save_state(broker, False)
    assert len(broker._equity_history) == 1

    request = OrderRequest(
        asset=Asset(symbol="EQUITY", asset_class=AssetClass.STOCK, venue="paper"),
        side=Side.BUY, quantity=2, reference_price=100,
        signal_engine="test", confidence=0.9,
    )
    broker.execute(request)
    save_state(broker, False)
    assert len(broker._equity_history) == 2
    assert broker._equity_history[-1]["cash"] == 9800
    assert broker._equity_history[-1]["equity"] == 10000

    restored, _ = load_state(lambda **kw: PaperBroker(**kw))
    assert restored._equity_history == broker._equity_history
