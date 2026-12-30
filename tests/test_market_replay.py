from datetime import datetime, timezone, timedelta

from atlas.models import Asset, AssetClass, Quote
from atlas.market_replay import MarketDataQualityGate, MarketEvent, ReplayFeed


def make_event(event_id, sequence, timestamp):
    quote = Quote(
        asset=Asset(symbol="REPLAY", asset_class=AssetClass.STOCK, venue="test"),
        bid=99, ask=101, last=100, timestamp=timestamp, source="replay",
    )
    return MarketEvent(event_id=event_id, sequence=sequence, quote=quote)


def test_replay_feed_can_simulate_market_data_outage():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    events = [make_event(f"e{i}", i, now) for i in range(1, 5)]
    assert [e.sequence for e in ReplayFeed(events, drop_sequences={2, 3})] == [1, 4]


def test_quality_gate_rejects_duplicate_and_out_of_order_events():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate()
    first = make_event("same", 10, now)
    assert gate.accept(first, now) == (True, "accepted")
    assert gate.accept(first, now) == (False, "duplicate_event")
    assert gate.accept(make_event("older", 9, now), now) == (False, "out_of_order_event")


def test_quality_gate_rejects_stale_future_and_naive_timestamps():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate(max_age_seconds=5)
    assert gate.accept(make_event("stale", 1, now - timedelta(seconds=6)), now)[1] == "stale_quote"
    assert gate.accept(make_event("future", 2, now + timedelta(seconds=6)), now)[1] == "future_quote"
    assert gate.accept(make_event("naive", 3, datetime(2026, 1, 1)), now)[1] == "timestamp_missing_timezone"


def test_quality_gate_rejects_crossed_market_without_consuming_sequence():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate()
    event = make_event("crossed", 1, now)
    event.quote.bid = 102
    assert gate.accept(event, now) == (False, "crossed_market")
    assert gate.accept(make_event("valid", 1, now), now) == (True, "accepted")



def test_quality_gate_detects_sequence_gap_and_reports_metrics():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate()
    assert gate.accept(make_event("first", 7, now), now) == (True, "accepted")
    assert gate.accept(make_event("third", 9, now), now) == (False, "sequence_gap")
    snapshot = gate.snapshot()
    assert snapshot["accepted_count"] == 1
    assert snapshot["rejected_count"] == 1
    assert snapshot["last_sequence"] == 7
    assert snapshot["last_rejection"] == "sequence_gap"
    assert snapshot["healthy"] is False
    assert gate.accept(make_event("second", 8, now), now) == (True, "accepted")
    assert gate.snapshot()["healthy"] is True


def test_quality_gate_rejects_missing_id_and_negative_sequence():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate()
    assert gate.accept(make_event("", 1, now), now) == (False, "missing_event_id")
    assert gate.accept(make_event("negative", -1, now), now) == (False, "invalid_sequence")


def test_reconnect_requires_snapshot_resync_before_accepting_quotes():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    gate = MarketDataQualityGate()
    assert gate.accept(make_event("first", 10, now), now) == (True, "accepted")
    gate.mark_disconnected()
    assert gate.accept(make_event("during-outage", 11, now), now) == (False, "resync_required")
    assert gate.snapshot()["healthy"] is False
    gate.mark_reconnected(snapshot_sequence=20)
    assert gate.accept(make_event("resumed", 21, now), now) == (True, "accepted")
    assert gate.snapshot()["healthy"] is True


def test_reconnect_rejects_invalid_snapshot_sequence():
    import pytest
    gate = MarketDataQualityGate()
    with pytest.raises(ValueError, match="non-negative"):
        gate.mark_reconnected(-1)
