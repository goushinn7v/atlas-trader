"""Deterministic market-data replay and fail-closed quality checks."""
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Iterable

from atlas.models import Quote


@dataclass(frozen=True)
class MarketEvent:
    event_id: str
    sequence: int
    quote: Quote


class ReplayFeed:
    """Replay a supplied event list; it never opens a network connection."""
    def __init__(self, events: Iterable[MarketEvent], drop_sequences: set[int] | None = None):
        self.events = tuple(events)
        self.drop_sequences = set(drop_sequences or ())

    def __iter__(self):
        for event in self.events:
            if event.sequence not in self.drop_sequences:
                yield event


class MarketDataQualityGate:
    def __init__(self, max_age_seconds: float = 10.0):
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive.")
        self.max_age = timedelta(seconds=max_age_seconds)
        self.seen_ids: set[str] = set()
        self.last_sequence: int | None = None
        self.accepted_count = 0
        self.rejected_count = 0
        self.last_rejection: str | None = None
        self.connected = True
        self.resync_required = False

    def mark_disconnected(self) -> None:
        """Fail closed after a feed outage until an authoritative snapshot is applied."""
        self.connected = False
        self.resync_required = True
        self.last_rejection = "feed_disconnected"

    def mark_reconnected(self, snapshot_sequence: int) -> None:
        """Resume only from a trusted snapshot sequence supplied by the feed adapter."""
        if snapshot_sequence < 0:
            raise ValueError("snapshot_sequence must be non-negative.")
        self.connected = True
        self.resync_required = False
        self.last_sequence = snapshot_sequence
        self.seen_ids.clear()
        self.last_rejection = None

    def accept(self, event: MarketEvent, now: datetime | None = None) -> tuple[bool, str]:
        now = now or datetime.now(timezone.utc)
        if not self.connected or self.resync_required:
            self.rejected_count += 1
            self.last_rejection = "resync_required"
            return False, "resync_required"
        reason = None
        if not event.event_id:
            reason = "missing_event_id"
        elif event.sequence < 0:
            reason = "invalid_sequence"
        elif event.event_id in self.seen_ids:
            reason = "duplicate_event"
        elif self.last_sequence is not None and event.sequence <= self.last_sequence:
            reason = "out_of_order_event"
        elif self.last_sequence is not None and event.sequence > self.last_sequence + 1:
            reason = "sequence_gap"
        if reason:
            self.rejected_count += 1
            self.last_rejection = reason
            return False, reason
        timestamp = event.quote.timestamp
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            self.rejected_count += 1
            self.last_rejection = "timestamp_missing_timezone"
            return False, "timestamp_missing_timezone"
        age = now - timestamp
        if age > self.max_age:
            reason = "stale_quote"
        elif age < -self.max_age:
            reason = "future_quote"
        elif event.quote.bid > event.quote.ask:
            reason = "crossed_market"
        elif event.quote.last <= 0 or event.quote.bid <= 0 or event.quote.ask <= 0:
            reason = "invalid_price"
        if reason:
            self.rejected_count += 1
            self.last_rejection = reason
            return False, reason
        self.seen_ids.add(event.event_id)
        self.last_sequence = event.sequence
        self.accepted_count += 1
        self.last_rejection = None
        return True, "accepted"

    def snapshot(self) -> dict:
        return {
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "last_sequence": self.last_sequence,
            "last_rejection": self.last_rejection,
            "healthy": self.connected and not self.resync_required and self.last_rejection is None,
            "connected": self.connected,
            "resync_required": self.resync_required,
        }
