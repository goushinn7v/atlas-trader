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

    def accept(self, event: MarketEvent, now: datetime | None = None) -> tuple[bool, str]:
        now = now or datetime.now(timezone.utc)
        if event.event_id in self.seen_ids:
            return False, "duplicate_event"
        if self.last_sequence is not None and event.sequence <= self.last_sequence:
            return False, "out_of_order_event"
        timestamp = event.quote.timestamp
        if timestamp.tzinfo is None:
            return False, "timestamp_missing_timezone"
        age = now - timestamp
        if age > self.max_age:
            return False, "stale_quote"
        if age < -self.max_age:
            return False, "future_quote"
        if event.quote.bid > event.quote.ask:
            return False, "crossed_market"
        self.seen_ids.add(event.event_id)
        self.last_sequence = event.sequence
        return True, "accepted"
