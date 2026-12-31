"""Large-flow/whale event signal engine with strict adapter-field validation."""
import math

from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side


class WhaleFlowEngine(SignalEngine):
    name = "whale_flow"

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            event = q.metadata.get("large_flow_event")
            if not isinstance(event, dict) or event.get("verified") is not True:
                continue
            direction = event.get("direction")
            if direction not in {"buy", "sell"}:
                continue
            try:
                confidence = float(event.get("confidence", 0.4))
                notional_score = float(event.get("notional_score", 0.5))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(confidence) or not math.isfinite(notional_score):
                continue
            if not 0 <= confidence <= 1 or not 0 <= notional_score <= 1:
                continue
            if not event.get("source") or not event.get("event_id"):
                continue
            out.append(Signal(
                engine=self.name, asset=q.asset,
                side=Side.BUY if direction == "buy" else Side.SELL,
                confidence=min(confidence, 0.8), strength=notional_score,
                rationale="Verified large-flow event supplied by the configured data adapter.",
                metadata={"event_id": str(event["event_id"]),
                          "event_source": str(event["source"]),
                          "event": event, "data_source": q.source,
                          "is_live": q.is_live},
            ))
        return out
