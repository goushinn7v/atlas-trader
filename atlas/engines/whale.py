from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side

class WhaleFlowEngine(SignalEngine):
    name = "whale_flow"
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            event = q.metadata.get("large_flow_event")
            if not event: continue
            side = Side.BUY if event.get("direction") == "buy" else Side.SELL
            out.append(Signal(engine=self.name, asset=q.asset, side=side, confidence=min(float(event.get("confidence", 0.4)), 0.7), strength=min(float(event.get("notional_score", 0.5)), 1), rationale="Large-flow event supplied by a trusted data adapter; requires source validation.", metadata={"event": event}))
        return out
