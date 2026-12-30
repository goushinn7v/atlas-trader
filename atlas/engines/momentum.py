from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side

class MomentumEngine(SignalEngine):
    name = "momentum"
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            change = q.metadata.get("return_lookback")
            if change is None: continue
            side = Side.BUY if change > 0 else Side.SELL
            magnitude = min(abs(float(change)) / 0.05, 1.0)
            out.append(Signal(engine=self.name, asset=q.asset, side=side, confidence=min(0.9, 0.4 + magnitude * 0.5), strength=magnitude, rationale=f"Lookback return supplied by adapter: {change:.2%}."))
        return out
