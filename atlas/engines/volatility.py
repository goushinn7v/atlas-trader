from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side

class VolatilityEngine(SignalEngine):
    name = "volatility"
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            vol = q.metadata.get("realized_volatility")
            if vol is None: continue
            vol = float(vol)
            if vol >= 0.03:
                out.append(Signal(engine=self.name, asset=q.asset, side=Side.BUY, confidence=0.3, strength=min(vol / 0.1, 1), rationale="Elevated realized volatility flagged for review, not a directional forecast.", metadata={"realized_volatility": vol}))
        return out
