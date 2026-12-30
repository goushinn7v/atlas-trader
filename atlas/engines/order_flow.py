from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side

class OrderFlowEngine(SignalEngine):
    name = "order_flow"
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            spread = (q.ask - q.bid) / q.last
            if spread <= 0.001 and q.volume > 0:
                out.append(Signal(engine=self.name, asset=q.asset, side=Side.BUY, confidence=0.35, strength=0.35, rationale="Tight quoted spread and reported volume; preliminary liquidity signal.", metadata={"spread_pct": spread, "volume": q.volume, "limitation": "Not a true order-book imbalance."}))
        return out
