from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side

class ArbitrageEngine(SignalEngine):
    name = "arbitrage"
    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        grouped = {}
        for q in quotes: grouped.setdefault((q.asset.asset_class, q.asset.symbol), []).append(q)
        out = []
        for group in grouped.values():
            if len(group) < 2: continue
            best_buy = min(group, key=lambda x: x.ask)
            best_sell = max(group, key=lambda x: x.bid)
            gross = (best_sell.bid - best_buy.ask) / best_buy.ask
            if gross > 0.002 and best_buy.asset.venue != best_sell.asset.venue:
                out.append(Signal(engine=self.name, asset=best_buy.asset, side=Side.BUY, confidence=0.25, strength=min(gross / 0.02, 1), rationale="Indicative cross-venue spread; not executable until fees, depth and latency are checked.", metadata={"buy_venue": best_buy.asset.venue, "sell_venue": best_sell.asset.venue, "gross_spread": gross, "requires_two_leg_execution": True}))
        return out
