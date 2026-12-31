"""Indicative cross-venue arbitrage detector with cost/depth gating."""
import math

from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side


class ArbitrageEngine(SignalEngine):
    name = "arbitrage"

    def __init__(self, min_net_edge: float = 0.002):
        if min_net_edge < 0:
            raise ValueError("min_net_edge cannot be negative.")
        self.min_net_edge = min_net_edge

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        grouped = {}
        for q in quotes:
            grouped.setdefault((q.asset.asset_class, q.asset.symbol), []).append(q)
        out = []
        for group in grouped.values():
            venues = {q.asset.venue for q in group}
            if len(venues) < 2:
                continue
            best_buy = min(group, key=lambda q: q.ask)
            best_sell = max(group, key=lambda q: q.bid)
            if best_buy.asset.venue == best_sell.asset.venue:
                continue
            gross = (best_sell.bid - best_buy.ask) / best_buy.ask
            # An executable indication must explicitly include fees, slippage,
            # depth and both-leg readiness from the adapter.
            costs = best_buy.metadata.get("estimated_total_cost_pct")
            depth_ok = best_buy.metadata.get("depth_sufficient") is True and best_sell.metadata.get("depth_sufficient") is True
            two_leg_ok = best_buy.metadata.get("two_leg_executable") is True and best_sell.metadata.get("two_leg_executable") is True
            try:
                costs = float(costs)
            except (TypeError, ValueError):
                continue
            net = gross - costs
            if not math.isfinite(net) or not depth_ok or not two_leg_ok or net < self.min_net_edge:
                continue
            out.append(Signal(
                engine=self.name, asset=best_buy.asset, side=Side.BUY,
                confidence=0.65, strength=min(net / 0.02, 1.0),
                rationale="Cross-venue net edge passed adapter-provided cost, depth and two-leg readiness gates; execution remains paper-only.",
                metadata={"buy_venue": best_buy.asset.venue,
                          "sell_venue": best_sell.asset.venue,
                          "gross_spread": gross, "estimated_total_cost_pct": costs,
                          "net_edge": net, "two_leg_execution_required": True,
                          "data_source": best_buy.source if hasattr(best_buy, "source") else best_buy.source},
            ))
        return out
