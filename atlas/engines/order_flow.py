"""Order-flow pressure signals from explicitly supplied normalized quote metadata."""
from dataclasses import dataclass
import math

from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side


@dataclass(frozen=True)
class OrderFlowConfig:
    max_spread_pct: float = 0.002
    min_volume: float = 0.0
    min_imbalance: float = 0.15
    min_confidence: float = 0.35


class OrderFlowEngine(SignalEngine):
    name = "order_flow"

    def __init__(self, config: OrderFlowConfig | None = None):
        self.config = config or OrderFlowConfig()

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            spread = (q.ask - q.bid) / q.last
            if not math.isfinite(spread) or spread < 0 or spread > self.config.max_spread_pct:
                continue
            if not math.isfinite(q.volume) or q.volume < self.config.min_volume:
                continue
            # Prefer true depth/trade-flow fields when an adapter supplies them.
            imbalance = q.metadata.get("orderbook_imbalance")
            source = "orderbook_imbalance"
            if imbalance is None:
                buy_volume = q.metadata.get("aggressive_buy_volume")
                sell_volume = q.metadata.get("aggressive_sell_volume")
                if buy_volume is None or sell_volume is None or float(buy_volume) + float(sell_volume) <= 0:
                    continue
                total = float(buy_volume) + float(sell_volume)
                imbalance = (float(buy_volume) - float(sell_volume)) / total
                source = "aggressive_trade_volume"
            try:
                imbalance = float(imbalance)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(imbalance) or not -1 <= imbalance <= 1:
                continue
            if abs(imbalance) < self.config.min_imbalance:
                continue
            strength = min(abs(imbalance), 1.0)
            confidence = min(0.95, self.config.min_confidence + strength * 0.5)
            out.append(Signal(
                engine=self.name, asset=q.asset,
                side=Side.BUY if imbalance > 0 else Side.SELL,
                confidence=confidence, strength=strength,
                rationale="Directional order-flow imbalance from supplied depth/trade-flow data.",
                metadata={"spread_pct": spread, "volume": q.volume,
                          "imbalance": imbalance, "imbalance_source": source,
                          "data_source": q.source, "is_live": q.is_live},
            ))
        return out
