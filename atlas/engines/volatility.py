"""Volatility regime detector; never invents a directional trade."""
from dataclasses import dataclass
import math

from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side


@dataclass(frozen=True)
class VolatilityConfig:
    elevated_threshold: float = 0.03
    extreme_threshold: float = 0.08
    directional_breakout_required: bool = True


class VolatilityEngine(SignalEngine):
    name = "volatility"

    def __init__(self, config: VolatilityConfig | None = None):
        self.config = config or VolatilityConfig()

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            raw = q.metadata.get("realized_volatility")
            if raw is None:
                continue
            try:
                vol = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(vol) or vol < self.config.elevated_threshold:
                continue
            direction = q.metadata.get("volatility_breakout_direction")
            if self.config.directional_breakout_required and direction not in {"buy", "sell"}:
                # Volatility is a regime/risk observation, not a buy/sell forecast.
                continue
            side = Side.BUY if direction == "buy" else Side.SELL
            strength = min(vol / self.config.extreme_threshold, 1.0)
            out.append(Signal(
                engine=self.name, asset=q.asset, side=side,
                confidence=min(0.75, 0.35 + strength * 0.4),
                strength=strength,
                rationale="Elevated volatility with an explicit adapter-supplied breakout direction.",
                metadata={"realized_volatility": vol, "breakout_direction": direction,
                          "data_source": q.source, "is_live": q.is_live},
            ))
        return out
