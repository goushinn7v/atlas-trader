"""Configurable lookback momentum signal engine."""
from dataclasses import dataclass
import math

from atlas.engines.base import SignalEngine
from atlas.models import Quote, Signal, Side


@dataclass(frozen=True)
class MomentumConfig:
    min_abs_return: float = 0.002
    full_strength_return: float = 0.05
    min_confidence: float = 0.4
    max_confidence: float = 0.9


class MomentumEngine(SignalEngine):
    name = "momentum"

    def __init__(self, config: MomentumConfig | None = None):
        self.config = config or MomentumConfig()
        if self.config.full_strength_return <= 0:
            raise ValueError("full_strength_return must be positive.")

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        out = []
        for q in quotes:
            # Prefer the longest available observed polling horizon; retain
            # compatibility with adapters that only provide the legacy field.
            lookbacks = q.metadata.get("return_lookbacks")
            selected_horizon = "legacy_return_lookback"
            raw = q.metadata.get("return_lookback")
            if isinstance(lookbacks, dict):
                for horizon in ("poll_10", "poll_5", "poll_1"):
                    if horizon in lookbacks:
                        raw = lookbacks[horizon]
                        selected_horizon = horizon
                        break
            if raw is None:
                continue
            try:
                change = float(raw)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(change) or abs(change) < self.config.min_abs_return:
                continue
            strength = min(abs(change) / self.config.full_strength_return, 1.0)
            confidence = min(self.config.max_confidence,
                             self.config.min_confidence + strength * (self.config.max_confidence - self.config.min_confidence))
            out.append(Signal(
                engine=self.name, asset=q.asset,
                side=Side.BUY if change > 0 else Side.SELL,
                confidence=confidence, strength=strength,
                rationale=f"Lookback return momentum: {change:.4%}.",
                metadata={"return_lookback": change, "return_horizon": selected_horizon,
                          "data_source": q.source, "is_live": q.is_live},
            ))
        return out
