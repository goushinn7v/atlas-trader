"""Consensus router for independent, actionable signal sources."""
from collections import defaultdict
import math

from atlas.models import Signal


class SignalRouter:
    def __init__(self, min_confidence: float = 0.55, min_engines: int = 2):
        if not 0 <= min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1.")
        if min_engines < 1:
            raise ValueError("min_engines must be at least one.")
        self.min_confidence = min_confidence
        self.min_engines = min_engines

    def route(self, signals: list[Signal]) -> list[Signal]:
        groups = defaultdict(list)
        for signal in signals:
            if signal.metadata.get("actionable", True) is False:
                continue
            if not math.isfinite(signal.confidence) or not math.isfinite(signal.strength):
                continue
            groups[(signal.asset.asset_class, signal.asset.symbol)].append(signal)
        approved = []
        for items in groups.values():
            # A duplicate engine must not count as independent corroboration.
            by_engine = {}
            for signal in items:
                by_engine.setdefault(signal.engine, signal)
            items = list(by_engine.values())
            buys = [s for s in items if s.side.value == "buy"]
            sells = [s for s in items if s.side.value == "sell"]
            if buys and sells:
                continue
            chosen = buys or sells
            if len(chosen) < self.min_engines:
                continue
            score = sum(s.confidence * s.strength for s in chosen) / len(chosen)
            if score >= self.min_confidence:
                approved.extend(chosen)
        return approved
