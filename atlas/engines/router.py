from collections import defaultdict
from atlas.models import Signal

class SignalRouter:
    def __init__(self, min_confidence: float = 0.55, min_engines: int = 2):
        self.min_confidence = min_confidence
        self.min_engines = min_engines
    def route(self, signals: list[Signal]) -> list[Signal]:
        groups = defaultdict(list)
        for s in signals: groups[(s.asset.asset_class, s.asset.symbol)].append(s)
        approved = []
        for items in groups.values():
            buys = [s for s in items if s.side.value == "buy"]
            sells = [s for s in items if s.side.value == "sell"]
            if buys and sells: continue
            chosen = buys or sells
            independent = {s.engine for s in chosen}
            score = sum(s.confidence * s.strength for s in chosen) / max(len(chosen), 1)
            if len(independent) >= self.min_engines and score >= self.min_confidence: approved.extend(chosen)
        return approved
