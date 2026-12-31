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

    def diagnose(self, signals: list[Signal]) -> list[dict]:
        """Explain why each asset group did or did not pass consensus routing."""
        groups = defaultdict(list)
        ignored = 0
        for signal in signals:
            if signal.metadata.get("actionable", True) is False:
                ignored += 1
                continue
            if not math.isfinite(signal.confidence) or not math.isfinite(signal.strength):
                ignored += 1
                continue
            groups[(signal.asset.asset_class.value, signal.asset.symbol)].append(signal)
        diagnostics = []
        for (asset_class, symbol), group in groups.items():
            by_engine = {}
            for signal in group:
                by_engine.setdefault(signal.engine, signal)
            unique = list(by_engine.values())
            buys = [s for s in unique if s.side.value == "buy"]
            sells = [s for s in unique if s.side.value == "sell"]
            if buys and sells:
                chosen, side, score, reason = unique, "mixed", None, "direction_conflict"
            else:
                chosen = buys or sells
                side = "buy" if buys else "sell" if sells else "none"
                score = (sum(s.confidence * s.strength for s in chosen) / len(chosen)) if chosen else None
                if len(chosen) < self.min_engines:
                    reason = "insufficient_independent_engines"
                elif score < self.min_confidence:
                    reason = "consensus_score_below_threshold"
                else:
                    reason = "approved"
            diagnostics.append({
                "asset_class": asset_class, "symbol": symbol, "side": side,
                "engines": sorted({s.engine for s in chosen}),
                "engine_count": len({s.engine for s in chosen}), "score": score,
                "required_engines": self.min_engines,
                "required_score": self.min_confidence, "reason": reason,
            })
        if ignored:
            diagnostics.append({
                "asset_class": None, "symbol": None, "side": None, "engines": [],
                "engine_count": 0, "score": None, "required_engines": self.min_engines,
                "required_score": self.min_confidence,
                "reason": "ignored_non_actionable_or_non_finite_signals",
                "ignored_count": ignored,
            })
        return diagnostics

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
