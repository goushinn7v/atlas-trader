"""Unified paper-only orchestration for strategy, signals, risk and orders.

This module deliberately has no live broker adapter or credential support.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from atlas.engines.base import SignalEngine
from atlas.engines.router import SignalRouter
from atlas.models import OrderRequest, Quote, Signal
from atlas.orders import PaperOrderManager
from atlas.risk import RiskManager


class Strategy(Protocol):
    """A configurable strategy produces normalized signals from normalized quotes."""
    name: str

    def evaluate(self, quotes: list[Quote]) -> list[Signal]: ...


class StrategyRegistry:
    """Explicit strategy registry with enable/disable controls."""
    def __init__(self) -> None:
        self._strategies: dict[str, Strategy] = {}
        self._enabled: set[str] = set()

    def register(self, strategy: Strategy, *, enabled: bool = True) -> None:
        name = str(strategy.name).strip()
        if not name:
            raise ValueError("Strategy name cannot be empty.")
        if name in self._strategies:
            raise ValueError(f"Strategy already registered: {name}")
        self._strategies[name] = strategy
        if enabled:
            self._enabled.add(name)

    def enable(self, name: str) -> None:
        if name not in self._strategies:
            raise KeyError(f"Unknown strategy: {name}")
        self._enabled.add(name)

    def disable(self, name: str) -> None:
        if name not in self._strategies:
            raise KeyError(f"Unknown strategy: {name}")
        self._enabled.discard(name)

    def list_names(self) -> list[str]:
        return sorted(self._strategies)

    def evaluate(self, quotes: list[Quote]) -> list[Signal]:
        signals: list[Signal] = []
        for name in sorted(self._enabled):
            signals.extend(self._strategies[name].evaluate(quotes))
        return signals


@dataclass
class EngineConfig:
    default_quantity: float = 1.0
    auto_fill_paper_orders: bool = False

    def __post_init__(self) -> None:
        if self.default_quantity <= 0:
            raise ValueError("default_quantity must be positive.")


class PaperTradingEngine:
    """One paper-only path: quotes -> strategies -> router -> risk -> order ledger.

    Orders are submitted to the paper order manager. They are only filled when
    auto_fill_paper_orders is explicitly enabled; no live venue is reachable.
    """
    def __init__(
        self,
        order_manager: PaperOrderManager,
        risk_manager: RiskManager,
        router: SignalRouter | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        self.router = router or SignalRouter()
        self.config = config or EngineConfig()
        self.strategies = StrategyRegistry()
        self.signal_engines: dict[str, SignalEngine] = {}

    def register_signal_engine(self, engine: SignalEngine) -> None:
        name = str(engine.name).strip()
        if not name:
            raise ValueError("Signal engine name cannot be empty.")
        if name in self.signal_engines:
            raise ValueError(f"Signal engine already registered: {name}")
        self.signal_engines[name] = engine

    def unregister_signal_engine(self, name: str) -> None:
        if name not in self.signal_engines:
            raise KeyError(f"Unknown signal engine: {name}")
        del self.signal_engines[name]

    def process(self, quotes: list[Quote]) -> dict:
        if not quotes:
            raise ValueError("At least one quote is required.")
        # Fail closed before any strategy can turn malformed market data into an order.
        for quote in quotes:
            timestamp = quote.timestamp
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(f"Quote timestamp must be timezone-aware: {quote.asset.symbol}")
            if quote.bid > quote.ask:
                raise ValueError(f"Crossed market quote rejected: {quote.asset.symbol}")
        raw_signals: list[Signal] = []
        for name in sorted(self.signal_engines):
            raw_signals.extend(self.signal_engines[name].evaluate(quotes))
        raw_signals.extend(self.strategies.evaluate(quotes))
        routed = self.router.route(raw_signals)

        # Aggregate agreeing signals into one order per asset and side. Conflicts
        # are already vetoed by SignalRouter.
        grouped: dict[tuple[str, str, str], list[Signal]] = {}
        for signal in routed:
            key = (signal.asset.asset_class.value, signal.asset.symbol, signal.side.value)
            grouped.setdefault(key, []).append(signal)

        submitted, rejected, fills = [], [], []
        quote_by_asset = {
            (q.asset.asset_class.value, q.asset.symbol): q for q in quotes
        }
        for key, signals in sorted(grouped.items()):
            first = signals[0]
            quote = quote_by_asset.get((first.asset.asset_class.value, first.asset.symbol))
            if quote is None:
                rejected.append({"asset": first.asset.symbol, "reason": "No matching quote."})
                continue
            confidence = sum(s.confidence for s in signals) / len(signals)
            request = OrderRequest(
                asset=first.asset,
                side=first.side,
                quantity=self.config.default_quantity,
                reference_price=quote.last,
                signal_engine=",".join(sorted({s.engine for s in signals})),
                confidence=confidence,
            )
            approved, reason = self.risk_manager.approve(request, self.order_manager.broker.portfolio())
            if not approved:
                rejected.append({"asset": first.asset.symbol, "reason": reason})
                continue
            client_id = f"atlas-paper-{uuid4().hex}"
            order = self.order_manager.submit(request, client_id)
            submitted.append(order)
            if self.config.auto_fill_paper_orders:
                filled = self.order_manager.apply_fill(client_id, request.quantity, quote.last)
                fills.extend(filled.fills)

        return {
            "mode": "paper_only",
            "quotes_received": len(quotes),
            "signals": raw_signals,
            "routed_signals": routed,
            "submitted_orders": submitted,
            "rejected": rejected,
            "fills": fills,
            "portfolio": self.order_manager.broker.portfolio(),
            "reconciliation": self.order_manager.reconcile(),
        }
