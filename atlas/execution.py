"""Paper-only execution coordinator with idempotent cycles and health snapshots.

This layer schedules explicit cycles supplied by the caller; it does not create
background jobs, connect to brokers, or submit live orders.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from threading import RLock

from atlas.core import PaperTradingEngine


class PaperExecutionCoordinator:
    """Coordinate deterministic paper cycles and expose read-only monitoring."""

    def __init__(self, engine: PaperTradingEngine) -> None:
        self.engine = engine
        self._lock = RLock()
        self._cycles: dict[str, dict] = {}
        self._events: list[dict] = []
        self._last_cycle_at: str | None = None

    def run_cycle(self, cycle_id: str, quotes: list) -> dict:
        """Run one paper cycle; repeated IDs return the original result."""
        if not isinstance(cycle_id, str) or not cycle_id.strip():
            raise ValueError("cycle_id is required.")
        with self._lock:
            if cycle_id in self._cycles:
                return deepcopy(self._cycles[cycle_id])

            result = self.engine.process(quotes)
            if result.get("mode") != "paper_only":
                raise RuntimeError("Execution coordinator only accepts paper-only engines.")
            reconciliation = result.get("reconciliation") or {}
            if reconciliation.get("matches") is not True:
                raise RuntimeError("Paper order and fill ledgers failed reconciliation.")

            timestamp = datetime.now(timezone.utc).isoformat()
            summary = {
                "cycle_id": cycle_id,
                "timestamp": timestamp,
                "mode": "paper_only",
                "quotes_received": result["quotes_received"],
                "signals_count": len(result["signals"]),
                "routed_signals_count": len(result["routed_signals"]),
                "submitted_count": len(result["submitted_orders"]),
                "rejected_count": len(result["rejected"]),
                "fills_count": len(result["fills"]),
                "portfolio": result["portfolio"],
                "reconciliation": reconciliation,
                "status": "healthy",
            }
            self._cycles[cycle_id] = deepcopy(summary)
            self._last_cycle_at = timestamp
            self._events.append({
                "event": "cycle_completed",
                "cycle_id": cycle_id,
                "timestamp": timestamp,
                "status": "healthy",
            })
            return deepcopy(summary)

    def monitor(self) -> dict:
        """Return a read-only health and ledger summary."""
        with self._lock:
            reconciliation = self.engine.order_manager.reconcile()
            portfolio = self.engine.order_manager.broker.portfolio()
            healthy = reconciliation.get("matches") is True
            return {
                "mode": "paper_only",
                "status": "healthy" if healthy else "degraded",
                "cycles_completed": len(self._cycles),
                "last_cycle_at": self._last_cycle_at,
                "orders_total": len(self.engine.order_manager.list_orders()),
                "fills_total": len(self.engine.order_manager.broker.fills),
                "portfolio": portfolio,
                "reconciliation": reconciliation,
                "events": deepcopy(self._events),
            }
