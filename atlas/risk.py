from dataclasses import dataclass
from datetime import date
import math
from atlas.models import OrderRequest, Portfolio

@dataclass
class RiskConfig:
    max_trade_notional: float = 1000.0
    max_gross_exposure: float = 10000.0
    max_open_positions: int = 10
    min_confidence: float = 0.60
    max_daily_loss_pct: float = 0.02

class RiskManager:
    """Paper-trading risk controls with a daily mark-to-market loss circuit breaker."""
    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()
        self._session_day: date | None = None
        self._session_start_equity: float | None = None
        self._circuit_breaker_tripped = False

    @property
    def circuit_breaker_tripped(self) -> bool:
        return self._circuit_breaker_tripped

    def _refresh_session(self, portfolio: Portfolio, today: date | None = None) -> None:
        today = today or date.today()
        if self._session_day != today or self._session_start_equity is None:
            self._session_day = today
            self._session_start_equity = portfolio.equity
            self._circuit_breaker_tripped = False

    def approve(self, order: OrderRequest, portfolio: Portfolio, today: date | None = None) -> tuple[bool, str]:
        self._refresh_session(portfolio, today)
        start_equity = self._session_start_equity if self._session_start_equity is not None else portfolio.equity
        daily_loss = max(0.0, start_equity - portfolio.equity)
        loss_limit = max(0.0, start_equity * self.config.max_daily_loss_pct)
        if loss_limit > 0 and daily_loss >= loss_limit:
            self._circuit_breaker_tripped = True
        # Permit sells to reduce risk, but block new buys after the circuit breaker trips.
        if self._circuit_breaker_tripped and order.side.value == "buy":
            return False, "Daily loss circuit breaker is active; new buys are blocked."
        numeric_values = (order.quantity, order.reference_price, order.confidence, portfolio.cash, portfolio.equity)
        if not all(math.isfinite(float(value)) for value in numeric_values):
            return False, "Order or portfolio contains a non-finite numeric value."
        if order.quantity <= 0 or order.reference_price <= 0:
            return False, "Order quantity and reference price must be positive."
        notional = order.quantity * order.reference_price
        if order.confidence < self.config.min_confidence:
            return False, "Confidence below risk threshold."
        if notional > self.config.max_trade_notional:
            return False, "Trade exceeds max_trade_notional."
        gross = sum(abs(p.quantity * p.market_price) for p in portfolio.positions)
        if order.side.value == "sell":
            held = next((p for p in portfolio.positions
                         if p.asset.asset_class == order.asset.asset_class
                         and p.asset.symbol == order.asset.symbol), None)
            if held is None or order.quantity > held.quantity + 1e-12:
                return False, "Sell quantity exceeds the available position."
            projected_gross = gross - min(gross, order.quantity * held.market_price)
        else:
            projected_gross = gross + notional
        if projected_gross > self.config.max_gross_exposure:
            return False, "Trade would exceed max_gross_exposure."
        if order.side.value == "buy" and notional > portfolio.cash:
            return False, "Insufficient paper cash."
        if order.side.value == "buy" and len(portfolio.positions) >= self.config.max_open_positions:
            existing = any(p.asset.symbol == order.asset.symbol for p in portfolio.positions)
            if not existing:
                return False, "Maximum open positions reached."
        return True, "Approved for paper execution."
