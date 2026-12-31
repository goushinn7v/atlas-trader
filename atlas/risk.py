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
    max_position_pct: float = 0.25
    stop_loss_pct: float = 0.05
    max_drawdown_pct: float = 0.10

    def __post_init__(self) -> None:
        if self.max_trade_notional <= 0 or self.max_gross_exposure <= 0:
            raise ValueError("Notional and gross exposure limits must be positive.")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions must be at least 1.")
        for name in ("min_confidence", "max_daily_loss_pct", "max_position_pct", "stop_loss_pct", "max_drawdown_pct"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")

class RiskManager:
    """Paper-trading risk controls with a daily mark-to-market loss circuit breaker."""
    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()
        self._session_day: date | None = None
        self._session_start_equity: float | None = None
        self._circuit_breaker_tripped = False
        self._peak_equity: float | None = None
        self._max_drawdown_tripped = False

    @property
    def circuit_breaker_tripped(self) -> bool:
        return self._circuit_breaker_tripped

    @property
    def max_drawdown_tripped(self) -> bool:
        return self._max_drawdown_tripped

    def stop_loss_breaches(self, portfolio: Portfolio) -> list[dict]:
        """Return protective-exit alerts; never submits or executes an order."""
        threshold = self.config.stop_loss_pct
        breaches = []
        for position in portfolio.positions:
            if position.average_price <= 0 or position.quantity <= 0:
                continue
            loss_pct = (position.average_price - position.market_price) / position.average_price
            if loss_pct >= threshold:
                breaches.append({
                    "symbol": position.asset.symbol,
                    "asset_class": position.asset.asset_class.value,
                    "loss_pct": loss_pct,
                    "threshold_pct": threshold,
                    "quantity": position.quantity,
                })
        return breaches

    def update_portfolio_state(self, portfolio: Portfolio, today: date | None = None) -> dict:
        """Update mark-to-market circuit breakers without requiring an order."""
        self._refresh_session(portfolio, today)
        start_equity = self._session_start_equity if self._session_start_equity is not None else portfolio.equity
        daily_loss = max(0.0, start_equity - portfolio.equity)
        if self.config.max_daily_loss_pct > 0 and daily_loss >= start_equity * self.config.max_daily_loss_pct:
            self._circuit_breaker_tripped = True
        peak = self._peak_equity or portfolio.equity
        drawdown = (peak - portfolio.equity) / peak if peak > 0 else 0.0
        if self.config.max_drawdown_pct > 0 and drawdown >= self.config.max_drawdown_pct:
            self._max_drawdown_tripped = True
        return {"peak_equity": peak, "drawdown_pct": drawdown}

    def risk_snapshot(self, portfolio: Portfolio) -> dict:
        state = self.update_portfolio_state(portfolio)
        drawdown = state["drawdown_pct"]
        gross = sum(abs(p.quantity * p.market_price) for p in portfolio.positions)
        return {
            "equity": portfolio.equity,
            "gross_exposure": gross,
            "gross_exposure_pct": gross / portfolio.equity if portfolio.equity > 0 else 0.0,
            "peak_equity": state["peak_equity"],
            "drawdown_pct": drawdown,
            "max_drawdown_pct": self.config.max_drawdown_pct,
            "max_drawdown_tripped": self._max_drawdown_tripped,
            "stop_loss_breaches": self.stop_loss_breaches(portfolio),
        }

    def _refresh_session(self, portfolio: Portfolio, today: date | None = None) -> None:
        today = today or date.today()
        self._peak_equity = max(self._peak_equity or portfolio.equity, portfolio.equity)
        if self._session_day != today or self._session_start_equity is None:
            self._session_day = today
            self._session_start_equity = portfolio.equity
            self._circuit_breaker_tripped = False

    def approve(self, order: OrderRequest, portfolio: Portfolio, today: date | None = None) -> tuple[bool, str]:
        self.update_portfolio_state(portfolio, today)
        # Permit sells to reduce risk, but block new buys after the circuit breaker trips.
        if order.side.value == "buy" and self._max_drawdown_tripped:
            return False, "Maximum drawdown circuit breaker is active; new buys are blocked."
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
        if order.side.value == "buy" and portfolio.equity > 0:
            current_symbol_value = sum(
                p.quantity * p.market_price for p in portfolio.positions
                if p.asset.asset_class == order.asset.asset_class and p.asset.symbol == order.asset.symbol
            )
            # Allow tiny floating-point rounding noise at an exact allocation cap.
            if current_symbol_value + notional > portfolio.equity * self.config.max_position_pct + 1e-9:
                return False, "Trade would exceed max_position_pct for this asset."
        if order.side.value == "buy" and notional > portfolio.cash:
            return False, "Insufficient paper cash."
        if order.side.value == "buy" and len(portfolio.positions) >= self.config.max_open_positions:
            existing = any(p.asset.symbol == order.asset.symbol for p in portfolio.positions)
            if not existing:
                return False, "Maximum open positions reached."
        return True, "Approved for paper execution."
