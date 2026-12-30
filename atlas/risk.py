from dataclasses import dataclass
from atlas.models import OrderRequest, Portfolio

@dataclass
class RiskConfig:
    max_trade_notional: float = 1000.0
    max_gross_exposure: float = 10000.0
    max_open_positions: int = 10
    min_confidence: float = 0.60

class RiskManager:
    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def approve(self, order: OrderRequest, portfolio: Portfolio) -> tuple[bool, str]:
        notional = order.quantity * order.reference_price
        if order.confidence < self.config.min_confidence:
            return False, "Confidence below risk threshold."
        if notional > self.config.max_trade_notional:
            return False, "Trade exceeds max_trade_notional."
        gross = sum(abs(p.quantity * p.market_price) for p in portfolio.positions)
        if gross + notional > self.config.max_gross_exposure:
            return False, "Trade would exceed max_gross_exposure."
        if order.side.value == "buy" and notional > portfolio.cash:
            return False, "Insufficient paper cash."
        if len(portfolio.positions) >= self.config.max_open_positions:
            existing = any(p.asset.symbol == order.asset.symbol for p in portfolio.positions)
            if not existing:
                return False, "Maximum open positions reached."
        return True, "Approved for paper execution."
