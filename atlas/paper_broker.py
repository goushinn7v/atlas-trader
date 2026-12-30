import uuid
from atlas.models import Fill, OrderRequest, Portfolio, Position

class PaperBroker:
    def __init__(self, starting_cash=100000.0, slippage_bps=5.0, fee_rate=0.001):
        self.cash = float(starting_cash)
        self.slippage_bps = float(slippage_bps)
        self.fee_rate = float(fee_rate)
        self.positions: dict[str, Position] = {}
        self.realized_pnl = 0.0
        self.fills: list[Fill] = []
        self._idempotency_keys: dict[str, Fill] = {}

    def execute(self, order: OrderRequest, idempotency_key: str | None = None) -> Fill:
        if idempotency_key and idempotency_key in self._idempotency_keys:
            raise ValueError("Duplicate order blocked by idempotency protection.")
        slip = self.slippage_bps / 10000
        price = order.reference_price * (1 + slip if order.side.value == "buy" else 1 - slip)
        notional = price * order.quantity
        fee = notional * self.fee_rate
        key = f"{order.asset.asset_class.value}:{order.asset.symbol}"
        old = self.positions.get(key)
        if order.side.value == "buy":
            total = notional + fee
            if total > self.cash:
                raise ValueError("Insufficient paper cash after fee/slippage.")
            old_qty = old.quantity if old else 0.0
            old_cost = old.average_price * old_qty if old else 0.0
            new_qty = old_qty + order.quantity
            avg = (old_cost + notional) / new_qty
            self.cash -= total
            self.positions[key] = Position(asset=order.asset, quantity=new_qty,
                average_price=avg, market_price=order.reference_price)
        else:
            if not old or old.quantity < order.quantity:
                raise ValueError("Paper sell exceeds available position.")
            self.cash += notional - fee
            self.realized_pnl += (price - old.average_price) * order.quantity - fee
            remaining = old.quantity - order.quantity
            if remaining <= 1e-12:
                del self.positions[key]
            else:
                old.quantity = remaining
                old.market_price = order.reference_price
        fill = Fill(order_id=str(uuid.uuid4()), asset=order.asset, side=order.side,
                    quantity=order.quantity, price=price, fee=fee)
        self.fills.append(fill)
        if idempotency_key:
            self._idempotency_keys[idempotency_key] = fill
        return fill

    def portfolio(self) -> Portfolio:
        positions = list(self.positions.values())
        unrealized = sum((p.market_price - p.average_price) * p.quantity for p in positions)
        equity = self.cash + sum(p.market_price * p.quantity for p in positions)
        return Portfolio(cash=self.cash, equity=equity, realized_pnl=self.realized_pnl,
                         unrealized_pnl=unrealized, positions=positions)
