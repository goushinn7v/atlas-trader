from datetime import datetime, timezone
from enum import Enum
from pydantic import BaseModel, Field

def utcnow():
    return datetime.now(timezone.utc)

class AssetClass(str, Enum):
    STOCK = "stock"
    CRYPTO = "crypto"

class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"

class Asset(BaseModel):
    symbol: str
    asset_class: AssetClass
    venue: str = "unknown"

class Quote(BaseModel):
    asset: Asset
    bid: float = Field(gt=0)
    ask: float = Field(gt=0)
    last: float = Field(gt=0)
    volume: float = 0
    timestamp: datetime = Field(default_factory=utcnow)
    source: str = "demo"
    is_live: bool = False
    metadata: dict = Field(default_factory=dict)

class Signal(BaseModel):
    engine: str
    asset: Asset
    side: Side
    confidence: float = Field(ge=0, le=1)
    strength: float = Field(ge=0, le=1)
    rationale: str
    timestamp: datetime = Field(default_factory=utcnow)
    metadata: dict = Field(default_factory=dict)

class OrderRequest(BaseModel):
    asset: Asset
    side: Side
    quantity: float = Field(gt=0)
    reference_price: float = Field(gt=0)
    signal_engine: str
    confidence: float = Field(ge=0, le=1)

class Fill(BaseModel):
    order_id: str
    asset: Asset
    side: Side
    quantity: float
    price: float
    fee: float
    timestamp: datetime = Field(default_factory=utcnow)
    mode: str = "paper"

class Position(BaseModel):
    asset: Asset
    quantity: float
    average_price: float
    market_price: float

class Portfolio(BaseModel):
    cash: float
    equity: float
    realized_pnl: float
    unrealized_pnl: float
    positions: list[Position] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=utcnow)
