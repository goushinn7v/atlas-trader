from datetime import date, datetime, timezone

import pandas as pd
import pytest

from atlas.market_feed import MarketBar, MarketDataHub, _frame_to_bars
from atlas.models import AssetClass


class StubProvider:
    def __init__(self, name, asset_class, bars=None, error=None):
        self.name = name
        self.asset_class = asset_class
        self.bars = bars or []
        self.error = error

    def fetch(self, symbol, start, end):
        if self.error:
            raise self.error
        return self.bars


def bar(symbol="AAPL", asset_class=AssetClass.STOCK, source="stub"):
    return MarketBar(
        symbol=symbol,
        asset_class=asset_class,
        timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
        close=100.0,
        source=source,
        volume=10.0,
    )


def test_market_bar_rejects_naive_timestamp_and_invalid_values():
    with pytest.raises(ValueError, match="timezone-aware"):
        MarketBar("AAPL", AssetClass.STOCK, datetime(2026, 1, 2), 100, "test")
    with pytest.raises(ValueError, match="finite and positive"):
        MarketBar("AAPL", AssetClass.STOCK,
                  datetime(2026, 1, 2, tzinfo=timezone.utc), float("nan"), "test")
    with pytest.raises(ValueError, match="non-negative"):
        MarketBar("AAPL", AssetClass.STOCK,
                  datetime(2026, 1, 2, tzinfo=timezone.utc), 100, "test", -1)


def test_frame_normalizes_stock_and_crypto_to_same_contract():
    frame = pd.DataFrame([{"date": "2026-01-02", "close": 100, "volume": 10}])
    stock = _frame_to_bars(frame, "aapl", AssetClass.STOCK, "stooq")
    crypto = _frame_to_bars(frame, "btcusdt", AssetClass.CRYPTO, "binance_spot")
    assert stock[0].symbol == "AAPL"
    assert stock[0].asset_class == AssetClass.STOCK
    assert crypto[0].symbol == "BTCUSDT"
    assert crypto[0].asset_class == AssetClass.CRYPTO
    assert stock[0].timestamp.tzinfo == timezone.utc
    assert stock[0].close == crypto[0].close == 100.0


def test_hub_falls_back_after_primary_provider_failure():
    expected = [bar(source="secondary")]
    hub = MarketDataHub([
        StubProvider("primary", AssetClass.STOCK, error=TimeoutError("offline")),
        StubProvider("secondary", AssetClass.STOCK, bars=expected),
    ])
    assert hub.fetch_daily(
        AssetClass.STOCK, "AAPL", date(2026, 1, 1), date(2026, 1, 5)
    ) == expected
    assert hub.last_provider_errors == [
        {"provider": "primary", "error": "offline"}
    ]


def test_hub_does_not_mix_asset_classes_or_symbols():
    wrong_class = StubProvider(
        "wrong_class", AssetClass.STOCK,
        bars=[bar(asset_class=AssetClass.CRYPTO)],
    )
    hub = MarketDataHub([wrong_class])
    with pytest.raises(RuntimeError, match="mismatched asset class"):
        hub.fetch_daily(
            AssetClass.STOCK, "AAPL", date(2026, 1, 1), date(2026, 1, 5)
        )

    wrong_symbol = StubProvider("wrong_symbol", AssetClass.STOCK, bars=[bar("MSFT")])
    hub = MarketDataHub([wrong_symbol])
    with pytest.raises(RuntimeError, match="mismatched symbol"):
        hub.fetch_daily(
            AssetClass.STOCK, "AAPL", date(2026, 1, 1), date(2026, 1, 5)
        )


def test_hub_registration_and_input_validation():
    provider = StubProvider("one", AssetClass.CRYPTO, bars=[bar("BTCUSDT", AssetClass.CRYPTO)])
    hub = MarketDataHub([provider])
    with pytest.raises(ValueError, match="already registered"):
        hub.register(provider)
    with pytest.raises(ValueError, match="start date"):
        hub.fetch_daily(
            AssetClass.CRYPTO, "BTCUSDT", date(2026, 1, 5), date(2026, 1, 1)
        )
    with pytest.raises(ValueError, match="no market data provider"):
        MarketDataHub([]).fetch_daily(
            AssetClass.STOCK, "AAPL", date(2026, 1, 1), date(2026, 1, 5)
        )
