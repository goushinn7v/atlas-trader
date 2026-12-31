"""Unified, read-only daily market data contracts and provider routing.

All providers return the same MarketBar shape. This layer never places orders
and does not require brokerage or exchange account credentials.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from math import isfinite
from typing import Callable, Protocol

import pandas as pd

from atlas.models import AssetClass
from atlas.market_data import (
    fetch_binance_daily,
    fetch_stooq_daily,
    fetch_yahoo_daily,
)


@dataclass(frozen=True)
class MarketBar:
    symbol: str
    asset_class: AssetClass
    timestamp: datetime
    close: float
    source: str
    volume: float | None = None

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("symbol cannot be empty")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        if not isfinite(float(self.close)) or self.close <= 0:
            raise ValueError("close must be finite and positive")
        if self.volume is not None and (
            not isfinite(float(self.volume)) or self.volume < 0
        ):
            raise ValueError("volume must be finite and non-negative")
        if not self.source.strip():
            raise ValueError("source cannot be empty")


class DailyBarProvider(Protocol):
    name: str
    asset_class: AssetClass

    def fetch(self, symbol: str, start: date, end: date) -> list[MarketBar]: ...


def _frame_to_bars(
    frame: pd.DataFrame,
    symbol: str,
    asset_class: AssetClass,
    source: str,
) -> list[MarketBar]:
    required = {"date", "close"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{source} response missing required columns")
    bars: list[MarketBar] = []
    for row in frame.to_dict("records"):
        day = pd.Timestamp(row["date"]).date()
        volume = row.get("volume")
        bars.append(
            MarketBar(
                symbol=symbol.upper(),
                asset_class=asset_class,
                timestamp=datetime.combine(day, time.min, tzinfo=timezone.utc),
                close=float(row["close"]),
                source=source,
                volume=None if volume is None or pd.isna(volume) else float(volume),
            )
        )
    if not bars:
        raise ValueError(f"{source} returned no usable bars")
    if any(a.timestamp >= b.timestamp for a, b in zip(bars, bars[1:])):
        raise ValueError(f"{source} bars are not strictly chronological")
    return bars


class StooqDailyProvider:
    name = "stooq"
    asset_class = AssetClass.STOCK

    def fetch(self, symbol: str, start: date, end: date) -> list[MarketBar]:
        frame = fetch_stooq_daily(symbol, start, end)
        return _frame_to_bars(frame, symbol, self.asset_class, self.name)


class YahooDailyProvider:
    name = "yahoo_finance"
    asset_class = AssetClass.STOCK

    def fetch(self, symbol: str, start: date, end: date) -> list[MarketBar]:
        frame = fetch_yahoo_daily(symbol, start, end)
        return _frame_to_bars(frame, symbol, self.asset_class, self.name)


class BinanceDailyProvider:
    name = "binance_spot"
    asset_class = AssetClass.CRYPTO

    def fetch(self, symbol: str, start: date, end: date) -> list[MarketBar]:
        frame = fetch_binance_daily(symbol, start, end)
        return _frame_to_bars(frame, symbol, self.asset_class, self.name)


class MarketDataHub:
    """Routes read-only daily history through ordered, replaceable providers."""

    def __init__(self, providers: list[DailyBarProvider] | None = None) -> None:
        defaults: list[DailyBarProvider] = [
            StooqDailyProvider(),
            YahooDailyProvider(),
            BinanceDailyProvider(),
        ]
        self.providers = list(providers if providers is not None else defaults)
        self.last_provider_errors: list[dict[str, str]] = []

    def register(self, provider: DailyBarProvider, *, first: bool = False) -> None:
        if any(p.name == provider.name for p in self.providers):
            raise ValueError(f"provider already registered: {provider.name}")
        if first:
            self.providers.insert(0, provider)
        else:
            self.providers.append(provider)

    def fetch_daily(
        self, asset_class: AssetClass, symbol: str, start: date, end: date
    ) -> list[MarketBar]:
        if start > end:
            raise ValueError("start date must not be after end date")
        if not symbol.strip():
            raise ValueError("symbol cannot be empty")
        candidates = [p for p in self.providers if p.asset_class == asset_class]
        if not candidates:
            raise ValueError(f"no market data provider for {asset_class.value}")
        self.last_provider_errors = []
        for provider in candidates:
            try:
                bars = provider.fetch(symbol, start, end)
                if not bars:
                    raise ValueError("provider returned no bars")
                if any(bar.asset_class != asset_class for bar in bars):
                    raise ValueError("provider returned mismatched asset class")
                if any(bar.symbol.upper() != symbol.upper() for bar in bars):
                    raise ValueError("provider returned mismatched symbol")
                return bars
            except Exception as exc:
                self.last_provider_errors.append(
                    {"provider": provider.name, "error": str(exc)}
                )
        details = "; ".join(
            f"{item['provider']}: {item['error']}"
            for item in self.last_provider_errors
        )
        raise RuntimeError(f"all {asset_class.value} data providers failed: {details}")



def daily_bar_quality(bars: list[MarketBar], asset_class: AssetClass) -> dict:
    """Report ordering, duplicate dates and calendar gaps without fabricating bars.

    Crypto spot markets trade every calendar day. Equity sessions do not, so
    this helper deliberately does not label weekends/holidays as missing stock bars.
    """
    dates = [bar.timestamp.date() for bar in bars]
    duplicates = sorted({day.isoformat() for day in dates if dates.count(day) > 1})
    out_of_order = any(left >= right for left, right in zip(dates, dates[1:]))
    missing = []
    if asset_class == AssetClass.CRYPTO and dates:
        observed = set(dates)
        cursor = min(dates)
        last = max(dates)
        while cursor <= last:
            if cursor not in observed:
                missing.append(cursor.isoformat())
            cursor += timedelta(days=1)
    return {
        "bar_count": len(bars),
        "duplicate_dates": duplicates,
        "out_of_order": out_of_order,
        "missing_calendar_dates": missing,
        "continuous": not duplicates and not out_of_order and not missing,
    }
