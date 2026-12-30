"""Free public historical market-data adapters. Read-only; no account credentials."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from io import StringIO
import re
import requests
import pandas as pd

TIMEOUT = 20
USER_AGENT = "AtlasTrader-PaperResearch/0.4"


def fetch_stooq_daily(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Fetch daily OHLCV CSV from Stooq. US tickers default to the .us suffix."""
    ticker = symbol.strip().lower()
    if not re.fullmatch(r"[a-z0-9.\-]{1,20}", ticker):
        raise ValueError("股票代码格式不正确。")
    if "." not in ticker:
        ticker += ".us"
    if start > end:
        raise ValueError("开始日期不能晚于结束日期。")
    url = "https://stooq.com/q/d/l/"
    response = requests.get(
        url,
        params={"s": ticker, "d1": start.strftime("%Y%m%d"),
                "d2": end.strftime("%Y%m%d"), "i": "d"},
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    if not response.text.strip() or "No data" in response.text:
        raise ValueError("Stooq 没有返回数据。请检查代码（美股示例：AAPL、MSFT、SPY）或日期范围。")
    frame = pd.read_csv(StringIO(response.text))
    required = {"Date", "Close"}
    if not required.issubset(frame.columns):
        raise ValueError("Stooq 返回格式异常，未找到 Date/Close 列。")
    frame = frame.rename(columns={"Date": "date", "Close": "close"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if frame[["date", "close"]].isna().any().any():
        raise ValueError("Stooq 行情包含无效日期或收盘价，已停止回测。")
    if not frame["close"].map(lambda x: pd.notna(x) and float(x) < float("inf") and float(x) > 0).all():
        raise ValueError("Stooq 行情包含非正数或非有限收盘价，已停止回测。")
    frame = frame[(frame["date"].dt.date >= start) & (frame["date"].dt.date <= end)]
    if not frame["date"].is_monotonic_increasing:
        raise ValueError("Stooq 返回日期未按时间递增排列，已停止回测。")
    if frame["date"].duplicated().any():
        raise ValueError("Stooq 返回了重复交易日期，已停止回测。")
    if len(frame) < 25:
        raise ValueError(f"有效日线只有 {len(frame)} 根，至少需要 25 根；请扩大日期范围。")
    if (frame["close"] <= 0).any() or frame["date"].duplicated().any():
        raise ValueError("行情包含非正价格或重复日期，已停止回测。")
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    return frame[["date", "close"]].reset_index(drop=True)


def fetch_binance_daily(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Fetch public Binance spot daily klines; API key/account is not used."""
    pair = symbol.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{5,20}", pair):
        raise ValueError("交易对格式不正确，例如 BTCUSDT 或 ETHUSDT。")
    if start > end:
        raise ValueError("开始日期不能晚于结束日期。")
    start_ms = int(datetime.combine(start, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.combine(end + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000) - 1
    rows = []
    cursor = start_ms
    while cursor <= end_ms:
        response = requests.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={"symbol": pair, "interval": "1d", "startTime": cursor,
                    "endTime": end_ms, "limit": 1000},
            headers={"User-Agent": USER_AGENT},
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        batch = response.json()
        if not isinstance(batch, list):
            raise ValueError("Binance 返回了无法识别的数据格式。")
        if not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1][0]) + 86400000
        if next_cursor <= cursor:
            raise ValueError("Binance 分页游标未前进，已停止以避免重复数据。")
        cursor = next_cursor
        if len(batch) < 1000:
            break
    if not rows:
        raise ValueError("Binance 没有返回该交易对的日线数据，请检查交易对和日期。")
    frame = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])
    frame["date"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame[["date", "close"]]
    if frame["close"].isna().any() or not frame["close"].map(lambda x: pd.notna(x) and float(x) < float("inf") and float(x) > 0).all():
        raise ValueError("Binance 行情包含无效、非正数或非有限收盘价，已停止回测。")
    if not frame["date"].is_monotonic_increasing:
        raise ValueError("Binance 返回日期未按时间递增排列，已停止回测。")
    if frame["date"].duplicated().any():
        raise ValueError("Binance 返回了重复日线，已停止回测。")
    frame = frame[(frame["date"] >= start.isoformat()) & (frame["date"] <= end.isoformat())]
    # Ignore today's still-forming candle to avoid look-ahead/incomplete-bar effects.
    today_utc = datetime.now(timezone.utc).date().isoformat()
    frame = frame[frame["date"] < today_utc]
    if len(frame) < 25:
        raise ValueError(f"有效已收盘日线只有 {len(frame)} 根，至少需要 25 根；请扩大日期范围。")
    if (frame["close"] <= 0).any() or not frame["close"].map(lambda x: pd.notna(x) and float(x) < float("inf")).all():
        raise ValueError("行情包含非正数或非有限价格，已停止回测。")
    return frame.reset_index(drop=True)


def fetch_historical_daily(market: str, symbol: str, start: date, end: date) -> pd.DataFrame:
    if market == "美股（Stooq）":
        return fetch_stooq_daily(symbol, start, end)
    if market == "加密货币现货（Binance 公共数据）":
        return fetch_binance_daily(symbol, start, end)
    raise ValueError("不支持的市场类型。")
