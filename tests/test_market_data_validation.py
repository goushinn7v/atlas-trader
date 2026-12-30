from datetime import date

import pytest

from atlas import market_data


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def _csv_rows(closes):
    rows = ["Date,Open,High,Low,Close,Volume"]
    for i, close in enumerate(closes, start=1):
        rows.append(f"2025-01-{i:02d},100,101,99,{close},1000")
    return "\n".join(rows)


def test_stooq_rejects_invalid_close_instead_of_silently_dropping(monkeypatch):
    payload = _csv_rows(["100"] * 24 + ["not-a-price"])
    monkeypatch.setattr(market_data.requests, "get",
                        lambda *args, **kwargs: FakeResponse(payload))

    with pytest.raises(ValueError, match="无效日期或收盘价"):
        market_data.fetch_stooq_daily("AAPL", date(2025, 1, 1), date(2025, 1, 31))


def test_stooq_rejects_out_of_order_rows(monkeypatch):
    payload = "\n".join([
        "Date,Open,High,Low,Close,Volume",
        "2025-01-02,100,101,99,100,1000",
        "2025-01-01,100,101,99,100,1000",
    ])
    monkeypatch.setattr(market_data.requests, "get",
                        lambda *args, **kwargs: FakeResponse(payload))

    with pytest.raises(ValueError, match="日期未按时间递增"):
        market_data.fetch_stooq_daily("AAPL", date(2025, 1, 1), date(2025, 1, 31))
