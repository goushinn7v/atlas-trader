import json

import pytest

import atlas.public_bybit as bybit


class FakeWebSocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []
        self.closed = False

    def send(self, payload):
        self.sent.append(json.loads(payload))

    def recv(self):
        if not self.messages:
            raise AssertionError("collector requested unexpected extra message")
        return json.dumps(self.messages.pop(0))

    def close(self):
        self.closed = True


def test_collects_bybit_linear_public_book_and_trade():
    connection = FakeWebSocket([
        {"topic": "orderbook.1.BTCUSDT", "data": {"b": [["60000", "2"]], "a": [["60001", "3"]]}},
        {"topic": "publicTrade.BTCUSDT", "data": [{"p": "60000.5", "S": "Buy", "v": "0.1", "T": 1, "i": "t1"}]},
    ])
    events = bybit.collect_events("BTCUSDT", 1, websocket_factory=lambda *a, **k: connection)
    assert len(events) == 1
    assert events[0].quote.is_live is True
    assert events[0].quote.asset.venue == "bybit-linear"
    assert events[0].quote.bid == 60000
    assert events[0].quote.ask == 60001
    assert events[0].quote.last == 60000.5
    assert connection.closed
    assert connection.sent[0]["args"] == ["orderbook.1.BTCUSDT", "publicTrade.BTCUSDT"]


def test_rejects_non_usdt_contract():
    with pytest.raises(ValueError, match="USDT contract"):
        bybit.normalize_symbol("BTCUSD")


def test_long_and_short_paper_pnl_and_fees():
    account = bybit.BybitLinearPaperAccount(starting_cash=1000, fee_rate=0.001)
    account.open_position("long", "BTCUSDT", 500, 2, 100)
    assert account.summary()["available_cash"] == pytest.approx(749.75)
    account.mark(110)
    result = account.close_position(110)
    assert result["gross_pnl"] == pytest.approx(50)
    assert result["realized_pnl"] == pytest.approx(49.2)
    assert account.summary()["equity"] == pytest.approx(1049.2)

    account.open_position("short", "ETHUSDT", 200, 2, 100)
    account.mark(90)
    result = account.close_position(90)
    assert result["gross_pnl"] == pytest.approx(20)
    assert result["realized_pnl"] > 0


def test_blocks_leverage_above_cap_and_second_position():
    account = bybit.BybitLinearPaperAccount()
    with pytest.raises(ValueError, match="leverage"):
        account.open_position("long", "BTCUSDT", 100, 10, 100)
    account.open_position("long", "BTCUSDT", 100, 2, 100)
    with pytest.raises(ValueError, match="Only one"):
        account.open_position("short", "ETHUSDT", 100, 2, 100)
