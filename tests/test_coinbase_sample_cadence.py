import json

import pytest

import atlas.public_coinbase as coinbase


class FakeWebSocket:
    def __init__(self, messages):
        self.messages = list(messages)
        self.sent = []
        self.closed = False

    def send(self, payload):
        self.sent.append(json.loads(payload))

    def recv(self):
        if not self.messages:
            raise AssertionError("collector requested more messages than expected")
        return json.dumps(self.messages.pop(0))

    def close(self):
        self.closed = True


def _trade(trade_id, price):
    return {
        "channel": "market_trades",
        "events": [{
            "product_id": "BTC-USD",
            "trades": [{
                "trade_id": str(trade_id),
                "price": str(price),
                "side": "BUY",
                "time": "2026-12-31T12:00:00Z",
            }],
        }],
    }


def test_coinbase_collector_spaces_emitted_samples(monkeypatch):
    messages = [
        {
            "channel": "l2_data",
            "events": [{
                "product_id": "BTC-USD",
                "type": "snapshot",
                "updates": [
                    {"side": "bid", "price_level": "60000", "new_quantity": "2"},
                    {"side": "ask", "price_level": "60001", "new_quantity": "3"},
                ],
            }],
        },
        _trade(1, 60000.5),
        _trade(2, 60000.6),
        _trade(3, 60000.7),
    ]
    connection = FakeWebSocket(messages)
    ticks = iter([10.0, 10.2, 11.1])
    monkeypatch.setattr(coinbase.time, "monotonic", lambda: next(ticks))

    events = coinbase.collect_coinbase_spot_websocket_events(
        "BTC-USD",
        count=2,
        websocket_factory=lambda *args, **kwargs: connection,
        min_sample_interval_seconds=1.0,
    )

    assert [event.quote.metadata["trade_id"] for event in events] == ["1", "3"]
    assert connection.closed is True


def test_coinbase_collector_rejects_invalid_sample_interval():
    with pytest.raises(ValueError, match="finite and non-negative"):
        coinbase.collect_coinbase_spot_websocket_events(
            "BTC-USD", count=1, min_sample_interval_seconds=-1
        )
