from atlas.backtest import make_demo_prices, run_sma_backtest
from atlas.demo import run_demo
from atlas.paper_broker import PaperBroker


def test_six_engine_demo_runs_in_paper_mode_and_is_idempotent():
    broker = PaperBroker(starting_cash=100_000, slippage_bps=0, fee_rate=0)

    first = run_demo(broker)

    assert {signal.engine for signal in first["signals"]} == {
        "order_flow", "momentum", "volatility", "whale_flow"
    }
    assert first["quotes"]
    # Arbitrage correctly emits no signal: the demo has one venue per asset.
    assert "arbitrage" not in {signal.engine for signal in first["signals"]}
    assert all(quote.source == "synthetic-demo" for quote in first["quotes"])
    assert all(fill.mode == "paper" for fill in broker.fills)
    first_fill_count = len(broker.fills)

    # Replaying the same synthetic round must not duplicate fills.
    second = run_demo(broker)
    assert len(broker.fills) == first_fill_count
    assert all("Duplicate order" in item["reason"] for item in second["rejected"])


def test_synthetic_backtest_produces_finite_equity_curve_and_summary():
    dates, prices = make_demo_prices(240)
    result = run_sma_backtest(
        prices,
        dates,
        initial_cash=10_000,
        fast_window=5,
        slow_window=20,
        fee_rate=0.001,
        slippage_bps=5,
    )

    assert len(result.equity_curve) == 240
    assert result.final_equity > 0
    assert result.summary()["trades"] == result.trades
    assert all(point["equity"] > 0 for point in result.equity_curve)
