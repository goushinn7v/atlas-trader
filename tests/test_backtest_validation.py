import math

import pytest

from atlas.backtest import make_demo_prices, run_sma_backtest


@pytest.mark.parametrize("field,value", [
    ("initial_cash", math.inf),
    ("initial_cash", math.nan),
    ("fee_rate", math.inf),
    ("fee_rate", math.nan),
    ("slippage_bps", math.inf),
    ("slippage_bps", math.nan),
])
def test_rejects_non_finite_cost_inputs(field, value):
    _, prices = make_demo_prices(40)
    kwargs = {field: value}
    with pytest.raises(ValueError, match="finite"):
        run_sma_backtest(prices, **kwargs)


def test_rejects_slippage_that_would_make_sell_price_non_positive():
    _, prices = make_demo_prices(40)
    with pytest.raises(ValueError, match="below 10000"):
        run_sma_backtest(prices, slippage_bps=10000)


def test_rejects_fee_rate_at_or_above_one():
    _, prices = make_demo_prices(40)
    with pytest.raises(ValueError, match="below 1"):
        run_sma_backtest(prices, fee_rate=1.0)
