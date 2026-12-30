import numpy as np
import pandas as pd
import pytest

import portfolio as p


@pytest.fixture(scope="module")
def data():
    rets = p.demo_prices(n=1200).pct_change().dropna()
    return rets[list(p.ASSETS)], rets[p.CASH]


@pytest.mark.parametrize("name", p.STRATEGIES)
def test_weights_are_valid(data, name):
    returns, cash = data
    w = p.STRATEGIES[name](*p.estimate(returns), cash.mean() * p.DAYS)
    assert w.sum() == pytest.approx(1)
    assert (w >= -1e-9).all()
    if name in ("Min Variance", "Max Sharpe"):
        assert w.max() <= p.MAX_WEIGHT + 1e-6


def test_risk_parity_equalizes_risk(data):
    mu, cov = p.estimate(data[0])
    w = p.risk_parity(mu, cov, 0)
    share = w * (cov @ w) / (w @ cov @ w)
    assert np.allclose(share, 1 / len(w), atol=0.01)


def test_no_lookahead(data):
    """Changing future returns must not change past results."""
    returns, cash = data
    cut = 1000
    altered = returns.copy()
    altered.iloc[cut:] = -altered.iloc[cut:]
    a, _, _ = p.backtest(returns, cash, p.max_sharpe)
    b, _, _ = p.backtest(altered, cash, p.max_sharpe)
    end = returns.index[cut - 1]
    pd.testing.assert_series_equal(a[:end], b[:end])


def test_costs_reduce_returns(data):
    free, _, _ = p.backtest(*data, p.min_variance, cost_bps=0)
    paid, _, _ = p.backtest(*data, p.min_variance, cost_bps=50)
    assert (1 + paid).prod() < (1 + free).prod()


def test_max_drawdown():
    r = pd.Series([0.10, -0.50, 0.20])
    assert p.metrics(r, r * 0)["Max Drawdown"] == pytest.approx(-0.50)
