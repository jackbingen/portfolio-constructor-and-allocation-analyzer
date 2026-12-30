# Portfolio Construction & Asset Allocation Analysis

Do optimized portfolios beat simple allocation rules once they are tested out of sample and charged trading costs?

## Setup and run

```bash
pip install -r requirements.txt
pytest -q
python portfolio.py
```

The first run downloads prices from Yahoo Finance and caches them in `prices.csv`.
Delete that file to refresh. `python portfolio.py --demo` runs on synthetic data
to check the code; never report those numbers.

## Universe

| Ticker | Asset class |
|---|---|
| SPY | US equities |
| EFA | Developed ex-US equities |
| EEM | Emerging market equities |
| AGG | US aggregate bonds |
| TLT | Long-term Treasuries |
| VNQ | US real estate |
| GLD | Gold |
| DBC | Commodities |
| BIL | T-bills (risk-free rate only) |

## Strategies

- **60/40 Benchmark:** 60% SPY, 40% AGG
- **Equal Weight:** 1/8 in each asset
- **Min Variance:** lowest estimated volatility, 40% cap per asset
- **Max Sharpe:** highest estimated excess return per unit of risk, 40% cap
- **Risk Parity:** each asset contributes equally to portfolio risk, no cap

## Method

- Walk-forward backtest: estimate on the previous 3 years, rebalance quarterly.
- Weights use data up to the rebalance close and earn returns from the next day.
- Weights drift with prices between rebalances.
- 10 basis points cost on each unit of value traded.
- Ledoit-Wolf shrinkage for a more stable covariance estimate.
- Metrics: CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, historical VaR and CVaR, turnover.

## Outputs (`outputs/`)

`metrics.csv`, `weights.csv`, and charts for the efficient frontier, growth,
drawdowns, weights and correlations. The efficient frontier is in-sample and
is for illustration only.

## Limitations

- The ETFs were chosen with hindsight.
- Historical mean returns are noisy, so Max Sharpe weights can swing widely.
- Taxes and market impact are ignored; the cost model is a flat rate.
- One lookback, rebalance frequency and cost level are tested.

## Findings

_Fill in after running on real data: which strategy had the best risk-adjusted
return, how each behaved in 2020 and 2022, and why._
