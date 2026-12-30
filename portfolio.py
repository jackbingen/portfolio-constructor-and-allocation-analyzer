"""Portfolio Construction & Asset Allocation Analysis.

    python portfolio.py          # real ETF data from Yahoo Finance
    python portfolio.py --demo   # synthetic data, only to check the code runs
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ASSETS = {
    "SPY": "US equities", "EFA": "Developed ex-US equities", "EEM": "Emerging equities",
    "AGG": "US aggregate bonds", "TLT": "Long Treasuries", "VNQ": "US real estate",
    "GLD": "Gold", "DBC": "Commodities",
}
CASH = "BIL"           # T-bill ETF, used as the risk-free rate
DAYS = 252
LOOKBACK = 3 * DAYS    # estimation window
MAX_WEIGHT = 0.40      # concentration limit for optimized portfolios
COST_BPS = 10          # cost per unit of value traded


# ---------- Data ----------
def load_prices(start="2007-06-01", end=None, cache="prices.csv"):
    """Download adjusted closes once, then reuse the cached file."""
    path = Path(cache)
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    tickers = list(ASSETS) + [CASH]
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    missing = [t for t in tickers if t not in px or px[t].isna().all()]
    if missing:
        raise RuntimeError(f"No data for {missing}. Check your connection and retry.")
    px = px[tickers].dropna()
    px.to_csv(path)
    return px


def demo_prices(n=12 * DAYS, seed=42):
    """Synthetic correlated prices. NOT market data."""
    rng = np.random.default_rng(seed)
    mu = np.array([.08, .06, .07, .03, .03, .07, .05, .03, .015])
    vol = np.array([.18, .19, .23, .05, .14, .21, .16, .19, .005])
    group = np.array([1, 1, 1, -.1, -.4, .8, .1, .5, 0])
    corr = np.outer(group, group) * 0.8
    np.fill_diagonal(corr, 1.0)
    cov = np.outer(vol, vol) * corr / DAYS
    rets = rng.multivariate_normal(mu / DAYS, cov, size=n)
    idx = pd.bdate_range("2014-01-01", periods=n)
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), idx, list(ASSETS) + [CASH])


# ---------- Portfolio construction ----------
def estimate(returns):
    """Annualized mean returns and Ledoit-Wolf shrunk covariance."""
    mu = returns.mean().values * DAYS
    cov = LedoitWolf().fit(returns.values).covariance_ * DAYS
    return mu, cov


def optimize(objective, n, cap=MAX_WEIGHT, extra=()):
    """Long-only, fully invested optimization with a per-asset cap."""
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    rng = np.random.default_rng(0)
    # Retry from other starting points if the solver stalls.
    for start in [np.full(n, 1 / n), *rng.dirichlet(np.ones(n), size=10)]:
        res = minimize(objective, start, method="SLSQP", bounds=[(0, cap)] * n,
                       constraints=cons, options={"ftol": 1e-10, "maxiter": 1000})
        if res.success:
            w = np.clip(res.x, 0, None)
            return w / w.sum()
    raise RuntimeError(f"Optimization failed: {res.message}")


def equal_weight(mu, cov, rf):
    return np.full(len(mu), 1 / len(mu))


def min_variance(mu, cov, rf):
    return optimize(lambda w: w @ cov @ w * 100, len(mu))


def max_sharpe(mu, cov, rf):
    return optimize(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), len(mu))


def risk_parity(mu, cov, rf):
    """Each asset contributes the same share of portfolio variance."""
    n = len(mu)
    c = cov / np.mean(np.diag(cov))  # rescale for numerical stability
    # Convex formulation: the minimizer, normalized, has equal risk contributions.
    res = minimize(lambda x: 0.5 * x @ c @ x - np.log(x).sum() / n, np.ones(n),
                   jac=lambda x: c @ x - 1 / (n * x), method="L-BFGS-B",
                   bounds=[(1e-8, None)] * n, options={"ftol": 1e-15, "gtol": 1e-9})
    return res.x / res.x.sum()


def sixty_forty(mu, cov, rf):
    w = pd.Series(0.0, index=list(ASSETS))
    w["SPY"], w["AGG"] = 0.6, 0.4
    return w.values


STRATEGIES = {
    "60/40 Benchmark": sixty_forty, "Equal Weight": equal_weight,
    "Min Variance": min_variance, "Max Sharpe": max_sharpe, "Risk Parity": risk_parity,
}


# ---------- Backtest ----------
def backtest(returns, cash, strategy, lookback=LOOKBACK, cost_bps=COST_BPS):
    """Walk-forward test with quarterly rebalancing.

    Weights set at a quarter-end close use only data up to that close and first
    earn returns the next day. Weights drift with prices between rebalances.
    Returns (daily net returns, weights at each rebalance, turnover).
    """
    quarter = returns.index.to_period("Q")
    is_rebalance = np.append(quarter[:-1] != quarter[1:], False)
    w, pending_cost = None, 0.0
    out, history, turnover = {}, {}, {}
    for i, date in enumerate(returns.index):
        if w is not None:
            r = returns.iloc[i].values
            gross = w @ r
            out[date] = (1 + gross) * (1 - pending_cost) - 1
            w, pending_cost = w * (1 + r) / (1 + gross), 0.0
        if is_rebalance[i] and i + 1 >= lookback:
            window = returns.iloc[i + 1 - lookback : i + 1]
            rf = cash.iloc[i + 1 - lookback : i + 1].mean() * DAYS
            target = strategy(*estimate(window), rf)
            traded = np.abs(target - (0 if w is None else w)).sum()
            pending_cost = traded * cost_bps / 1e4  # charged on the next day
            history[date], turnover[date] = target, traded
            w = target
    if not out:
        raise ValueError("Not enough history for the estimation window.")
    weights = pd.DataFrame(history, index=returns.columns).T
    return pd.Series(out), weights, pd.Series(turnover)


# ---------- Risk & performance ----------
def metrics(r, cash):
    excess = r - cash.reindex(r.index)
    wealth = (1 + r).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    cagr = wealth.iloc[-1] ** (DAYS / len(r)) - 1
    max_dd = (wealth / peak - 1).min()
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean() * DAYS)
    var = -r.quantile(0.05)
    return {
        "CAGR": cagr,
        "Volatility": r.std() * np.sqrt(DAYS),
        "Sharpe": excess.mean() / excess.std() * np.sqrt(DAYS),
        "Sortino": excess.mean() * DAYS / downside,
        "Max Drawdown": max_dd,
        "Calmar": cagr / abs(max_dd),
        "Daily VaR 95%": var,
        "Daily CVaR 95%": -r[r <= -var].mean(),
    }


# ---------- Charts ----------
def save(fig, path, demo):
    if demo:
        fig.text(0.5, 0.5, "SYNTHETIC DEMO DATA", ha="center", va="center",
                 fontsize=28, alpha=0.18, rotation=25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_frontier(returns, cash, out, demo):
    mu, cov = estimate(returns)
    rf = cash.mean() * DAYS
    n = len(mu)
    low = min_variance(mu, cov, rf) @ mu
    high = optimize(lambda w: -(w @ mu), n) @ mu
    vols, rets = [], []
    for target in np.linspace(low, high, 40):
        w = optimize(lambda w: w @ cov @ w * 100, n,
                     extra=[{"type": "eq", "fun": lambda w, t=target: w @ mu - t}])
        vols.append(np.sqrt(w @ cov @ w))
        rets.append(w @ mu)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(vols, rets, label="Efficient frontier (40% cap)")
    sd = np.sqrt(np.diag(cov))
    ax.scatter(sd, mu, c="grey")
    for t, x, y in zip(returns.columns, sd, mu):
        ax.annotate(t, (x, y), xytext=(4, 4), textcoords="offset points")
    for name, fn in STRATEGIES.items():
        w = fn(mu, cov, rf)
        ax.scatter(np.sqrt(w @ cov @ w), w @ mu, marker="D", s=60, label=name)
    ax.set(title="Efficient Frontier (full sample, in-sample)",
           xlabel="Annualized volatility", ylabel="Annualized mean return")
    ax.legend()
    save(fig, out / "efficient_frontier.png", demo)


def plot_backtest(results, weights, returns, out, demo):
    wealth = (1 + pd.DataFrame(results)).cumprod()
    for data, title, name in [
        (wealth, "Growth of $1, out-of-sample, net of costs", "growth.png"),
        (wealth / wealth.cummax().clip(lower=1) - 1, "Drawdowns", "drawdowns.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        data.plot(ax=ax, lw=1.2)
        ax.set_title(title)
        save(fig, out / name, demo)

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for ax, name in zip(axes, ["Min Variance", "Max Sharpe", "Risk Parity"]):
        w = weights[name]
        ax.stackplot(w.index, w.T.values, labels=w.columns, step="post")
        ax.set(title=f"{name}: target weights", ylim=(0, 1))
    axes[0].legend(ncol=8, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    save(fig, out / "weights.png", demo)

    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns)
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im)
    ax.set_title("Daily return correlations")
    save(fig, out / "correlations.png", demo)


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--end", default=None, help="last date (YYYY-MM-DD) on first download")
    args = ap.parse_args()

    prices = demo_prices() if args.demo else load_prices(end=args.end)
    rets = prices.pct_change().dropna()
    returns, cash = rets[list(ASSETS)], rets[CASH]
    out = Path("outputs_demo" if args.demo else "outputs")
    out.mkdir(exist_ok=True)

    results, weights, turnover = {}, {}, {}
    for name, fn in STRATEGIES.items():
        results[name], weights[name], turnover[name] = backtest(returns, cash, fn)

    table = pd.DataFrame({k: metrics(v, cash) for k, v in results.items()}).T
    years = len(results["Equal Weight"]) / DAYS
    # Skip the initial purchase so this reflects ongoing trading.
    table["Annual Turnover"] = pd.Series({k: v.iloc[1:].sum() / years for k, v in turnover.items()})
    table.to_csv(out / "metrics.csv")
    pd.concat(weights).to_csv(out / "weights.csv")
    plot_frontier(returns, cash, out, args.demo)
    plot_backtest(results, weights, returns, out, args.demo)

    first = results["Equal Weight"].index
    label = "SYNTHETIC DEMO DATA - not real results\n" if args.demo else ""
    print(f"\n{label}Out-of-sample: {first[0]:%Y-%m-%d} to {first[-1]:%Y-%m-%d}\n")
    print(table.round(3).to_string())
    print(f"\nCharts and tables saved in {out}/")


if __name__ == "__main__":
    main()
