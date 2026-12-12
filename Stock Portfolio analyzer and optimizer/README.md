# Portfolio Analyzer & Optimizer (Python)

Analyzes a basket of assets, finds the best weight allocation with a Monte Carlo
search, and draws matplotlib charts.

## Run
    pip install -r requirements.txt
    python main.py                           # simulated data
    python main.py --csv prices.csv          # your own data
    python main.py --rf 0.07 --portfolios 50000 --out results

CSV format: first column is the date, remaining columns are each asset's price.

    Date,TCS,INFY,ITC
    2024-01-01,3800,1500,440
    ...

## What it does
- **Metrics per asset:** CAGR, annual volatility, Sharpe ratio, max drawdown, 1-day VaR (95%)
- **Optimization:** 20,000 random long-only portfolios -> Max-Sharpe and Min-Volatility
- **Charts (in `output/`):** rebased prices, correlation heatmap, efficient frontier,
  optimal weights, growth + drawdown vs equal-weight
- **CSV exports:** `asset_metrics.csv`, `optimal_portfolios.csv`

## Structure
    main.py               CLI entry point
    portfolio/data.py     simulated prices (correlated GBM via Cholesky) + CSV loader
    portfolio/metrics.py  return / risk metrics
    portfolio/optimizer.py  Monte Carlo optimization
    portfolio/plots.py    matplotlib charts

## Caveats
- Default data is simulated, so results are not real market insight.
- The optimizer and backtest use the same period (in-sample), so results look
  better than they would going forward. A natural next step is a train/test split.
- Educational project, not investment advice.

## Ideas to extend
Train/test split, rebalancing backtest, scipy.optimize for exact optimum,
real data via yfinance, Streamlit dashboard.
