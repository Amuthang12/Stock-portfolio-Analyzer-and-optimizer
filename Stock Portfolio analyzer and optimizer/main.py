"""Portfolio Analyzer & Optimizer

Usage:
    python main.py                      # simulated data
    python main.py --csv prices.csv     # your own prices (date + one column per asset)
    python main.py --rf 0.07 --portfolios 50000
"""
import argparse
import os

import pandas as pd

from portfolio import data, metrics, optimizer, plots


def main():
    ap = argparse.ArgumentParser(description="Portfolio analyzer & optimizer")
    ap.add_argument("--csv", help="CSV of prices: first column date, others assets")
    ap.add_argument("--rf", type=float, default=0.065, help="annual risk-free rate (default 0.065)")
    ap.add_argument("--portfolios", type=int, default=20000, help="Monte Carlo samples")
    ap.add_argument("--seed", type=int, default=42, help="seed for simulated data")
    ap.add_argument("--out", default="output", help="output folder")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.csv:
        prices = data.load_csv(args.csv)
        print(f"Loaded {prices.shape[1]} assets, {len(prices)} days from {args.csv}")
    else:
        prices = data.generate_prices(seed=args.seed)
        print("NOTE: using SIMULATED prices (not real market data).")

    rets = metrics.daily_returns(prices)

    print("\n=== Individual asset metrics ===")
    table = metrics.summary_table(rets, args.rf)
    print(table.to_string())
    table.to_csv(os.path.join(args.out, "asset_metrics.csv"))

    res, w = optimizer.monte_carlo(rets, n=args.portfolios, rf=args.rf)
    best = optimizer.best_portfolios(res, w, prices.columns)

    print("\n=== Optimized portfolios ===")
    rows = []
    for name, p in best.items():
        print(f"\n{name}: return {p['return']*100:.2f}%  vol {p['vol']*100:.2f}%  Sharpe {p['sharpe']:.2f}")
        print((p["weights"] * 100).round(1).astype(str).add("%").to_string())
        rows.append({"portfolio": name, **(p["weights"] * 100).round(2).to_dict(),
                     "return %": round(p["return"] * 100, 2),
                     "vol %": round(p["vol"] * 100, 2),
                     "sharpe": round(p["sharpe"], 2)})
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "optimal_portfolios.csv"), index=False)

    files = [
        plots.plot_prices(prices, args.out),
        plots.plot_correlation(rets, args.out),
        plots.plot_frontier(res, best, args.out),
        plots.plot_weights(best, args.out),
        plots.plot_backtest(rets, best, args.out),
    ]
    print("\nSaved charts:")
    for f in files:
        print("  ", f)


if __name__ == "__main__":
    main()
