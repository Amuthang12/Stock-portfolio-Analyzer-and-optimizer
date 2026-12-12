"""Matplotlib charts. Each function saves a PNG and returns its path."""
import os
import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np

from .metrics import drawdown_series

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_prices(prices, outdir):
    fig, ax = plt.subplots(figsize=(10, 5))
    (prices / prices.iloc[0] * 100).plot(ax=ax, lw=1.4)
    ax.set(title="Price Performance (rebased to 100)", ylabel="Index", xlabel="")
    ax.legend(ncol=3, frameon=False)
    return _save(fig, outdir, "01_prices.png")


def plot_correlation(returns, outdir):
    corr = returns.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Return Correlation Matrix")
    return _save(fig, outdir, "02_correlation.png")


def plot_frontier(res, best, outdir):
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(res["vol"] * 100, res["return"] * 100, c=res["sharpe"],
                    cmap="viridis", s=6, alpha=0.6)
    fig.colorbar(sc, ax=ax, label="Sharpe ratio")
    marks = {"Max Sharpe": ("*", "red"), "Min Volatility": ("D", "orange")}
    for name, p in best.items():
        m, c = marks[name]
        ax.scatter(p["vol"] * 100, p["return"] * 100, marker=m, c=c, s=220,
                   edgecolor="black", label=name, zorder=5)
    ax.set(title="Efficient Frontier (Monte Carlo, 20,000 portfolios)",
           xlabel="Volatility (% / year)", ylabel="Expected return (% / year)")
    ax.legend(frameon=False)
    return _save(fig, outdir, "03_efficient_frontier.png")


def plot_weights(best, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (name, p) in zip(axes, best.items()):
        w = p["weights"].sort_values()
        bars = ax.barh(w.index, w.values * 100, color="#3b6ea8")
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
        ax.set(title=f"{name} weights", xlabel="% of portfolio")
        ax.set_xlim(0, max(w.values * 100) * 1.2)
    return _save(fig, outdir, "04_weights.png")


def plot_backtest(returns, best, outdir):
    n = returns.shape[1]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    series = {"Equal weight": returns @ (np.ones(n) / n)}
    for name, p in best.items():
        series[name] = returns @ p["weights"].values
    for name, r in series.items():
        (1 + r).cumprod().plot(ax=axes[0], label=name, lw=1.5)
        (drawdown_series(r) * 100).plot(ax=axes[1], lw=1.1)
    axes[0].set(title="Growth of 1 unit: optimized vs equal-weight portfolio", ylabel="Wealth")
    axes[0].legend(frameon=False)
    axes[1].set(title="Drawdown", ylabel="%", xlabel="")
    axes[1].fill_between(axes[1].lines[0].get_xdata(), axes[1].lines[0].get_ydata(), alpha=0.1)
    return _save(fig, outdir, "05_backtest_drawdown.png")
