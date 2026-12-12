"""Monte Carlo portfolio optimization (random weights, long-only)."""
import numpy as np
import pandas as pd

from .metrics import TRADING_DAYS


def monte_carlo(returns: pd.DataFrame, n: int = 20000, rf: float = 0.065, seed: int = 7):
    """Sample random portfolios. Returns (results DataFrame, weights array)."""
    rng = np.random.default_rng(seed)
    mean = returns.mean().values * TRADING_DAYS
    cov = returns.cov().values * TRADING_DAYS

    w = rng.dirichlet(np.ones(returns.shape[1]), size=n)  # rows sum to 1
    port_ret = w @ mean
    port_vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    sharpe = (port_ret - rf) / port_vol

    res = pd.DataFrame({"return": port_ret, "vol": port_vol, "sharpe": sharpe})
    return res, w


def best_portfolios(res: pd.DataFrame, w: np.ndarray, columns):
    """Pick max-Sharpe and min-volatility portfolios."""
    out = {}
    for name, i in (("Max Sharpe", res["sharpe"].idxmax()), ("Min Volatility", res["vol"].idxmin())):
        out[name] = {
            "weights": pd.Series(w[i], index=columns),
            "return": res.loc[i, "return"],
            "vol": res.loc[i, "vol"],
            "sharpe": res.loc[i, "sharpe"],
        }
    return out
