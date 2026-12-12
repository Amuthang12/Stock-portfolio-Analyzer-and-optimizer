"""Risk / return metrics."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def annual_return(returns: pd.Series) -> float:
    """Compound annual growth rate (CAGR) from daily returns."""
    growth = (1 + returns).prod()
    years = len(returns) / TRADING_DAYS
    return growth ** (1 / years) - 1


def annual_volatility(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(TRADING_DAYS)


def sharpe_ratio(returns: pd.Series, rf: float = 0.065) -> float:
    vol = annual_volatility(returns)
    return (annual_return(returns) - rf) / vol if vol > 0 else np.nan


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return drawdown_series(returns).min()


def var_95(returns: pd.Series) -> float:
    """Historical 1-day Value at Risk at 95% confidence (a negative number)."""
    return np.percentile(returns, 5)


def summary_table(returns: pd.DataFrame, rf: float = 0.065) -> pd.DataFrame:
    rows = {}
    for col in returns:
        r = returns[col]
        rows[col] = {
            "CAGR %": annual_return(r) * 100,
            "Volatility %": annual_volatility(r) * 100,
            "Sharpe": sharpe_ratio(r, rf),
            "Max Drawdown %": max_drawdown(r) * 100,
            "1-day VaR 95%": var_95(r) * 100,
        }
    return pd.DataFrame(rows).T.round(2)
