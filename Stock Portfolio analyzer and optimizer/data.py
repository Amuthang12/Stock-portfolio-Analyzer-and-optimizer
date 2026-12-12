"""Data loading and synthetic price generation."""
import numpy as np
import pandas as pd

# (annual return, annual volatility) for each simulated asset
SAMPLE_ASSETS = {
    "TCS":       (0.14, 0.24),
    "INFY":      (0.12, 0.26),
    "HDFCBANK":  (0.13, 0.22),
    "RELIANCE":  (0.15, 0.28),
    "ITC":       (0.10, 0.20),
    "SUNPHARMA": (0.16, 0.30),
}


def generate_prices(days: int = 756, seed: int = 42, start: str = "2023-01-02") -> pd.DataFrame:
    """Simulate correlated daily prices with geometric Brownian motion.

    Uses a Cholesky factor of a random correlation matrix so assets move
    together realistically. Returns a DataFrame indexed by business day.
    """
    rng = np.random.default_rng(seed)
    n = len(SAMPLE_ASSETS)
    mu = np.array([v[0] for v in SAMPLE_ASSETS.values()])
    sigma = np.array([v[1] for v in SAMPLE_ASSETS.values()])

    # Random but valid correlation matrix (positive definite)
    a = rng.normal(size=(n, n))
    cov = a @ a.T + n * np.eye(n)
    d = np.sqrt(np.diag(cov))
    corr = cov / np.outer(d, d)
    chol = np.linalg.cholesky(corr)

    dt = 1 / 252
    z = rng.normal(size=(days, n)) @ chol.T
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    prices = 100 * np.exp(np.cumsum(log_ret, axis=0))

    idx = pd.bdate_range(start=start, periods=days)
    return pd.DataFrame(prices, index=idx, columns=list(SAMPLE_ASSETS))


def load_csv(path: str) -> pd.DataFrame:
    """Load prices from a CSV: first column = date, other columns = asset prices."""
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    df = df.dropna(axis=1, how="all").ffill().dropna()
    if df.shape[1] < 2:
        raise ValueError("Need at least two asset columns in the CSV.")
    return df
