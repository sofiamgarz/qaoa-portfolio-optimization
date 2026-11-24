from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketInstance:
    """Simulated multi-asset return dataset and summary moments."""

    tickers: list[str]
    returns: np.ndarray  # shape (T, N) daily returns
    mu: np.ndarray       # shape (N,) annualized expected returns
    cov: np.ndarray      # shape (N, N) annualized covariance matrix


def generate_market_instance(
    n_assets: int,
    n_days: int = 756,
    seed: int = 42,
    df_tail: float = 5.0,
) -> MarketInstance:
    """Generate a reproducible factor-structured, fat-tailed multi-asset return matrix."""
    rng = np.random.default_rng(seed)
    n_factors = min(3, max(1, n_assets // 2))

    # Factor loadings + idiosyncratic volatility
    loadings = rng.normal(0.0, 0.14, size=(n_assets, n_factors))
    loadings[:, 0] = rng.uniform(0.10, 0.25, size=n_assets)  # common market beta
    idio_vol = rng.uniform(0.08, 0.22, size=n_assets)

    # Annual drift spread across assets
    annual_mu = rng.uniform(0.04, 0.18, size=n_assets)
    daily_mu = annual_mu / 252.0

    # Student-t factor shocks (scaled to unit variance) capture realistic tail risk for CVaR
    scale = np.sqrt((df_tail - 2.0) / df_tail)
    factor_shocks = rng.standard_t(df=df_tail, size=(n_days, n_factors)) * scale
    idio_shocks = rng.standard_t(df=df_tail, size=(n_days, n_assets)) * scale

    daily_ret = (
        daily_mu
        + (factor_shocks @ loadings.T) / np.sqrt(252.0)
        + (idio_shocks * idio_vol) / np.sqrt(252.0)
    )

    mu_hat = np.mean(daily_ret, axis=0) * 252.0
    cov_hat = np.cov(daily_ret, rowvar=False) * 252.0
    tickers = [f"AST{i + 1:02d}" for i in range(n_assets)]
    return MarketInstance(tickers=tickers, returns=daily_ret, mu=mu_hat, cov=cov_hat)
