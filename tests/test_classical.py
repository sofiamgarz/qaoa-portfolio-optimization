from __future__ import annotations

import numpy as np

from qaoa_portfolio.classical import (
    solve_exact_discrete,
    solve_greedy_2opt_discrete,
    solve_markowitz,
    solve_min_cvar_lp,
)
from qaoa_portfolio.data import generate_market_instance


def test_markowitz_and_cvar_constraints() -> None:
    mkt = generate_market_instance(n_assets=8, seed=11)
    mv = solve_markowitz(mkt.mu, mkt.cov, mkt.returns, risk_aversion=3.0)
    cvar = solve_min_cvar_lp(mkt.returns, mkt.mu, mkt.cov, alpha=0.95)

    assert np.isclose(np.sum(mv.weights), 1.0, atol=1e-6)
    assert np.all(mv.weights >= -1e-9)
    assert np.isclose(np.sum(cvar.weights), 1.0, atol=1e-6)
    assert np.all(cvar.weights >= -1e-9)
    # Min-CVaR LP should achieve equal or lower empirical CVaR than MV
    assert cvar.cvar_95 <= mv.cvar_95 + 1e-2


def test_discrete_exact_dominates_or_matches_greedy_2opt() -> None:
    mkt = generate_market_instance(n_assets=8, seed=19)
    exact = solve_exact_discrete(mkt.mu, mkt.cov, risk_aversion=2.0, budget=4, penalty=1.5)
    heur = solve_greedy_2opt_discrete(mkt.mu, mkt.cov, risk_aversion=2.0, budget=4, penalty=1.5)

    assert exact.feasible
    assert heur.feasible
    assert exact.objective <= heur.objective + 1e-12
